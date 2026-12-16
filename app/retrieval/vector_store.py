"""
Qdrant vector store wrapper.

FIX B-05: QdrantStorage is now a module-level singleton via get_vector_store().
          The original code called QdrantStorage() on every upsert and search,
          opening a new TCP connection each time — connection pool exhaustion
          under any concurrency.

FIX B-08: URL, collection, and dimensions are read from Settings (env-
          configurable) instead of being hardcoded.

FIX B-12: search() now accepts and applies a score_threshold so semantically
          irrelevant chunks are not returned to the LLM (prevents hallucination
          from off-topic context).

ADDED:    _ensure_collection() checks that an *existing* collection has the
          correct vector dimensions; if not, it recreates it with the right
          dimensions.  This prevents silent upsert failures when you change
          the embed model.

ADDED:    Payload index on source_id for fast per-document filtered search
          (needed for V2 multi-document support).
"""

from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.config.settings import Settings, get_settings
from app.utils.logging_config import get_logger

logger = get_logger(__name__)


class QdrantStorage:
    """Thin, logging-instrumented wrapper around QdrantClient."""

    def __init__(self, settings: Settings, client: QdrantClient | None = None) -> None:
        self.collection = settings.qdrant_collection
        self.dim = settings.openai_embed_dim
        self.score_threshold = settings.qdrant_score_threshold
        self.recreate_on_dim_mismatch = settings.qdrant_recreate_on_dim_mismatch

        if client is not None:
            self.client = client
        else:
            logger.info("Connecting to Qdrant at %s", settings.qdrant_url)
            self.client = QdrantClient(
                url=settings.qdrant_url,
                timeout=10,
                check_compatibility=False,
            )
        self._ensure_collection()

    # ── Collection management ───────────────────────────────────────────────

    def _ensure_collection(self) -> None:
        """Create the collection if absent; guard against silent dimension mismatch."""
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            existing_dim = info.config.params.vectors.size  # type: ignore[union-attr]
            if existing_dim != self.dim:
                if self.recreate_on_dim_mismatch:
                    logger.warning(
                        "Collection '%s' has dim=%d but settings require dim=%d. "
                        "Recreating because qdrant_recreate_on_dim_mismatch=True.",
                        self.collection,
                        existing_dim,
                        self.dim,
                    )
                    self.client.delete_collection(self.collection)
                    self._create_collection()
                else:
                    raise ValueError(
                        f"Collection '{self.collection}' has dim={existing_dim}, "
                        f"but settings require dim={self.dim}. "
                        "Update OPENAI_EMBED_DIM or set "
                        "QDRANT_RECREATE_ON_DIM_MISMATCH=true to recreate."
                    )
            else:
                logger.debug(
                    "Collection '%s' exists with correct dim=%d — reusing.",
                    self.collection,
                    self.dim,
                )
        else:
            self._create_collection()

    def _create_collection(self) -> None:
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
        )
        # Index source_id so filtered search and deletes are fast.
        self.client.create_payload_index(
            collection_name=self.collection,
            field_name="source_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        logger.info(
            "Created collection '%s' (dim=%d, metric=COSINE, "
            "payload_index=source_id)",
            self.collection,
            self.dim,
        )

    # ── Write & Delete ──────────────────────────────────────────────────────

    def upsert(
        self,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict],
        batch_size: int = 100,
    ) -> None:
        if not ids:
            logger.warning("upsert() called with empty ids — skipping.")
            return

        points = [
            PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i])
            for i in range(len(ids))
        ]
        step = max(1, batch_size)
        for start in range(0, len(points), step):
            self.client.upsert(
                collection_name=self.collection,
                points=points[start : start + step],
            )
        logger.info(
            "Upserted %d point(s) into collection '%s'.",
            len(points),
            self.collection,
        )

    def delete_by_source(self, source_id: str) -> None:
        """Delete all points belonging to *source_id* (prevents stale chunks on re-upload)."""
        self.client.delete(
            collection_name=self.collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="source_id",
                            match=MatchValue(value=source_id),
                        )
                    ]
                )
            ),
        )
        logger.info(
            "Deleted points for source_id='%s' from collection '%s'.",
            source_id,
            self.collection,
        )

    # ── Read ────────────────────────────────────────────────────────────────

    def list_sources(self) -> list[dict]:
        """Return indexed documents with their chunk counts."""
        counts: dict[str, int] = {}
        offset = None

        while True:
            records, next_offset = self.client.scroll(
                collection_name=self.collection,
                limit=250,
                offset=offset,
                with_payload=["source_id"],
                with_vectors=False,
            )
            for record in records:
                payload = getattr(record, "payload", None) or {}
                src = payload.get("source_id")
                if src:
                    counts[src] = counts.get(src, 0) + 1
            if next_offset is None:
                break
            offset = next_offset

        return [
            {"source_id": src, "chunk_count": counts[src]}
            for src in sorted(counts)
        ]

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        score_threshold: float | None = None,
        source_ids: list[str] | None = None,
    ) -> dict:
        """
        Return the top-k most similar chunks above *score_threshold*.

        Uses Qdrant's unified ``query_points`` API (required on qdrant-client>=1.16)
        and optionally filters by ``source_ids``.
        """
        threshold = score_threshold if score_threshold is not None else self.score_threshold

        query_filter: Filter | None = None
        if source_ids:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="source_id",
                        match=MatchAny(any=source_ids),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            query_filter=query_filter,
            with_payload=True,
            limit=top_k,
            score_threshold=threshold,
        )
        results = response.points

        contexts: list[str] = []
        sources: list[str] = []
        seen_sources: set[str] = set()
        citations: list[dict] = []

        for r in results:
            payload: dict = getattr(r, "payload", None) or {}
            text: str = payload.get("text", "")
            source: str = payload.get("source_id", "")
            page_label: str | None = payload.get("page_label")
            score: float | None = getattr(r, "score", None)
            if text:
                contexts.append(text)
                if source and source not in seen_sources:
                    seen_sources.add(source)
                    sources.append(source)
                citations.append(
                    {
                        "index": len(contexts),
                        "source_id": source,
                        "page_label": page_label,
                        "score": round(float(score), 4) if score is not None else None,
                        "text": text,
                    }
                )

        logger.info(
            "Search returned %d context(s) (top_k=%d, threshold=%.2f).",
            len(contexts),
            top_k,
            threshold,
        )
        return {
            "contexts": contexts,
            "sources": sources,
            "citations": citations,
        }


# ── Singleton accessor ──────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_vector_store() -> QdrantStorage:
    """
    Return the singleton QdrantStorage instance.

    FIX B-05: The original code called QdrantStorage() on every upsert and
    search request, creating a new QdrantClient (TCP connection) each time.
    lru_cache ensures the client is created exactly once.
    """
    return QdrantStorage(settings=get_settings())
