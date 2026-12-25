import pytest
from pydantic import ValidationError

from app.config.settings import Settings, get_settings
from app.models.schemas import (
    CacheStatsResponse,
    DocumentInfo,
    DocumentListResponse,
    QueryRequest,
    RAGChunkAndSrc,
    RAGQueryResult,
    RAGSearchResult,
    RAGUpsertResult,
    SourceCitation,
)


def test_settings_defaults(monkeypatch):
    monkeypatch.delenv("OPENAI_EMBED_DIM", raising=False)
    monkeypatch.delenv("INNGEST_APP_ID", raising=False)
    get_settings.cache_clear()

    s = Settings(_env_file=None)
    assert s.inngest_app_id == "rag-app"
    assert s.embed_provider == "local"
    assert s.llm_provider == "gemini"
    assert s.openai_embed_dim == 1536
    assert s.local_embed_dim == 384
    assert s.active_embed_dim == 384
    assert s.active_llm_model == "gemini-2.5-flash"
    assert s.qdrant_recreate_on_dim_mismatch is False
    assert s.embed_batch_size == 64
    assert s.api_base_url == "http://localhost:8000"
    assert s.cache_enabled is True
    assert s.cache_backend == "auto"

    with pytest.raises(ValidationError):
        Settings(_env_file=None, embed_provider="invalid_provider")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_provider="invalid_llm")


def test_schemas_backward_compatible():
    chunk_res = RAGChunkAndSrc(chunks=["hello"], source_id="doc.pdf")
    assert chunk_res.page_labels == []

    upsert_res = RAGUpsertResult(ingested=1, source_id="doc.pdf")
    assert upsert_res.ingested == 1

    citation = SourceCitation(
        index=1,
        source_id="doc.pdf",
        page_label="2",
        score=0.91,
        text="hello",
    )
    search_res = RAGSearchResult(contexts=["hello"], sources=["doc.pdf"], citations=[citation])
    assert search_res.citations[0].page_label == "2"

    query_res = RAGQueryResult(
        answer="answer [1]",
        sources=["doc.pdf"],
        num_contexts=1,
        citations=[citation],
    )
    assert query_res.num_contexts == 1
    assert query_res.cached is False

    query_req = QueryRequest(question="What is X?")
    assert query_req.top_k is None

    cache_stats = CacheStatsResponse(
        enabled=True,
        backend="memory",
        corpus_version=1,
        hits={"answer": 1, "embedding": 0, "documents": 0},
        misses={"answer": 0, "embedding": 0, "documents": 0},
        total_hits=1,
        total_misses=0,
        hit_rate=1.0,
        multi_turn_bypasses=0,
        items=1,
    )
    assert cache_stats.hit_rate == 1.0

    doc_list = DocumentListResponse(
        documents=[DocumentInfo(source_id="doc.pdf", chunk_count=3)],
        total_chunks=3,
    )
    assert doc_list.total_chunks == 3
