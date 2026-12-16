"""
FastAPI application entry point + Inngest function definitions.

Run with:
    uvicorn main:app --reload --port 8000

BUG FIXES APPLIED
─────────────────
B-01  app_id now sourced from settings.inngest_app_id — single source of
      truth shared with streamlit_app.py (was "rag-app" in main, "rag_app"
      in Streamlit → events fired into void).

B-02  Embedding dimension mismatch fixed in app/ingestion/embedder.py.
      QdrantStorage dim is now driven by settings.openai_embed_dim (1536).

B-05  get_vector_store() singleton used instead of QdrantStorage() per call.

B-09  rag_ingest_pdf now annotated as -> dict (was missing return type,
      causing PydanticSerializer to behave unpredictably).

B-10  try/except wrapping added inside every step function so that errors
      surface as clean log messages and properly-failed Inngest steps
      rather than unhandled exceptions that crash the worker.

B-14  /health endpoint added — checks FastAPI liveness AND Qdrant reachability.

B-15  configure_logging() called at startup; all modules use get_logger().

B-18  rag_query_pdf_ai return type corrected to -> dict (was -> RAGSearchResult
      which is a completely different model).

ARCHITECTURE PRESERVED
──────────────────────
PDF Upload → Streamlit → FastAPI → Inngest → load → chunk → embed → upsert
→ query event → semantic search → GPT-4o-mini → Streamlit response
"""

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import inngest
import inngest.fast_api
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from inngest.experimental import ai

from app.config.settings import get_settings
from app.ingestion.embedder import embed_texts
from app.ingestion.pdf_parser import load_and_chunk_pdf_with_pages
from app.models.schemas import (
    DocumentInfo,
    DocumentListResponse,
    RAGChunkAndSrc,
    RAGQueryResult,
    RAGSearchResult,
    RAGUpsertResult,
    SourceCitation,
)
from app.retrieval.vector_store import get_vector_store
from app.utils.logging_config import configure_logging, get_logger

# ── Bootstrap logging before anything else ─────────────────────────────────
configure_logging(level=logging.INFO)
logger = get_logger(__name__)

settings = get_settings()

# ── Inngest client ──────────────────────────────────────────────────────────
# FIX B-01: app_id is read from settings — the SAME value is used in
#            streamlit_app.py via the same settings module.
inngest_client = inngest.Inngest(
    app_id=settings.inngest_app_id,
    logger=logging.getLogger("uvicorn"),
    is_production=settings.inngest_is_production,
    serializer=inngest.PydanticSerializer(),
)


# ── Step helper functions (defined at module scope — no closures) ───────────


def _load_step(pdf_path: str, source_id: str) -> RAGChunkAndSrc:
    """Step 1 of ingest: load PDF and split into chunks with page labels."""
    logger.info("Step load-and-chunk: path=%s", pdf_path)
    try:
        items = load_and_chunk_pdf_with_pages(pdf_path)
    except Exception as exc:
        logger.error("load_and_chunk_pdf failed for '%s': %s", pdf_path, exc)
        raise  # Re-raise so Inngest marks the step as Failed and can retry.

    chunks = [item["text"] for item in items if item["text"]]
    page_labels = [item["page_label"] for item in items if item["text"]]
    logger.info("Step load-and-chunk: produced %d chunk(s)", len(chunks))
    return RAGChunkAndSrc(chunks=chunks, source_id=source_id, page_labels=page_labels)


def _upsert_step(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
    """Step 2 of ingest: embed chunks and upsert to Qdrant."""
    if not chunks_and_src.chunks:
        logger.warning("No chunks to embed — skipping upsert (empty/image-only PDF?).")
        return RAGUpsertResult(ingested=0, source_id=chunks_and_src.source_id)

    source_id = chunks_and_src.source_id or "unknown"
    logger.info(
        "Step embed-and-upsert: embedding %d chunk(s) for source '%s'",
        len(chunks_and_src.chunks),
        source_id,
    )

    try:
        vecs = embed_texts(chunks_and_src.chunks)
    except Exception as exc:
        logger.error("embed_texts failed: %s", exc)
        raise

    ids = [
        str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}"))
        for i in range(len(chunks_and_src.chunks))
    ]
    page_labels = chunks_and_src.page_labels
    payloads = [
        {
            "source_id": source_id,
            "text": chunks_and_src.chunks[i],
            "chunk_index": i,
            "page_label": page_labels[i] if i < len(page_labels) else None,
        }
        for i in range(len(chunks_and_src.chunks))
    ]

    try:
        store = get_vector_store()
        # Remove prior vectors for this source_id so re-uploading a shorter PDF
        # never leaves orphaned chunks from an older version.
        store.delete_by_source(source_id)
        store.upsert(ids, vecs, payloads)
    except Exception as exc:
        logger.error("Qdrant upsert failed: %s", exc)
        raise

    logger.info("Step embed-and-upsert: %d point(s) written to Qdrant.", len(ids))
    return RAGUpsertResult(ingested=len(ids), source_id=source_id)


def _search_step(
    question: str,
    top_k: int,
    source_ids: list[str] | None = None,
) -> RAGSearchResult:
    """Step 1 of query: embed the question and search Qdrant."""
    logger.info(
        "Step embed-and-search: question=%r top_k=%d source_ids=%s",
        question,
        top_k,
        source_ids,
    )

    try:
        query_vec = embed_texts([question])[0]
    except Exception as exc:
        logger.error("Query embedding failed: %s", exc)
        raise

    found = get_vector_store().search(
        query_vector=query_vec,
        top_k=top_k,
        score_threshold=settings.qdrant_score_threshold,
        source_ids=source_ids,
    )

    citations = [SourceCitation(**c) for c in found.get("citations", [])]
    logger.info(
        "Step embed-and-search: %d context(s) retrieved.", len(found["contexts"])
    )
    return RAGSearchResult(
        contexts=found["contexts"],
        sources=found["sources"],
        citations=citations,
    )


async def _run_in_thread(fn, *args):
    return await asyncio.to_thread(fn, *args)


# ── Inngest functions ───────────────────────────────────────────────────────


@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest-pdf"),
    retries=2,
)
async def rag_ingest_pdf(ctx: inngest.Context) -> dict:
    pdf_path: str = ctx.event.data["pdf_path"]
    source_id: str = ctx.event.data.get("source_id", Path(pdf_path).name)

    chunks_and_src: RAGChunkAndSrc = await ctx.step.run(
        "load-and-chunk",
        _run_in_thread,
        _load_step,
        pdf_path,
        source_id,
        output_type=RAGChunkAndSrc,
    )

    result: RAGUpsertResult = await ctx.step.run(
        "embed-and-upsert",
        _run_in_thread,
        _upsert_step,
        chunks_and_src,
        output_type=RAGUpsertResult,
    )

    logger.info("rag_ingest_pdf complete: %d chunk(s) ingested.", result.ingested)
    return result.model_dump()


@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query-pdf"),
    retries=1,
)
async def rag_query_pdf_ai(ctx: inngest.Context) -> dict:
    question: str = ctx.event.data["question"]
    top_k: int = max(1, min(20, int(ctx.event.data.get("top_k", settings.default_top_k))))
    raw_source_ids = ctx.event.data.get("source_ids")
    source_ids: list[str] | None = (
        [str(s) for s in raw_source_ids if s] if isinstance(raw_source_ids, list) else None
    )
    raw_history = ctx.event.data.get("chat_history") or []

    found: RAGSearchResult = await ctx.step.run(
        "embed-and-search",
        _run_in_thread,
        _search_step,
        question,
        top_k,
        source_ids,
        output_type=RAGSearchResult,
    )

    # Short-circuit: no relevant context found → honest "don't know" answer.
    if not found.contexts:
        logger.warning("No relevant context found for question=%r", question)
        return RAGQueryResult(
            answer=(
                "I could not find relevant information in the uploaded documents "
                "for your question."
            ),
            sources=[],
            num_contexts=0,
            citations=[],
        ).model_dump()

    if found.citations:
        context_block = "\n\n".join(
            f"[{c.index}] (source: {c.source_id}"
            + (f", p.{c.page_label}" if c.page_label else "")
            + f")\n{c.text}"
            for c in found.citations
        )
    else:
        context_block = "\n\n".join(
            f"[{i + 1}] {chunk}" for i, chunk in enumerate(found.contexts)
        )

    user_content = (
        "Use ONLY the following context passages to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Instructions:\n"
        "- Answer concisely and accurately using only the context above.\n"
        "- Cite supporting passages inline using bracketed numbers like [1] or [2].\n"
        "- If the answer is not present in the context, say exactly: "
        "'I cannot find this information in the provided documents.'\n"
        "- Do NOT invent information not found in the context."
    )

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a precise, factual document assistant. "
                "Answer ONLY using the provided context. "
                "Never fabricate information."
            ),
        }
    ]
    if isinstance(raw_history, list):
        for msg in raw_history[-6:]:
            if (
                isinstance(msg, dict)
                and msg.get("role") in ("user", "assistant")
                and isinstance(msg.get("content"), str)
                and msg["content"].strip()
            ):
                messages.append({"role": msg["role"], "content": msg["content"].strip()})
    messages.append({"role": "user", "content": user_content})

    adapter = ai.openai.Adapter(
        auth_key=settings.openai_api_key,
        model=settings.openai_llm_model,
    )

    try:
        res = await ctx.step.ai.infer(
            "llm-answer",
            adapter=adapter,
            body={
                "max_tokens": 1024,
                "temperature": 0.1,
                "messages": messages,
            },
        )
    except Exception as exc:
        logger.error("LLM inference failed: %s", exc)
        raise

    answer: str = res["choices"][0]["message"]["content"].strip()
    logger.info("rag_query_pdf_ai complete: answer length=%d chars.", len(answer))

    return RAGQueryResult(
        answer=answer,
        sources=found.sources,
        num_contexts=len(found.contexts),
        citations=found.citations,
    ).model_dump()


# ── FastAPI application ─────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "RAG app starting — embed_model=%s, embed_dim=%d, qdrant=%s, collection=%s",
        settings.openai_embed_model,
        settings.openai_embed_dim,
        settings.qdrant_url,
        settings.qdrant_collection,
    )
    try:
        await asyncio.to_thread(get_vector_store)
        logger.info("Qdrant connection verified at startup.")
    except Exception as exc:
        logger.error("Could not connect to Qdrant at startup: %s", exc)
    yield
    logger.info("RAG app shutting down.")


app = FastAPI(
    title="RAG API",
    description="Production-grade Retrieval-Augmented Generation backend.",
    version="0.2.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["ops"])
async def health() -> JSONResponse:
    """
    Readiness & liveness check.
    Returns HTTP 200 when Qdrant is reachable, HTTP 503 otherwise.
    """
    qdrant_ok = False
    try:
        info = await asyncio.wait_for(
            asyncio.to_thread(lambda: get_vector_store().client.get_collections()),
            timeout=3.0,
        )
        qdrant_status = f"ok ({len(info.collections)} collection(s))"
        qdrant_ok = True
    except Exception as exc:
        qdrant_status = f"error: {exc or type(exc).__name__}"

    payload = {
        "status": "ok" if qdrant_ok else "degraded",
        "qdrant": qdrant_status,
        "embed_model": settings.openai_embed_model,
        "embed_dim": settings.openai_embed_dim,
        "collection": settings.qdrant_collection,
        "llm_model": settings.openai_llm_model,
    }
    return JSONResponse(
        status_code=status.HTTP_200_OK if qdrant_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload,
    )


@app.post("/ingest", status_code=status.HTTP_202_ACCEPTED, tags=["documents"])
async def ingest_pdf(
    file: UploadFile = File(...),
    source_id: str | None = Form(default=None),
) -> dict:
    """
    Upload a PDF directly to the backend, validate it, and trigger the
    Inngest ``rag/ingest-pdf`` workflow.
    """
    raw_name = Path(file.filename or "document.pdf").name
    if not raw_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf files are supported.",
        )

    content = await file.read()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds max upload size of {settings.max_upload_size_mb} MB.",
        )
    if not content.lstrip()[:5].startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File content does not appear to be a valid PDF.",
        )

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = (upload_dir / raw_name).resolve()
    if dest.parent != upload_dir.resolve():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )
    dest.write_bytes(content)

    resolved_source = Path(source_id).name if source_id else raw_name
    events = await inngest_client.send(
        inngest.Event(
            name="rag/ingest-pdf",
            data={"pdf_path": str(dest), "source_id": resolved_source},
        )
    )
    event_id = events[0] if events else ""
    return {
        "status": "queued",
        "event_id": event_id,
        "source_id": resolved_source,
        "filename": raw_name,
    }


@app.get("/documents", response_model=DocumentListResponse, tags=["documents"])
async def list_documents() -> DocumentListResponse:
    """List all indexed documents and their chunk counts in Qdrant."""
    try:
        items = await asyncio.to_thread(get_vector_store().list_sources)
    except Exception as exc:
        logger.error("Failed to list documents: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector store unavailable: {exc}",
        ) from exc

    docs = [DocumentInfo(**item) for item in items]
    return DocumentListResponse(
        documents=docs,
        total_chunks=sum(d.chunk_count for d in docs),
    )


@app.delete("/documents/{source_id}", tags=["documents"])
async def delete_document(source_id: str) -> dict:
    """Delete all vectors belonging to *source_id* from Qdrant."""
    clean_source = Path(source_id).name
    try:
        await asyncio.to_thread(get_vector_store().delete_by_source, clean_source)
    except Exception as exc:
        logger.error("Failed to delete document '%s': %s", clean_source, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector store unavailable: {exc}",
        ) from exc

    return {"status": "deleted", "source_id": clean_source}


# Serve Inngest functions at /api/inngest
inngest.fast_api.serve(
    app,
    inngest_client,
    functions=[rag_ingest_pdf, rag_query_pdf_ai],
)