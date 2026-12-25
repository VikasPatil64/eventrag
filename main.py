"""
FastAPI application entry point + Inngest function definitions.

Run with:
    uvicorn main:app --reload --port 8000

Architecture:
    PDF Upload -> Streamlit -> FastAPI -> Inngest -> load -> chunk -> embed -> upsert
    -> query event -> semantic search -> LLM (Gemini or OpenAI) -> Streamlit response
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

from app.cache import get_cache
from app.config.settings import get_settings
from app.ingestion.embedder import embed_texts
from app.ingestion.pdf_parser import load_and_chunk_pdf_with_pages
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
from app.retrieval.vector_store import get_vector_store
from app.utils.logging_config import configure_logging, get_logger

configure_logging(level=logging.INFO)
logger = get_logger(__name__)

settings = get_settings()

_inngest_kwargs: dict = {
    "app_id": settings.inngest_app_id,
    "logger": logging.getLogger("uvicorn"),
    "is_production": settings.inngest_is_production,
    "serializer": inngest.PydanticSerializer(),
}
if settings.inngest_event_key.strip():
    _inngest_kwargs["event_key"] = settings.inngest_event_key.strip()
if settings.inngest_signing_key.strip():
    _inngest_kwargs["signing_key"] = settings.inngest_signing_key.strip()

inngest_client = inngest.Inngest(**_inngest_kwargs)


# ── Step helper functions (defined at module scope — no closures) ───────────


def _load_step(pdf_path: str, source_id: str) -> RAGChunkAndSrc:
    """Step 1 of ingest: load PDF and split into chunks with page labels."""
    logger.info("Step load-and-chunk: path=%s", pdf_path)
    try:
        items = load_and_chunk_pdf_with_pages(pdf_path)
    except Exception as exc:
        logger.error("load_and_chunk_pdf failed for '%s': %s", pdf_path, exc)
        raise

    chunks = [item["text"] for item in items if item["text"]]
    page_labels = [item["page_label"] for item in items if item["text"]]
    logger.info("Step load-and-chunk: produced %d chunk(s).", len(chunks))
    return RAGChunkAndSrc(chunks=chunks, source_id=source_id, page_labels=page_labels)


def _upsert_step(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
    """Step 2 of ingest: embed chunks and upsert to Qdrant."""
    if not chunks_and_src.chunks:
        logger.warning("No chunks to embed — skipping upsert (empty/image-only PDF?).")
        return RAGUpsertResult(ingested=0, source_id=chunks_and_src.source_id)

    source_id = chunks_and_src.source_id or "unknown"
    logger.info(
        "Step embed-and-upsert: embedding %d chunk(s) for source '%s'.",
        len(chunks_and_src.chunks),
        source_id,
    )

    try:
        vecs = embed_texts(chunks_and_src.chunks)
    except Exception as exc:
        logger.error("embed_texts failed: %s", exc)
        raise

    doc_version = uuid.uuid4().hex
    ids = [
        str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{doc_version}:{i}"))
        for i in range(len(chunks_and_src.chunks))
    ]
    page_labels = chunks_and_src.page_labels
    payloads = [
        {
            "source_id": source_id,
            "doc_version": doc_version,
            "text": chunks_and_src.chunks[i],
            "chunk_index": i,
            "page_label": page_labels[i] if i < len(page_labels) else None,
        }
        for i in range(len(chunks_and_src.chunks))
    ]

    try:
        store = get_vector_store()
        # Atomic versioned replace: write the new version completely before pruning
        # older versions so a failed upsert never wipes the existing document.
        store.upsert(ids, vecs, payloads)
        store.delete_by_source_except_version(source_id, doc_version)
    except Exception as exc:
        logger.error("Qdrant upsert failed: %s", exc)
        raise

    get_cache().invalidate_corpus()
    logger.info(
        "Step embed-and-upsert: %d point(s) written to Qdrant (version=%s).",
        len(ids),
        doc_version,
    )
    return RAGUpsertResult(ingested=len(ids), source_id=source_id)


def _search_step(
    question: str,
    top_k: int,
    source_ids: list[str] | None = None,
) -> RAGSearchResult:
    """Step 1 of query: embed the question (cached) and search Qdrant."""
    logger.info(
        "Step embed-and-search: question=%r top_k=%d source_ids=%s",
        question,
        top_k,
        source_ids,
    )

    cache = get_cache()
    query_vec = cache.get_embedding(question, settings=settings)
    if query_vec is None:
        try:
            query_vec = embed_texts([question])[0]
        except Exception as exc:
            logger.error("Query embedding failed: %s", exc)
            raise
        cache.set_embedding(question, query_vec, settings=settings)
    else:
        logger.info("Query embedding served from cache.")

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


def _sanitize_chat_history(raw_history: object) -> list[dict[str, str]]:
    if not isinstance(raw_history, list):
        return []
    cleaned: list[dict[str, str]] = []
    for msg in raw_history[-6:]:
        if (
            isinstance(msg, dict)
            and msg.get("role") in ("user", "assistant")
            and isinstance(msg.get("content"), str)
            and msg["content"].strip()
        ):
            cleaned.append({"role": msg["role"], "content": msg["content"].strip()})
    return cleaned


def _build_prompts(
    question: str,
    contexts: list[str],
    citations: list[SourceCitation] | None = None,
) -> tuple[str, str]:
    """Build the system and user prompts with inline citation guidance."""
    if citations:
        context_block = "\n\n".join(
            f"[{c.index}] (source: {c.source_id}"
            + (f", p.{c.page_label}" if c.page_label else "")
            + f")\n{c.text}"
            for c in citations
        )
    else:
        context_block = "\n\n".join(
            f"[{i + 1}] {chunk}" for i, chunk in enumerate(contexts)
        )

    system_prompt = (
        "You are a precise, factual document assistant. "
        "Answer ONLY using the provided context. "
        "Never fabricate information."
    )
    user_prompt = (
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
    return system_prompt, user_prompt


def _gemini_answer_step(
    question: str,
    contexts: list[str],
    citations: list[SourceCitation] | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> dict:
    """Call Gemini to generate an answer. Returns dict for Inngest serialization."""
    from app.llm.gemini_provider import generate_answer

    system_prompt, user_prompt = _build_prompts(question, contexts, citations)
    return {
        "answer": generate_answer(
            system_prompt,
            user_prompt,
            chat_history=chat_history,
        )
    }


# ── Inngest functions ───────────────────────────────────────────────────────


@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest-pdf"),
    retries=2,
)
async def rag_ingest_pdf(ctx: inngest.Context) -> dict:
    event_id: str = getattr(ctx.event, "id", "") or ""
    cache = get_cache()
    if event_id:
        cache.set_run_status(event_id, "Running")

    pdf_path: str = ctx.event.data["pdf_path"]
    source_id: str = ctx.event.data.get("source_id", Path(pdf_path).name)

    try:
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
    except Exception as exc:
        if event_id:
            cache.set_run_status(event_id, "Failed", error=str(exc))
        raise

    output = result.model_dump()
    if event_id:
        cache.set_run_status(event_id, "Completed", output=output)
    logger.info("rag_ingest_pdf complete: %d chunk(s) ingested.", result.ingested)
    return output


@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query-pdf"),
    retries=1,
)
async def rag_query_pdf_ai(ctx: inngest.Context) -> dict:
    event_id: str = getattr(ctx.event, "id", "") or ""
    cache = get_cache()
    if event_id:
        cache.set_run_status(event_id, "Running")

    question: str = ctx.event.data["question"]
    top_k: int = max(1, min(20, int(ctx.event.data.get("top_k", settings.default_top_k))))
    raw_source_ids = ctx.event.data.get("source_ids")
    source_ids: list[str] | None = (
        [str(s) for s in raw_source_ids if s] if isinstance(raw_source_ids, list) else None
    )
    chat_history = _sanitize_chat_history(ctx.event.data.get("chat_history"))

    corpus_version = cache.get_corpus_version()
    cached_result = cache.get_answer(
        question,
        top_k=top_k,
        source_ids=source_ids,
        chat_history=chat_history,
        settings=settings,
        corpus_version=corpus_version,
    )
    if cached_result is not None:
        logger.info("rag_query_pdf_ai served from cache for question=%r", question)
        output = RAGQueryResult(**cached_result).model_dump()
        if event_id:
            cache.set_run_status(event_id, "Completed", output=output)
        return output

    try:
        found: RAGSearchResult = await ctx.step.run(
            "embed-and-search",
            _run_in_thread,
            _search_step,
            question,
            top_k,
            source_ids,
            output_type=RAGSearchResult,
        )

        if not found.contexts:
            logger.warning("No relevant context found for question=%r", question)
            empty_result = RAGQueryResult(
                answer=(
                    "I could not find relevant information in the uploaded documents "
                    "for your question."
                ),
                sources=[],
                num_contexts=0,
                citations=[],
            ).model_dump()
            cache.set_answer(
                question,
                empty_result,
                top_k=top_k,
                source_ids=source_ids,
                chat_history=chat_history,
                settings=settings,
                corpus_version=corpus_version,
            )
            if event_id:
                cache.set_run_status(event_id, "Completed", output=empty_result)
            return empty_result

        if settings.llm_provider == "gemini":
            result = await ctx.step.run(
                "llm-answer",
                _run_in_thread,
                _gemini_answer_step,
                question,
                found.contexts,
                found.citations,
                chat_history,
            )
            answer: str = result["answer"]
        else:
            system_prompt, user_prompt = _build_prompts(question, found.contexts, found.citations)
            messages: list[dict[str, str]] = [
                {"role": "system", "content": system_prompt},
                *chat_history,
                {"role": "user", "content": user_prompt},
            ]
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
                logger.error("OpenAI LLM inference failed: %s", exc)
                raise
            answer = res["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        if event_id:
            cache.set_run_status(event_id, "Failed", error=str(exc))
        raise

    logger.info("rag_query_pdf_ai complete: answer length=%d chars.", len(answer))
    query_result = RAGQueryResult(
        answer=answer,
        sources=found.sources,
        num_contexts=len(found.contexts),
        citations=found.citations,
    ).model_dump()
    cache.set_answer(
        question,
        query_result,
        top_k=top_k,
        source_ids=source_ids,
        chat_history=chat_history,
        settings=settings,
        corpus_version=corpus_version,
    )
    if event_id:
        cache.set_run_status(event_id, "Completed", output=query_result)
    return query_result


# ── FastAPI application ─────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "RAG app starting — embed_provider=%s, embed_model=%s, embed_dim=%d, "
        "llm_provider=%s, llm_model=%s, qdrant=%s, collection=%s",
        settings.embed_provider,
        settings.active_embed_model,
        settings.active_embed_dim,
        settings.llm_provider,
        settings.active_llm_model,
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
    description="Retrieval-Augmented Generation backend — FastAPI + Inngest + Qdrant.",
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

    cache = get_cache()
    payload = {
        "status": "ok" if qdrant_ok else "degraded",
        "qdrant": qdrant_status,
        "embed_provider": settings.embed_provider,
        "embed_model": settings.active_embed_model,
        "embed_dim": settings.active_embed_dim,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.active_llm_model,
        "collection": settings.qdrant_collection,
        "cache": {
            "enabled": cache.enabled,
            "backend": cache.backend_name,
            "corpus_version": cache.get_corpus_version(),
        },
    }
    return JSONResponse(
        status_code=status.HTTP_200_OK if qdrant_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload,
    )


@app.post("/query", tags=["query"])
async def query_documents(req: QueryRequest) -> JSONResponse:
    """
    Cache-first query endpoint.

    - Single-turn cache hit: returns HTTP 200 with ``RAGQueryResult`` (``cached=True``),
      skipping Inngest, Qdrant, and LLM inference completely.
    - Cache miss (or multi-turn follow-up): enqueues ``rag/query-pdf`` via Inngest
      and returns HTTP 202 with ``event_id``.
    """
    question = req.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty.",
        )

    top_k = max(1, min(20, int(req.top_k if req.top_k is not None else settings.default_top_k)))
    source_ids = [str(s) for s in req.source_ids if s] if req.source_ids else None
    chat_history = _sanitize_chat_history(req.chat_history)

    cache = get_cache()
    cached = cache.get_answer(
        question,
        top_k=top_k,
        source_ids=source_ids,
        chat_history=chat_history,
        settings=settings,
    )
    if cached is not None:
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=RAGQueryResult(**cached).model_dump(),
        )

    event_data: dict = {"question": question, "top_k": top_k}
    if source_ids:
        event_data["source_ids"] = source_ids
    if chat_history:
        event_data["chat_history"] = chat_history

    events = await inngest_client.send(
        inngest.Event(
            name="rag/query-pdf",
            data=event_data,
        )
    )
    event_id = events[0] if events else ""
    if event_id:
        cache.set_run_status(event_id, "Queued")
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={"status": "queued", "cached": False, "event_id": event_id},
    )


@app.get("/runs/{event_id}", tags=["ops"])
async def get_run_status(event_id: str) -> dict:
    """Return workflow run status and output (decouples clients from Inngest API)."""
    state = get_cache().get_run_status(event_id)
    if state is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run '{event_id}' not found or expired.",
        )
    return state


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

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    chunk_size = 1024 * 1024
    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File exceeds max upload size of {settings.max_upload_size_mb} MB.",
            )
        chunks.append(chunk)

    content = b"".join(chunks)
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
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
    if event_id:
        get_cache().set_run_status(event_id, "Queued")
    return {
        "status": "queued",
        "event_id": event_id,
        "source_id": resolved_source,
        "filename": raw_name,
    }


@app.get("/documents", response_model=DocumentListResponse, tags=["documents"])
async def list_documents() -> DocumentListResponse:
    """List all indexed documents and their chunk counts in Qdrant (cached)."""
    cache = get_cache()
    corpus_version = cache.get_corpus_version()
    items = cache.get_documents(settings=settings, corpus_version=corpus_version)

    if items is None:
        try:
            items = await asyncio.to_thread(get_vector_store().list_sources)
        except Exception as exc:
            logger.error("Failed to list documents: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Vector store unavailable: {exc}",
            ) from exc
        cache.set_documents(items, settings=settings, corpus_version=corpus_version)

    docs = [DocumentInfo(**item) for item in items]
    return DocumentListResponse(
        documents=docs,
        total_chunks=sum(d.chunk_count for d in docs),
    )


@app.delete("/documents/{source_id}", tags=["documents"])
async def delete_document(source_id: str) -> dict:
    """Delete all vectors belonging to *source_id* from Qdrant and invalidate cache."""
    clean_source = Path(source_id).name
    try:
        await asyncio.to_thread(get_vector_store().delete_by_source, clean_source)
    except Exception as exc:
        logger.error("Failed to delete document '%s': %s", clean_source, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector store unavailable: {exc}",
        ) from exc

    get_cache().invalidate_corpus()

    # Best-effort removal of the uploaded PDF file on disk.
    if settings.upload_dir:
        upload_dir = Path(settings.upload_dir).resolve()
        candidate = (upload_dir / clean_source).resolve()
        if candidate.parent == upload_dir and candidate.is_file():
            try:
                candidate.unlink()
            except OSError as exc:
                logger.warning("Could not remove uploaded file '%s': %s", candidate, exc)

    return {"status": "deleted", "source_id": clean_source}


@app.get("/cache/stats", response_model=CacheStatsResponse, tags=["ops"])
async def cache_stats() -> CacheStatsResponse:
    """Return cache backend status, corpus version, and hit/miss statistics."""
    return CacheStatsResponse(**get_cache().stats())


@app.post("/cache/clear", tags=["ops"])
async def clear_cache() -> dict:
    """Clear cached answers, embeddings, and document listings."""
    new_version = get_cache().clear()
    return {"status": "cleared", "corpus_version": new_version}


inngest.fast_api.serve(
    app,
    inngest_client,
    functions=[rag_ingest_pdf, rag_query_pdf_ai],
)
