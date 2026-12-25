"""
Streamlit frontend for the EventRAG application.
"""

import time
from pathlib import Path
from urllib.parse import quote

import requests
import streamlit as st
from dotenv import load_dotenv

from app.config.settings import get_settings

load_dotenv()

settings = get_settings()

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG — Document QA",
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="expanded",
)


# ── Backend API helpers ─────────────────────────────────────────────────────


def _api_base() -> str:
    return settings.api_base_url.rstrip("/")


def _sanitize_filename(filename: str) -> str:
    return Path(filename).name


def _upload_to_backend(filename: str, data: bytes) -> dict:
    safe_name = _sanitize_filename(filename)
    resp = requests.post(
        f"{_api_base()}/ingest",
        files={"file": (safe_name, data, "application/pdf")},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def _submit_query(
    question: str,
    top_k: int,
    source_ids: list[str] | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> tuple[int, dict]:
    payload: dict = {"question": question, "top_k": top_k}
    if source_ids:
        payload["source_ids"] = source_ids
    if chat_history:
        payload["chat_history"] = chat_history

    resp = requests.post(
        f"{_api_base()}/query",
        json=payload,
        timeout=15,
    )
    resp.raise_for_status()
    return resp.status_code, resp.json()


def _fetch_documents() -> list[dict]:
    try:
        resp = requests.get(f"{_api_base()}/documents", timeout=5)
        resp.raise_for_status()
        return resp.json().get("documents", [])
    except Exception:
        return []


def _delete_document(source_id: str) -> None:
    encoded = quote(source_id, safe="")
    resp = requests.delete(f"{_api_base()}/documents/{encoded}", timeout=10)
    resp.raise_for_status()


def _fetch_cache_stats() -> dict | None:
    try:
        resp = requests.get(f"{_api_base()}/cache/stats", timeout=3)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def _clear_cache() -> None:
    resp = requests.post(f"{_api_base()}/cache/clear", timeout=5)
    resp.raise_for_status()


# ── Backend workflow run polling ────────────────────────────────────────────


def _fetch_run_status(event_id: str) -> dict | None:
    url = f"{_api_base()}/runs/{quote(event_id, safe='')}"
    resp = requests.get(url, timeout=10)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


def _wait_for_run_output(
    event_id: str,
    timeout_s: float = 180.0,
    poll_interval_s: float = 0.75,
) -> dict:
    """
    Poll FastAPI ``GET /runs/{event_id}`` until the workflow reaches a terminal state.
    Works identically with Inngest Dev Server, Inngest Cloud, and self-hosted Inngest.
    """
    start = time.monotonic()
    last_status: str | None = None

    while True:
        run = _fetch_run_status(event_id)
        if run:
            status: str = run.get("status", "")
            last_status = status or last_status

            if status == "Completed":
                raw_output = run.get("output") or {}
                if isinstance(raw_output, dict) and "body" in raw_output:
                    return raw_output["body"]
                return raw_output

            if status in ("Failed", "Cancelled"):
                detail = run.get("error") or "No error details recorded."
                raise RuntimeError(f"Workflow run ended with status '{status}': {detail}")

        if time.monotonic() - start > timeout_s:
            raise TimeoutError(
                f"Timed out after {timeout_s}s waiting for workflow run "
                f"(event_id={event_id!r}, last_status={last_status!r}). "
                f"Is the FastAPI server running at {_api_base()}?"
            )

        time.sleep(poll_interval_s)


# ── Session state ───────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = set()


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    top_k = st.slider(
        "Chunks to retrieve (top-k)",
        min_value=1,
        max_value=20,
        value=settings.default_top_k,
        step=1,
        help="How many document chunks are retrieved and sent to the LLM.",
    )

    docs = _fetch_documents()
    doc_names = [d["source_id"] for d in docs]
    selected_sources = st.multiselect(
        "Filter by document(s)",
        options=doc_names,
        default=[],
        help="Leave empty to search across all uploaded documents.",
    )

    if docs:
        with st.expander(f"🗂️ Indexed Documents ({len(docs)})"):
            for d in docs:
                col_name, col_del = st.columns([4, 1])
                col_name.caption(f"`{d['source_id']}` ({d['chunk_count']} chunks)")
                if col_del.button("🗑️", key=f"del_{d['source_id']}", help=f"Delete {d['source_id']}"):
                    try:
                        _delete_document(d["source_id"])
                        st.toast(f"Deleted {d['source_id']}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Delete failed: {exc}")

    st.divider()
    st.caption(f"**Embed:** `{settings.embed_provider}` / `{settings.active_embed_model}`")
    st.caption(f"**LLM:** `{settings.llm_provider}` / `{settings.active_llm_model}`")
    st.caption(f"**Collection:** `{settings.qdrant_collection}`")
    st.caption(f"**Embed dim:** `{settings.active_embed_dim}`")

    cache_info = _fetch_cache_stats()
    if cache_info:
        status_label = cache_info.get("backend", "off") if cache_info.get("enabled") else "disabled"
        hit_pct = int(round(float(cache_info.get("hit_rate", 0.0)) * 100))
        st.caption(
            f"**Cache:** `{status_label}` · hit rate `{hit_pct}%` "
            f"(v{cache_info.get('corpus_version', 1)})"
        )

    col1, col2 = st.columns(2)
    if col1.button("🏥 Health"):
        try:
            r = requests.get(f"{_api_base()}/health", timeout=5)
            data = r.json()
            if r.ok:
                st.success(f"API: {data.get('status')} | Qdrant: {data.get('qdrant')}")
            else:
                st.warning(f"Degraded ({r.status_code}): {data.get('qdrant')}")
        except Exception as exc:
            st.error(f"Health check failed: {exc}")

    if col2.button("🧹 Clear chat"):
        st.session_state.messages = []
        st.rerun()

    if st.button("♻️ Clear cache", use_container_width=True):
        try:
            _clear_cache()
            st.toast("Cache cleared")
            st.rerun()
        except Exception as exc:
            st.error(f"Clear cache failed: {exc}")


# ── UI ──────────────────────────────────────────────────────────────────────

st.title("📚 Document QA — RAG Application")
st.caption(
    "Upload a PDF to ingest it into the knowledge base, "
    "then ask questions with source and page citations."
)

# ── Section 1: Upload ───────────────────────────────────────────────────────
st.subheader("1️⃣  Ingest a PDF")
uploaded = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    accept_multiple_files=False,
    help=f"The PDF will be chunked, embedded, and stored in Qdrant (max {settings.max_upload_size_mb} MB).",
)

if uploaded is not None:
    safe_name = _sanitize_filename(uploaded.name)
    file_key = f"{safe_name}:{uploaded.size}"
    already_ingested = file_key in st.session_state.ingested_files

    if already_ingested:
        st.info(f"**{safe_name}** was already ingested in this session. Click below to re-ingest.")

    if st.button("📤 Ingest PDF", type="primary"):
        with st.spinner(f"Uploading and indexing **{safe_name}**…"):
            try:
                upload_res = _upload_to_backend(safe_name, uploaded.getvalue())
                event_id = upload_res.get("event_id", "")
                if event_id:
                    ingest_out = _wait_for_run_output(event_id)
                    st.session_state.ingested_files.add(file_key)
                    ingested_count = ingest_out.get("ingested", 0)
                    if ingested_count == 0:
                        st.warning(
                            f"⚠️ **{safe_name}** produced 0 text chunks "
                            "(is it an image-only/scanned PDF?)."
                        )
                    else:
                        st.success(
                            f"✅ Indexed **{ingested_count}** chunk(s) from **{safe_name}**."
                        )
                else:
                    st.warning(
                        "Upload succeeded but no Inngest event ID was returned. "
                        f"Check Inngest at `{settings.inngest_dev_server_url}`."
                    )
            except Exception as exc:
                st.error(f"❌ Ingestion failed: {exc}")

st.divider()

# ── Section 2: Chat / Query ─────────────────────────────────────────────────
st.subheader("2️⃣  Ask a Question")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("cached"):
            st.caption("⚡ Served from cache")
        if msg.get("citations"):
            with st.expander(f"📄 Citations ({len(msg['citations'])})"):
                for c in msg["citations"]:
                    page_info = f" · p.{c['page_label']}" if c.get("page_label") else ""
                    score_info = f" · score {c['score']:.2f}" if c.get("score") is not None else ""
                    st.markdown(f"**[{c['index']}] `{c['source_id']}`{page_info}{score_info}**")
                    st.caption(c["text"][:400] + ("…" if len(c["text"]) > 400 else ""))

question = st.chat_input("Ask a question about your uploaded PDFs…")

if question and question.strip():
    clean_q = question.strip()
    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-6:]
    ]

    st.session_state.messages.append({"role": "user", "content": clean_q})
    with st.chat_message("user"):
        st.write(clean_q)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base and generating answer…"):
            try:
                status_code, body = _submit_query(
                    clean_q,
                    int(top_k),
                    source_ids=selected_sources or None,
                    chat_history=history_payload,
                )
                if status_code == 200 and body.get("cached"):
                    output = body
                else:
                    event_id = body.get("event_id", "")
                    output = _wait_for_run_output(event_id)
            except TimeoutError as exc:
                st.error(f"⏱️ Timeout: {exc}")
                st.stop()
            except RuntimeError as exc:
                st.error(f"❌ Function failed: {exc}")
                st.stop()
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")
                st.stop()

        answer: str = output.get("answer", "")
        citations: list[dict] = output.get("citations", [])
        sources: list[str] = output.get("sources", [])
        num_contexts: int = output.get("num_contexts", 0)
        is_cached: bool = bool(output.get("cached", False))

        st.write(answer or "*(No answer returned)*")
        cache_badge = " · ⚡ Served from cache" if is_cached else ""
        st.caption(f"Retrieved **{num_contexts}** context chunk(s) from Qdrant.{cache_badge}")

        if citations:
            with st.expander(f"📄 Citations ({len(citations)})"):
                for c in citations:
                    page_info = f" · p.{c['page_label']}" if c.get("page_label") else ""
                    score_info = f" · score {c['score']:.2f}" if c.get("score") is not None else ""
                    st.markdown(f"**[{c['index']}] `{c['source_id']}`{page_info}{score_info}**")
                    st.caption(c["text"][:400] + ("…" if len(c["text"]) > 400 else ""))
        elif sources:
            with st.expander("📄 Sources"):
                for s in sources:
                    st.write(f"- `{s}`")

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer or "*(No answer returned)*",
                "citations": citations,
                "cached": is_cached,
            }
        )
