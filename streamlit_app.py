"""
Streamlit frontend for the EventRAG application.
"""

import asyncio
import threading
import time
from pathlib import Path

import inngest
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


# ── Inngest client (cached so one instance per Streamlit session) ───────────
@st.cache_resource
def _inngest_client() -> inngest.Inngest:
    return inngest.Inngest(
        app_id=settings.inngest_app_id,
        is_production=settings.inngest_is_production,
    )


# ── Async event helpers ─────────────────────────────────────────────────────


def _run_async(coro) -> object:
    """
    Run an async coroutine safely from Streamlit's synchronous context
    using an isolated event loop in a daemon thread.
    """
    result_holder: list = []
    error_holder: list = []

    def _target():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result_holder.append(loop.run_until_complete(coro))
        except Exception as exc:
            error_holder.append(exc)
        finally:
            loop.close()

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join()

    if error_holder:
        raise error_holder[0]
    return result_holder[0] if result_holder else None


async def _send_query_event(
    question: str,
    top_k: int,
    source_ids: list[str] | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    client = _inngest_client()
    payload: dict = {"question": question, "top_k": top_k}
    if source_ids:
        payload["source_ids"] = source_ids
    if chat_history:
        payload["chat_history"] = chat_history

    events = await client.send(
        inngest.Event(
            name="rag/query-pdf",
            data=payload,
        )
    )
    return events[0] if events else ""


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


def _fetch_documents() -> list[dict]:
    try:
        resp = requests.get(f"{_api_base()}/documents", timeout=5)
        resp.raise_for_status()
        return resp.json().get("documents", [])
    except Exception:
        return []


def _delete_document(source_id: str) -> None:
    resp = requests.delete(f"{_api_base()}/documents/{source_id}", timeout=10)
    resp.raise_for_status()


# ── Inngest run polling ─────────────────────────────────────────────────────


def _inngest_api_base() -> str:
    return f"{settings.inngest_dev_server_url.rstrip('/')}/v1"


def _fetch_runs(event_id: str) -> list[dict]:
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return resp.json().get("data", [])


def _wait_for_run_output(
    event_id: str,
    timeout_s: float = 180.0,
    poll_interval_s: float = 0.75,
) -> dict:
    """
    Poll Inngest dev-server until the function run reaches a terminal state.
    Inngest run statuses are: Running | Completed | Failed | Cancelled.
    """
    start = time.monotonic()
    last_status: str | None = None

    while True:
        runs = _fetch_runs(event_id)
        if runs:
            run = runs[0]
            status: str = run.get("status", "")
            last_status = status or last_status

            if status == "Completed":
                raw_output = run.get("output") or {}
                if isinstance(raw_output, dict) and "body" in raw_output:
                    return raw_output["body"]
                return raw_output

            if status in ("Failed", "Cancelled"):
                raise RuntimeError(
                    f"Inngest function run ended with status '{status}'. "
                    f"Check the Inngest Dev Server UI at {settings.inngest_dev_server_url} "
                    "for the full error trace."
                )

        if time.monotonic() - start > timeout_s:
            raise TimeoutError(
                f"Timed out after {timeout_s}s waiting for Inngest run "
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
                event_id = _run_async(
                    _send_query_event(
                        clean_q,
                        int(top_k),
                        source_ids=selected_sources or None,
                        chat_history=history_payload,
                    )
                )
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

        st.write(answer or "*(No answer returned)*")
        st.caption(f"Retrieved **{num_contexts}** context chunk(s) from Qdrant.")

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
            }
        )
