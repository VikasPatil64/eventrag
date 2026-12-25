# EventRAG – RAG Application

A production-ready, provider-agnostic **Retrieval-Augmented Generation** app that lets you upload PDFs, chat with them, and get grounded answers with source and page citations.

![Streamlit UI](https://img.shields.io/badge/frontend-Streamlit-red) ![FastAPI](https://img.shields.io/badge/backend-FastAPI-green) ![Inngest](https://img.shields.io/badge/workflow-Inngest-blue) ![Qdrant](https://img.shields.io/badge/vector%20db-Qdrant-purple)

---

## Features

- **Provider-agnostic embeddings & LLMs**: Run locally/free (`sentence-transformers/all-MiniLM-L6-v2` + Gemini 2.5 Flash) or with OpenAI (`text-embedding-3-large` + `gpt-4o-mini`).
- **Event-driven workflows via Inngest**: Step-level retries, memoization, and observability (`load-and-chunk` → `embed-and-upsert`, `embed-and-search` → `llm-answer`).
- **Page-level citations & document management**: Preserves cross-page context while tracking PDF page labels, supports `GET /documents`, `DELETE /documents/{source_id}`, `POST /ingest`, `POST /query`, and per-document search filtering.
- **Versioned caching layer**: Exact answer cache (single-turn, skips Inngest/Qdrant/LLM on hit), query embedding cache, and document-list cache with instant `corpus_version` invalidation on ingest/delete. Uses Redis when configured (`REDIS_URL`) or falls back cleanly to a bounded thread-safe in-memory LRU+TTL cache.
- **Safety & reliability**: Atomic versioned re-ingestion (writes new chunks before pruning old versions), streaming upload size enforcement, thread-safe client singletons, batched OpenAI embeddings, Qdrant `query_points()` compatibility, `GET /cache/stats`, `POST /cache/clear`, and dimension-mismatch protection.

---

## Tech Stack

| Layer | Technology | Options |
|---|---|---|
| Frontend | Streamlit | Multi-turn chat, PDF upload, document filter & citations |
| Backend | FastAPI | `/query`, `/ingest`, `/documents`, `/cache/stats`, `/cache/clear`, `/health`, `/api/inngest` |
| Workflow engine | Inngest | Step-based retries & observability |
| Cache | Redis or in-memory | Exact answer, embedding, & document-list cache with `corpus_version` invalidation |
| Embeddings | Local or OpenAI | `sentence-transformers/all-MiniLM-L6-v2` (384d) or `text-embedding-3-large` (1536d) |
| LLM | Gemini or OpenAI | `gemini-2.5-flash` or `gpt-4o-mini` |
| Vector DB | Qdrant | `query_points()` with `source_id` payload index |
| PDF parsing | LlamaIndex | `PDFReader` + `SentenceSplitter` with page-span mapping |
| Config | `pydantic-settings` | Single typed `Settings` source of truth |

---

## How It Works

1. Upload a PDF in Streamlit (or `POST /ingest`).
2. FastAPI validates the PDF and fires Inngest event `"rag/ingest-pdf"`:
   - **Step 1 (`load-and-chunk`)**: Extracts text across pages, chunks it, and maps each chunk back to its page label(s).
   - **Step 2 (`embed-and-upsert`)**: Embeds chunks with the active provider, removes any stale vectors for that `source_id`, and upserts to Qdrant.
3. Ask a question in the chat UI (firing `"rag/query-pdf"`):
   - **Step 1 (`embed-and-search`)**: Embeds the question and runs filtered `query_points()` against Qdrant using `QDRANT_SCORE_THRESHOLD`.
   - **Step 2 (`llm-answer`)**: Sends numbered context citations and recent chat history to Gemini or OpenAI, returning the answer and citation metadata.

---

## Quick Start

### Prerequisites

- Python 3.11+
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (for Qdrant)
- [Inngest Dev Server](https://www.inngest.com/docs/local-development) (`npx`)
- A `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/app/apikey) or an `OPENAI_API_KEY`

### 1. Clone and configure

```bash
git clone https://github.com/VikasPatil64/eventrag
cd eventrag
cp .env.example .env
# Edit .env and set GEMINI_API_KEY (or switch EMBED_PROVIDER/LLM_PROVIDER to openai)
```

### 2. Install dependencies

```bash
uv sync --extra dev
```

### 3. Start Qdrant

```bash
docker compose up qdrant -d
```

Qdrant dashboard: http://localhost:6333/dashboard

### 4. Start the Inngest Dev Server

```bash
npx inngest-cli@latest dev -u http://localhost:8000/api/inngest
```

Inngest UI: http://localhost:8288

### 5. Start the FastAPI backend

```bash
uvicorn main:app --reload --port 8000
```

Health check: http://localhost:8000/health

### 6. Launch the Streamlit frontend

```bash
streamlit run streamlit_app.py
```

Open http://localhost:8501.

---

## Project Structure

```
eventrag/
├── app/
│   ├── config/
│   │   └── settings.py          # Typed configuration via pydantic-settings
│   ├── ingestion/
│   │   ├── pdf_parser.py        # PDF loading, chunking, and page mapping
│   │   ├── embedder.py          # Provider dispatcher (local | openai)
│   │   └── local_embedder.py    # sentence-transformers local embeddings
│   ├── llm/
│   │   └── gemini_provider.py   # Google Gemini LLM provider
│   ├── models/
│   │   └── schemas.py           # Shared Pydantic models
│   ├── retrieval/
│   │   └── vector_store.py      # Qdrant wrapper (query_points, filtering, cleanup)
│   └── utils/
│       └── logging_config.py    # Structured logging setup
├── tests/                       # Unit & integration test suite
├── main.py                      # FastAPI endpoints + Inngest workflows
├── streamlit_app.py             # Streamlit chat UI
├── docker-compose.yml           # Qdrant service definition
├── .env.example                 # Environment template
└── pyproject.toml               # Dependencies and pytest config
```

---

## Environment Variables

See [`.env.example`](.env.example) for all options:

| Variable | Default | Description |
|---|---|---|
| `EMBED_PROVIDER` | `local` | `local` or `openai` |
| `LLM_PROVIDER` | `gemini` | `gemini` or `openai` |
| `GEMINI_API_KEY` | – | Required when `LLM_PROVIDER=gemini` |
| `OPENAI_API_KEY` | – | Required when `EMBED_PROVIDER=openai` or `LLM_PROVIDER=openai` |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant instance URL |
| `QDRANT_COLLECTION` | `docs` | Qdrant collection name |
| `QDRANT_RECREATE_ON_DIM_MISMATCH` | `false` | Set `true` only when intentionally switching embedding dimensions (e.g. 384 vs 1536) |
| `INNGEST_APP_ID` | `rag-app` | Must match across FastAPI and Streamlit |
| `API_BASE_URL` | `http://localhost:8000` | Backend base URL used by Streamlit |

> **Switching embedding providers**: Moving between `local` (384 dims) and `openai` (1536 dims) changes vector dimensions. Set `QDRANT_RECREATE_ON_DIM_MISMATCH=true` (or use a separate `QDRANT_COLLECTION`) and re-ingest your PDFs.

---

## Development

```bash
pytest tests/ -v
```
