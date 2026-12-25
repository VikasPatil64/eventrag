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
| Backend | FastAPI | `/query`, `/ingest`, `/documents`, `/runs/{event_id}`, `/cache/stats`, `/cache/clear`, `/health`, `/api/inngest` |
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
2. FastAPI validates the PDF (streaming size check + PDF header), records run status as `Queued`, and fires Inngest event `"rag/ingest-pdf"`:
   - **Step 1 (`load-and-chunk`)**: Extracts text across pages, chunks it, and maps each chunk back to its page label(s).
   - **Step 2 (`embed-and-upsert`)**: Embeds chunks with the active provider, writes the new `doc_version` to Qdrant first, prunes older versions for that `source_id`, and bumps `corpus_version` to invalidate stale cache entries.
3. Ask a question in the chat UI (`POST /query`):
   - **Cache hit (single-turn)**: Returns HTTP `200` immediately with `cached: true` (skipping Inngest, Qdrant, and LLM).
   - **Cache miss (or multi-turn follow-up)**: Fires `"rag/query-pdf"` (HTTP `202` + `event_id`). Streamlit polls `GET /runs/{event_id}` until completion:
     - **Step 1 (`embed-and-search`)**: Uses the cached query embedding if available, otherwise embeds the question and runs filtered `query_points()` against Qdrant using `QDRANT_SCORE_THRESHOLD`.
     - **Step 2 (`llm-answer`)**: Sends numbered context citations and recent chat history to Gemini or OpenAI, caches the result (under the run's starting `corpus_version`), and stores the final run output.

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
# Optional: include Redis support for shared caching across replicas
uv sync --extra dev --extra cache
```

### 3. Start Qdrant (and optional Redis)

```bash
docker compose up qdrant -d
# Optional Redis cache:
docker compose up qdrant redis -d
```

> Or run the full containerized stack (`qdrant`, `redis`, `backend`, `frontend`) with `docker compose up --build -d`.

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
│   ├── cache/
│   │   ├── __init__.py
│   │   └── service.py           # Versioned cache (Redis or in-memory LRU+TTL) & run status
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
│   │   └── vector_store.py      # Qdrant wrapper (query_points, filtering, versioned cleanup)
│   └── utils/
│       └── logging_config.py    # Structured logging setup
├── tests/                       # Unit & integration test suite
├── main.py                      # FastAPI endpoints + Inngest workflows
├── streamlit_app.py             # Streamlit chat UI (talks only to FastAPI)
├── Dockerfile                   # Slim/full container image (INSTALL_LOCAL_EMBED build arg)
├── .dockerignore
├── docker-compose.yml           # Full local stack (Qdrant, Redis, backend, frontend)
├── render.yaml                  # Free-tier Render Blueprint
├── DEPLOY.md                    # Step-by-step free cloud deployment guide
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
| `QDRANT_API_KEY` | – | Required for Qdrant Cloud / authenticated instances |
| `QDRANT_COLLECTION` | `docs` | Qdrant collection name |
| `QDRANT_RECREATE_ON_DIM_MISMATCH` | `false` | Set `true` only when intentionally switching embedding dimensions (e.g. 384 vs 1536) |
| `CACHE_ENABLED` | `true` | Enable/disable answer, embedding, and document-list caching |
| `CACHE_BACKEND` | `auto` | `auto` (Redis if reachable, else memory), `memory`, or `redis` |
| `REDIS_URL` | – | Optional Redis URL (e.g. `redis://localhost:6379/0` or Upstash `rediss://...`) |
| `INNGEST_APP_ID` | `rag-app` | Inngest application ID registered by FastAPI |
| `INNGEST_IS_PRODUCTION` | `false` | Set `true` in production / Inngest Cloud |
| `INNGEST_EVENT_KEY` | – | Required when `INNGEST_IS_PRODUCTION=true` |
| `INNGEST_SIGNING_KEY` | – | Required when `INNGEST_IS_PRODUCTION=true` |
| `API_BASE_URL` | `http://localhost:8000` | Backend base URL used by Streamlit |

> **Switching embedding providers**: Moving between `local` (384 dims) and `openai` (1536 dims) changes vector dimensions. Set `QDRANT_RECREATE_ON_DIM_MISMATCH=true` (or use a separate `QDRANT_COLLECTION`) and re-ingest your PDFs.

---

## Deployment

See [`DEPLOY.md`](DEPLOY.md) for a step-by-step free-tier cloud guide using [`render.yaml`](render.yaml) (Render + Qdrant Cloud + Inngest Cloud + optional Upstash Redis).

> **Free-tier RAM note**: Render's 512 MB free tier cannot fit PyTorch/`sentence-transformers`. The `Dockerfile` defaults to `INSTALL_LOCAL_EMBED=false` and `render.yaml` sets `EMBED_PROVIDER=openai`. Use a host with ≥ 2 GB RAM (or local `docker compose up --build -d`) to run `EMBED_PROVIDER=local`.

---

## Development

```bash
pytest tests/ -v
```
