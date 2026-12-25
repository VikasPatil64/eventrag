# Deploying EventRAG for \$0 (Free Cloud Stack)

Deploy EventRAG using **Render** (Blueprint in [`render.yaml`](render.yaml)) paired with free-tier managed services:

| Component | Free Provider |
|---|---|
| FastAPI API + Streamlit UI | [Render](https://render.com) (Free Docker web services) |
| Vector Database | [Qdrant Cloud](https://cloud.qdrant.io) (Free 1 GB cluster) |
| Workflow Engine | [Inngest Cloud](https://app.inngest.com) (Free tier) |
| Redis Cache *(optional)* | [Upstash Redis](https://upstash.com) (Free tier — falls back to in-memory if blank) |

> **Important (512 MB RAM limit on Render Free):** The Dockerfile defaults to `INSTALL_LOCAL_EMBED=false` so PyTorch is omitted, and `render.yaml` sets `EMBED_PROVIDER=openai`. To run `EMBED_PROVIDER=local` (`all-MiniLM-L6-v2`), deploy to a host with ≥ 2 GB RAM (e.g., Railway, Oracle Cloud Free VM, or a VPS with `docker compose up --build`).

---

## Step-by-Step Deployment

### 1. Create Free Managed Services
1. **Qdrant Cloud**: create a free cluster → copy `QDRANT_URL` and `QDRANT_API_KEY`.
2. **Inngest Cloud**: create a free app → copy `INNGEST_EVENT_KEY` and `INNGEST_SIGNING_KEY`.
3. **Upstash Redis** *(optional)*: create a free database → copy the `rediss://...` URL as `REDIS_URL`.

### 2. Deploy via Render Blueprint
1. Go to [dashboard.render.com](https://dashboard.render.com) → **New** → **Blueprint**.
2. Connect your GitHub repo (`VikasPatil64/eventrag`) and select your branch.
3. Render detects `render.yaml` and creates two services: `eventrag-api` and `eventrag-ui`.
4. Fill in the prompted secrets on **`eventrag-api`**:
   - `GEMINI_API_KEY` (if `LLM_PROVIDER=gemini`)
   - `OPENAI_API_KEY` (for `EMBED_PROVIDER=openai` and/or `LLM_PROVIDER=openai`)
   - `QDRANT_URL` & `QDRANT_API_KEY`
   - `INNGEST_EVENT_KEY` & `INNGEST_SIGNING_KEY`
   - `REDIS_URL` (optional; leave blank for in-memory cache)
5. After `eventrag-api` deploys, copy its public URL (e.g. `https://eventrag-api.onrender.com`) and set `API_BASE_URL` on **`eventrag-ui`**, then trigger a redeploy of `eventrag-ui`.

### 3. Sync Inngest Cloud
In [app.inngest.com](https://app.inngest.com) → **Apps** → **Sync New App** → enter:
```
https://<your-eventrag-api>.onrender.com/api/inngest
```

### 4. Verify
1. Open `https://<your-eventrag-api>.onrender.com/health` → confirm `"status": "ok"`.
2. Open `https://<your-eventrag-ui>.onrender.com` → upload a PDF, wait for indexing, ask the same question twice and confirm the second response shows **`Served from cache`**.

---

## Alternative: Full Local Stack via Docker Compose

Start Docker Desktop and run:
```bash
docker compose up --build -d
```
Note: `docker-compose.yml` builds with `INSTALL_LOCAL_EMBED=true` so local `sentence-transformers` embeddings work out of the box alongside Qdrant and Redis.
