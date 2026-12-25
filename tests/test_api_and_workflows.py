from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

import main
from app.cache import RAGCache
from app.config.settings import Settings
from app.llm import gemini_provider
from app.models.schemas import RAGChunkAndSrc
from app.retrieval.vector_store import QdrantStorage


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch):
    cache = RAGCache(
        settings=Settings(
            _env_file=None,
            cache_enabled=True,
            cache_backend="memory",
            qdrant_collection="api_test_docs",
        )
    )
    monkeypatch.setattr(main, "get_cache", lambda: cache)
    return cache


@pytest.fixture()
def in_memory_store(monkeypatch):
    client = QdrantClient(":memory:")
    settings = Settings(
        _env_file=None,
        embed_provider="openai",
        qdrant_collection="api_test_docs",
        openai_embed_dim=4,
        qdrant_score_threshold=0.0,
        openai_api_key="sk-test",
        upload_dir="",
    )
    store = QdrantStorage(settings=settings, client=client)
    monkeypatch.setattr(main, "get_vector_store", lambda: store)
    return store


def test_health_ok_and_degraded(monkeypatch, in_memory_store):
    with TestClient(main.app) as client:
        ok_resp = client.get("/health")
        assert ok_resp.status_code == 200
        assert ok_resp.json()["status"] == "ok"

        class BrokenStore:
            @property
            def client(self):
                raise RuntimeError("qdrant offline")

        monkeypatch.setattr(main, "get_vector_store", lambda: BrokenStore())
        bad_resp = client.get("/health")
        assert bad_resp.status_code == 503
        assert bad_resp.json()["status"] == "degraded"


def test_ingest_validation_and_sanitization(tmp_path, monkeypatch, in_memory_store):
    monkeypatch.setattr(main.settings, "upload_dir", str(tmp_path))
    monkeypatch.setattr(main.settings, "max_upload_size_mb", 1)

    sent_events = []

    async def fake_send(event):
        sent_events.append(event)
        return ["evt_123"]

    monkeypatch.setattr(main.inngest_client, "send", fake_send)

    with TestClient(main.app) as client:
        # Non-PDF rejected
        r1 = client.post(
            "/ingest",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert r1.status_code == 400

        # Invalid PDF header rejected
        r2 = client.post(
            "/ingest",
            files={"file": ("fake.pdf", b"NOTAPDF", "application/pdf")},
        )
        assert r2.status_code == 400

        # Empty file rejected
        r3 = client.post(
            "/ingest",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        assert r3.status_code == 400

        # Oversized file rejected
        r4 = client.post(
            "/ingest",
            files={"file": ("big.pdf", b"%PDF-" + b"0" * (1024 * 1024 + 10), "application/pdf")},
        )
        assert r4.status_code == 413

        # Path traversal filename is sanitized to basename
        r5 = client.post(
            "/ingest",
            files={"file": ("../../evil.pdf", b"%PDF-1.4\nbody", "application/pdf")},
        )
        assert r5.status_code == 202
        body = r5.json()
        assert body["filename"] == "evil.pdf"
        assert body["source_id"] == "evil.pdf"
        assert body["event_id"] == "evt_123"
        assert (tmp_path / "evil.pdf").is_file()
        assert len(sent_events) == 1


def test_documents_list_and_delete_endpoints(in_memory_store):
    in_memory_store.upsert(
        ids=["00000000-0000-0000-0000-000000000001"],
        vectors=[[1.0, 0.0, 0.0, 0.0]],
        payloads=[{"source_id": "guide.pdf", "text": "Some content", "page_label": "1"}],
    )

    with TestClient(main.app) as client:
        list_resp = client.get("/documents")
        assert list_resp.status_code == 200
        assert list_resp.json() == {
            "documents": [{"source_id": "guide.pdf", "chunk_count": 1}],
            "total_chunks": 1,
        }

        del_resp = client.delete("/documents/guide.pdf")
        assert del_resp.status_code == 200
        assert del_resp.json()["status"] == "deleted"

        after_resp = client.get("/documents")
        assert after_resp.status_code == 200
        assert after_resp.json()["total_chunks"] == 0


def test_upsert_step_replaces_stale_chunks_on_reupload(monkeypatch, in_memory_store):
    monkeypatch.setattr(
        main,
        "embed_texts",
        lambda texts: [[1.0, 0.0, 0.0, 0.0] for _ in texts],
    )

    # First upload: 3 chunks
    res1 = main._upsert_step(
        RAGChunkAndSrc(
            chunks=["c0", "c1", "c2"],
            source_id="manual.pdf",
            page_labels=["1", "2", "3"],
        )
    )
    assert res1.ingested == 3
    assert in_memory_store.list_sources() == [{"source_id": "manual.pdf", "chunk_count": 3}]

    # Re-upload shorter version: 1 chunk -> old 2 chunks must be gone
    res2 = main._upsert_step(
        RAGChunkAndSrc(
            chunks=["new_c0"],
            source_id="manual.pdf",
            page_labels=["1"],
        )
    )
    assert res2.ingested == 1
    assert in_memory_store.list_sources() == [{"source_id": "manual.pdf", "chunk_count": 1}]

    # Empty chunk list skips cleanly
    res_empty = main._upsert_step(RAGChunkAndSrc(chunks=[], source_id="empty.pdf"))
    assert res_empty.ingested == 0


@pytest.mark.asyncio
async def test_rag_query_pdf_ai_short_circuits_when_no_context(monkeypatch, in_memory_store):
    monkeypatch.setattr(main, "embed_texts", lambda texts: [[1.0, 0.0, 0.0, 0.0]])

    async def fake_step_run(step_id, handler, *args, output_type=None):
        return await handler(*args)

    infer_called = False

    async def fake_infer(*args, **kwargs):
        nonlocal infer_called
        infer_called = True
        return {}

    ctx = SimpleNamespace(
        event=SimpleNamespace(data={"question": "What is X?", "top_k": 3}),
        step=SimpleNamespace(run=fake_step_run, ai=SimpleNamespace(infer=fake_infer)),
    )

    result = await main.rag_query_pdf_ai._handler(ctx)
    assert result["num_contexts"] == 0
    assert result["sources"] == []
    assert "could not find relevant information" in result["answer"].lower()
    assert not infer_called


@pytest.mark.asyncio
async def test_rag_query_pdf_ai_with_openai_and_citations(monkeypatch, in_memory_store):
    in_memory_store.upsert(
        ids=["00000000-0000-0000-0000-000000000010"],
        vectors=[[1.0, 0.0, 0.0, 0.0]],
        payloads=[
            {
                "source_id": "architecture.pdf",
                "text": "EventRAG uses Qdrant query_points for vector retrieval.",
                "page_label": "4",
                "chunk_index": 0,
            }
        ],
    )
    monkeypatch.setattr(main, "embed_texts", lambda texts: [[1.0, 0.0, 0.0, 0.0]])
    monkeypatch.setattr(main.settings, "llm_provider", "openai")

    async def fake_step_run(step_id, handler, *args, output_type=None):
        return await handler(*args)

    captured_body = {}

    async def fake_infer(step_id, adapter, body):
        captured_body.update(body)
        return {
            "choices": [
                {"message": {"content": "It uses Qdrant query_points [1]."}}
            ]
        }

    ctx = SimpleNamespace(
        event=SimpleNamespace(
            data={
                "question": "How does retrieval work?",
                "top_k": 3,
                "source_ids": ["architecture.pdf"],
                "chat_history": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ],
            }
        ),
        step=SimpleNamespace(run=fake_step_run, ai=SimpleNamespace(infer=fake_infer)),
    )

    result = await main.rag_query_pdf_ai._handler(ctx)
    assert result["answer"] == "It uses Qdrant query_points [1]."
    assert result["sources"] == ["architecture.pdf"]
    assert result["num_contexts"] == 1
    assert result["citations"][0]["page_label"] == "4"
    # System + 2 history messages + current user prompt = 4 messages
    assert len(captured_body["messages"]) == 4
    assert "p.4" in captured_body["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_rag_query_pdf_ai_with_gemini_provider(monkeypatch, in_memory_store):
    in_memory_store.upsert(
        ids=["00000000-0000-0000-0000-000000000011"],
        vectors=[[1.0, 0.0, 0.0, 0.0]],
        payloads=[
            {
                "source_id": "gemini_guide.pdf",
                "text": "Gemini 2.5 Flash is the default free LLM provider.",
                "page_label": "2",
                "chunk_index": 0,
            }
        ],
    )
    monkeypatch.setattr(main, "embed_texts", lambda texts: [[1.0, 0.0, 0.0, 0.0]])
    monkeypatch.setattr(main.settings, "llm_provider", "gemini")

    captured = {}

    def fake_generate(system_prompt, user_prompt, chat_history=None):
        captured["system_prompt"] = system_prompt
        captured["user_prompt"] = user_prompt
        captured["chat_history"] = chat_history
        return "Gemini 2.5 Flash is the default [1]."

    monkeypatch.setattr(gemini_provider, "generate_answer", fake_generate)

    async def fake_step_run(step_id, handler, *args, output_type=None):
        return await handler(*args)

    ctx = SimpleNamespace(
        event=SimpleNamespace(
            data={
                "question": "Which LLM is default?",
                "top_k": 3,
                "chat_history": [{"role": "user", "content": "Tell me about LLMs"}],
            }
        ),
        step=SimpleNamespace(run=fake_step_run),
    )

    result = await main.rag_query_pdf_ai._handler(ctx)
    assert result["answer"] == "Gemini 2.5 Flash is the default [1]."
    assert result["citations"][0]["source_id"] == "gemini_guide.pdf"
    assert "p.2" in captured["user_prompt"]
    assert captured["chat_history"] == [{"role": "user", "content": "Tell me about LLMs"}]


@pytest.mark.asyncio
async def test_rag_ingest_pdf_end_to_end(tmp_path, monkeypatch, in_memory_store):
    pdf_path = tmp_path / "demo.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")

    monkeypatch.setattr(
        main,
        "load_and_chunk_pdf_with_pages",
        lambda path: [
            {"text": "Chunk one text", "page_label": "1"},
            {"text": "Chunk two text", "page_label": "2"},
        ],
    )
    monkeypatch.setattr(
        main,
        "embed_texts",
        lambda texts: [[1.0, 0.0, 0.0, 0.0] for _ in texts],
    )

    async def fake_step_run(step_id, handler, *args, output_type=None):
        return await handler(*args)

    ctx = SimpleNamespace(
        event=SimpleNamespace(
            data={"pdf_path": str(pdf_path), "source_id": "demo.pdf"}
        ),
        step=SimpleNamespace(run=fake_step_run),
    )

    result = await main.rag_ingest_pdf._handler(ctx)
    assert result == {"ingested": 2, "source_id": "demo.pdf"}
    assert in_memory_store.list_sources() == [{"source_id": "demo.pdf", "chunk_count": 2}]


def test_upsert_step_failure_preserves_existing_document(monkeypatch, in_memory_store):
    monkeypatch.setattr(
        main,
        "embed_texts",
        lambda texts: [[1.0, 0.0, 0.0, 0.0] for _ in texts],
    )

    # Seed initial valid version
    main._upsert_step(
        RAGChunkAndSrc(
            chunks=["old_0", "old_1"],
            source_id="contract.pdf",
            page_labels=["1", "2"],
        )
    )
    assert in_memory_store.list_sources() == [{"source_id": "contract.pdf", "chunk_count": 2}]

    # Simulate upsert failing on the new version -> old version MUST stay intact
    def failing_upsert(*args, **kwargs):
        raise RuntimeError("transient qdrant outage")

    monkeypatch.setattr(in_memory_store, "upsert", failing_upsert)
    with pytest.raises(RuntimeError, match="transient qdrant outage"):
        main._upsert_step(
            RAGChunkAndSrc(
                chunks=["new_0"],
                source_id="contract.pdf",
                page_labels=["1"],
            )
        )
    assert in_memory_store.list_sources() == [{"source_id": "contract.pdf", "chunk_count": 2}]


@pytest.mark.asyncio
async def test_query_endpoint_cache_miss_then_hit_and_invalidation(
    monkeypatch,
    in_memory_store,
    isolated_cache,
):
    in_memory_store.upsert(
        ids=["00000000-0000-0000-0000-000000000099"],
        vectors=[[1.0, 0.0, 0.0, 0.0]],
        payloads=[
            {
                "source_id": "policy.pdf",
                "doc_version": "v1",
                "text": "Employees get 20 days of paid leave.",
                "page_label": "3",
                "chunk_index": 0,
            }
        ],
    )
    embed_calls = 0

    def fake_embed(texts):
        nonlocal embed_calls
        embed_calls += 1
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(main, "embed_texts", fake_embed)
    monkeypatch.setattr(main.settings, "llm_provider", "gemini")
    monkeypatch.setattr(
        gemini_provider,
        "generate_answer",
        lambda system_prompt, user_prompt, chat_history=None: "20 days of paid leave [1].",
    )

    sent_events = []

    async def fake_send(event):
        sent_events.append(event)
        return ["evt_q1"]

    monkeypatch.setattr(main.inngest_client, "send", fake_send)

    with TestClient(main.app) as client:
        # 1. Cache miss -> 202 queued via Inngest
        r_miss = client.post("/query", json={"question": "How many leave days?", "top_k": 5})
        assert r_miss.status_code == 202
        assert r_miss.json() == {"status": "queued", "cached": False, "event_id": "evt_q1"}
        assert len(sent_events) == 1

        # 2. Workflow runs and populates both embedding and answer caches
        async def fake_step_run(step_id, handler, *args, output_type=None):
            return await handler(*args)

        ctx = SimpleNamespace(
            event=SimpleNamespace(data={"question": "How many leave days?", "top_k": 5}),
            step=SimpleNamespace(run=fake_step_run),
        )
        wf_res = await main.rag_query_pdf_ai._handler(ctx)
        assert wf_res["answer"] == "20 days of paid leave [1]."
        assert embed_calls == 1

        # 3. Same normalized question -> instant 200 cache hit, no Inngest event
        r_hit = client.post("/query", json={"question": "  how many   leave days? ", "top_k": 5})
        assert r_hit.status_code == 200
        body = r_hit.json()
        assert body["cached"] is True
        assert body["answer"] == "20 days of paid leave [1]."
        assert len(sent_events) == 1  # untouched

        # 4. Multi-turn query bypasses cache and enqueues event
        r_mt = client.post(
            "/query",
            json={
                "question": "How many leave days?",
                "top_k": 5,
                "chat_history": [{"role": "user", "content": "Hi"}],
            },
        )
        assert r_mt.status_code == 202
        assert len(sent_events) == 2

        # 5. Cache stats endpoint reports accurate counts
        stats = client.get("/cache/stats")
        assert stats.status_code == 200
        assert stats.json()["hits"]["answer"] == 1
        assert stats.json()["multi_turn_bypasses"] == 1

        # 6. Deleting document invalidates answer cache
        client.delete("/documents/policy.pdf")
        r_after_del = client.post("/query", json={"question": "How many leave days?", "top_k": 5})
        assert r_after_del.status_code == 202

        # 7. Clearing cache works and bumps corpus version
        before_v = client.get("/cache/stats").json()["corpus_version"]
        clear_resp = client.post("/cache/clear")
        assert clear_resp.status_code == 200
        assert clear_resp.json()["corpus_version"] > before_v


def test_documents_endpoint_uses_cache_and_delete_cleans_file(
    tmp_path,
    monkeypatch,
    in_memory_store,
    isolated_cache,
):
    monkeypatch.setattr(main.settings, "upload_dir", str(tmp_path))
    pdf_file = tmp_path / "cached.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n")

    list_calls = 0
    orig_list = in_memory_store.list_sources

    def counting_list():
        nonlocal list_calls
        list_calls += 1
        return orig_list()

    monkeypatch.setattr(in_memory_store, "list_sources", counting_list)

    in_memory_store.upsert(
        ids=["00000000-0000-0000-0000-000000000055"],
        vectors=[[1.0, 0.0, 0.0, 0.0]],
        payloads=[{"source_id": "cached.pdf", "text": "Content", "page_label": "1"}],
    )

    with TestClient(main.app) as client:
        assert client.get("/documents").status_code == 200
        assert client.get("/documents").status_code == 200
        assert list_calls == 1  # second call served from cache

        client.delete("/documents/cached.pdf")
        assert not pdf_file.exists()  # uploaded file removed on delete

        assert client.get("/documents").json()["total_chunks"] == 0
        assert list_calls == 2  # invalidated by delete


@pytest.mark.asyncio
async def test_run_status_endpoint_tracks_workflow_lifecycle(
    monkeypatch,
    in_memory_store,
    isolated_cache,
):
    in_memory_store.upsert(
        ids=["00000000-0000-0000-0000-000000000077"],
        vectors=[[1.0, 0.0, 0.0, 0.0]],
        payloads=[
            {
                "source_id": "runbook.pdf",
                "doc_version": "v1",
                "text": "Restarting the worker clears stuck jobs.",
                "page_label": "1",
                "chunk_index": 0,
            }
        ],
    )
    monkeypatch.setattr(main, "embed_texts", lambda texts: [[1.0, 0.0, 0.0, 0.0] for _ in texts])
    monkeypatch.setattr(main.settings, "llm_provider", "gemini")
    monkeypatch.setattr(
        gemini_provider,
        "generate_answer",
        lambda system_prompt, user_prompt, chat_history=None: "Restart the worker [1].",
    )

    async def fake_send(event):
        return ["evt_run_42"]

    monkeypatch.setattr(main.inngest_client, "send", fake_send)

    with TestClient(main.app) as client:
        assert client.get("/runs/nonexistent").status_code == 404

        q_resp = client.post("/query", json={"question": "How to clear stuck jobs?", "top_k": 3})
        assert q_resp.status_code == 202
        event_id = q_resp.json()["event_id"]
        assert client.get(f"/runs/{event_id}").json()["status"] == "Queued"

        async def fake_step_run(step_id, handler, *args, output_type=None):
            return await handler(*args)

        ctx = SimpleNamespace(
            event=SimpleNamespace(
                id=event_id,
                data={"question": "How to clear stuck jobs?", "top_k": 3},
            ),
            step=SimpleNamespace(run=fake_step_run),
        )
        await main.rag_query_pdf_ai._handler(ctx)

        done = client.get(f"/runs/{event_id}")
        assert done.status_code == 200
        assert done.json()["status"] == "Completed"
        assert done.json()["output"]["answer"] == "Restart the worker [1]."
