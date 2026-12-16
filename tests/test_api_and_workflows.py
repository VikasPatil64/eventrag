from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

import main
from app.config.settings import Settings
from app.llm import gemini_provider
from app.models.schemas import RAGChunkAndSrc
from app.retrieval.vector_store import QdrantStorage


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
