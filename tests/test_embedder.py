from types import SimpleNamespace

import pytest

from app.config.settings import Settings
from app.ingestion import embedder, local_embedder


def test_embed_texts_empty_returns_empty_without_api_call(monkeypatch):
    called = False

    def fail_if_called():
        nonlocal called
        called = True
        raise AssertionError("OpenAI client should not be initialized for empty input")

    monkeypatch.setattr(embedder, "_get_openai_client", fail_if_called)
    assert embedder.embed_texts([]) == []
    assert not called


def test_embed_texts_missing_openai_api_key_raises(monkeypatch):
    monkeypatch.setattr(embedder, "_openai_client", None)
    monkeypatch.setattr(
        embedder,
        "get_settings",
        lambda: Settings(_env_file=None, embed_provider="openai", openai_api_key=""),
    )
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        embedder.embed_texts(["hello"])


def test_embed_texts_openai_batches_requests_and_passes_dimensions(monkeypatch):
    recorded_calls: list[dict] = []

    class FakeEmbeddings:
        def create(self, model, input, dimensions):
            recorded_calls.append(
                {"model": model, "input": list(input), "dimensions": dimensions}
            )
            return SimpleNamespace(
                data=[
                    SimpleNamespace(embedding=[float(len(text))] * dimensions)
                    for text in input
                ]
            )

    fake_client = SimpleNamespace(embeddings=FakeEmbeddings())
    monkeypatch.setattr(embedder, "_get_openai_client", lambda: fake_client)
    monkeypatch.setattr(
        embedder,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            embed_provider="openai",
            openai_api_key="sk-test-123",
            openai_embed_model="text-embedding-3-large",
            openai_embed_dim=8,
            embed_batch_size=2,
        ),
    )

    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    vectors = embedder.embed_texts(texts)

    assert len(recorded_calls) == 3
    assert [len(c["input"]) for c in recorded_calls] == [2, 2, 1]
    assert all(c["dimensions"] == 8 for c in recorded_calls)
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_embed_texts_local_dispatches_to_local_embedder(monkeypatch):
    monkeypatch.setattr(
        embedder,
        "get_settings",
        lambda: Settings(_env_file=None, embed_provider="local"),
    )
    monkeypatch.setattr(
        local_embedder,
        "embed_texts",
        lambda texts: [[0.5, 0.5] for _ in texts],
    )
    assert embedder.embed_texts(["hello"]) == [[0.5, 0.5]]
