import threading
import time
from unittest.mock import MagicMock

import pytest

from app.cache.service import InMemoryTTLCache, RAGCache, RedisCacheBackend
from app.config.settings import Settings


def _make_settings(**overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "cache_enabled": True,
        "cache_backend": "memory",
        "cache_answer_ttl_seconds": 60,
        "cache_empty_answer_ttl_seconds": 5,
        "cache_embedding_ttl_seconds": 60,
        "cache_doc_list_ttl_seconds": 60,
        "cache_max_memory_items": 100,
        "qdrant_collection": "test_docs",
        "qdrant_score_threshold": 0.3,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_in_memory_cache_ttl_and_lru_eviction():
    cache = InMemoryTTLCache(max_items=2)
    cache.set("k1", "v1", ttl_seconds=60)
    cache.set("k2", "v2", ttl_seconds=60)
    # Access k1 so k2 becomes least recently used
    assert cache.get("k1") == "v1"
    cache.set("k3", "v3", ttl_seconds=60)

    assert cache.get("k2") is None
    assert cache.get("k1") == "v1"
    assert cache.get("k3") == "v3"

    # Short TTL expires
    cache.set("short", "temp", ttl_seconds=1)
    assert cache.get("short") == "temp"
    time.sleep(1.05)
    assert cache.get("short") is None


def test_answer_cache_normalization_key_sensitivity_and_multi_turn_bypass():
    settings = _make_settings()
    cache = RAGCache(settings=settings)

    sample = {
        "answer": "EventRAG uses Qdrant [1].",
        "sources": ["arch.pdf"],
        "num_contexts": 1,
        "citations": [],
    }
    cache.set_answer(
        "  What   does EventRAG use? ",
        sample,
        top_k=5,
        source_ids=["b.pdf", "a.pdf"],
        settings=settings,
    )

    # Normalized question + reordered source_ids hits the cache
    hit = cache.get_answer(
        "what does eventrag use?",
        top_k=5,
        source_ids=["a.pdf", "b.pdf"],
        settings=settings,
    )
    assert hit is not None
    assert hit["cached"] is True
    assert hit["answer"] == "EventRAG uses Qdrant [1]."

    # Different top_k / source filter / model / threshold misses
    assert (
        cache.get_answer(
            "what does eventrag use?",
            top_k=3,
            source_ids=["a.pdf", "b.pdf"],
            settings=settings,
        )
        is None
    )
    assert (
        cache.get_answer(
            "what does eventrag use?",
            top_k=5,
            source_ids=["a.pdf"],
            settings=settings,
        )
        is None
    )
    other_model = _make_settings(gemini_llm_model="gemini-2.5-pro")
    assert (
        cache.get_answer(
            "what does eventrag use?",
            top_k=5,
            source_ids=["a.pdf", "b.pdf"],
            settings=other_model,
        )
        is None
    )

    # Multi-turn follow-up bypasses answer cache completely
    assert (
        cache.get_answer(
            "what does eventrag use?",
            top_k=5,
            source_ids=["a.pdf", "b.pdf"],
            chat_history=[{"role": "user", "content": "Tell me about EventRAG"}],
            settings=settings,
        )
        is None
    )
    stats = cache.stats()
    assert stats["hits"]["answer"] == 1
    assert stats["misses"]["answer"] == 3
    assert stats["multi_turn_bypasses"] == 1


def test_corpus_version_invalidation_and_empty_answer_ttl():
    settings = _make_settings(cache_empty_answer_ttl_seconds=1)
    cache = RAGCache(settings=settings)

    v1 = cache.get_corpus_version()
    cache.set_answer(
        "Who owns this?",
        {"answer": "Alice", "sources": ["a.pdf"], "num_contexts": 1, "citations": []},
        top_k=5,
        settings=settings,
        corpus_version=v1,
    )
    cache.set_documents([{"source_id": "a.pdf", "chunk_count": 3}], settings=settings, corpus_version=v1)

    assert cache.get_answer("Who owns this?", top_k=5, settings=settings) is not None
    assert cache.get_documents(settings=settings) == [{"source_id": "a.pdf", "chunk_count": 3}]

    # Bump version -> instant invalidation without scanning
    v2 = cache.invalidate_corpus()
    assert v2 > v1
    assert cache.get_answer("Who owns this?", top_k=5, settings=settings) is None
    assert cache.get_documents(settings=settings) is None

    # Writing under old version v1 does not pollute v2
    cache.set_answer(
        "Who owns this?",
        {"answer": "Old Alice", "sources": ["a.pdf"], "num_contexts": 1, "citations": []},
        top_k=5,
        settings=settings,
        corpus_version=v1,
    )
    assert cache.get_answer("Who owns this?", top_k=5, settings=settings) is None

    # Empty result uses shorter empty TTL
    cache.set_answer(
        "Missing fact?",
        {"answer": "Not found", "sources": [], "num_contexts": 0, "citations": []},
        top_k=5,
        settings=settings,
    )
    assert cache.get_answer("Missing fact?", top_k=5, settings=settings) is not None
    time.sleep(1.05)
    assert cache.get_answer("Missing fact?", top_k=5, settings=settings) is None


def test_embedding_cache_and_disabled_mode():
    settings = _make_settings()
    cache = RAGCache(settings=settings)

    assert cache.get_embedding("Hello world", settings=settings) is None
    cache.set_embedding("Hello world", [0.1, 0.2, 0.3], settings=settings)
    assert cache.get_embedding("  hello   world ", settings=settings) == [0.1, 0.2, 0.3]

    # Disabled cache never returns hits or stores entries
    disabled = RAGCache(settings=_make_settings(cache_enabled=False))
    disabled.set_embedding("Hello world", [0.1, 0.2], settings=disabled.settings)
    assert disabled.get_embedding("Hello world", settings=disabled.settings) is None
    assert disabled.stats()["enabled"] is False
    assert disabled.stats()["backend"] == "disabled"


def test_redis_backend_fails_open_on_errors():
    broken = MagicMock()
    broken.get.side_effect = RuntimeError("connection lost")
    broken.setex.side_effect = RuntimeError("connection lost")
    broken.delete.side_effect = RuntimeError("connection lost")
    broken.setnx.side_effect = RuntimeError("connection lost")
    broken.incr.side_effect = RuntimeError("connection lost")

    backend = RedisCacheBackend("redis://localhost:6379/0", client=broken)
    assert backend.get("k") is None
    backend.set("k", "v", ttl_seconds=10)
    backend.delete("k")
    assert backend.get_int("ver", default=1) == 1
    assert backend.incr("ver", start=1) == 2


def test_auto_backend_falls_back_to_memory_when_redis_unreachable():
    settings = _make_settings(
        cache_backend="auto",
        redis_url="redis://127.0.0.1:6399/0",  # unlikely to be running
    )
    cache = RAGCache(settings=settings)
    assert cache.backend_name == "memory"


def test_in_memory_cache_thread_safety():
    cache = InMemoryTTLCache(max_items=500)
    errors: list[Exception] = []

    def worker(worker_id: int) -> None:
        try:
            for i in range(50):
                key = f"w{worker_id}:{i}"
                cache.set(key, str(i), ttl_seconds=30)
                cache.get(key)
                cache.incr("shared")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    # `incr` starts from default start=1, so 300 increments yield 301.
    assert cache.get_int("shared", default=1) == 301
