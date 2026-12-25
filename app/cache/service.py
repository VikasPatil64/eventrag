"""
Versioned caching layer for EventRAG.

Provides three safe, high-ROI caches:
1. Exact answer cache (single-turn queries only, skips Inngest + Qdrant + LLM on hit)
2. Query embedding cache (skips OpenAI API or local CPU encoding on hit)
3. Document list cache (avoids full Qdrant scroll on every sidebar rerun)

Invalidation is versioned: every successful ingest or delete bumps
``corpus_version``, instantly making older versioned answer and document-list
keys unreachable while letting them expire naturally via TTL.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from typing import Any

from app.config.settings import Settings, get_settings
from app.utils.logging_config import get_logger

logger = get_logger(__name__)

_KEY_PREFIX = "eventrag:cache"
_VERSION_KEY = f"{_KEY_PREFIX}:corpus_version"
_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def _hash_payload(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class InMemoryTTLCache:
    """Thread-safe bounded LRU cache with per-key TTL expiration."""

    def __init__(self, max_items: int = 1024) -> None:
        self.max_items = max(1, max_items)
        self._store: OrderedDict[str, tuple[str, float | None]] = OrderedDict()
        self._counters: dict[str, int] = {}
        self._lock = threading.Lock()

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._store.items() if exp is not None and exp <= now]
        for k in expired:
            self._store.pop(k, None)

    def get(self, key: str) -> str | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if expires_at is not None and expires_at <= now:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        now = time.monotonic()
        expires_at = now + ttl_seconds
        with self._lock:
            self._store[key] = (value, expires_at)
            self._store.move_to_end(key)
            if len(self._store) > self.max_items:
                self._evict_expired(now)
            while len(self._store) > self.max_items:
                self._store.popitem(last=False)

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    def get_int(self, key: str, default: int = 1) -> int:
        with self._lock:
            return self._counters.get(key, default)

    def incr(self, key: str, start: int = 1) -> int:
        with self._lock:
            val = self._counters.get(key, start) + 1
            self._counters[key] = val
            return val

    def clear_namespace(self, prefix: str) -> None:
        with self._lock:
            keys = [k for k in self._store if k.startswith(prefix)]
            for k in keys:
                self._store.pop(k, None)

    def size(self) -> int:
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            return len(self._store)


class RedisCacheBackend:
    """Fail-open Redis cache backend."""

    def __init__(self, redis_url: str, client: Any | None = None) -> None:
        self.redis_url = redis_url
        if client is not None:
            self._client = client
        else:
            import redis

            self._client = redis.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            # Fail fast during backend selection if Redis is unreachable.
            self._client.ping()

    def get(self, key: str) -> str | None:
        try:
            return self._client.get(key)
        except Exception as exc:
            logger.warning("Redis GET failed (failing open): %s", exc)
            return None

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        try:
            self._client.setex(key, ttl_seconds, value)
        except Exception as exc:
            logger.warning("Redis SETEX failed (failing open): %s", exc)

    def delete(self, key: str) -> None:
        try:
            self._client.delete(key)
        except Exception as exc:
            logger.warning("Redis DELETE failed (failing open): %s", exc)

    def get_int(self, key: str, default: int = 1) -> int:
        try:
            raw = self._client.get(key)
            if raw is None:
                return default
            return int(raw)
        except Exception as exc:
            logger.warning("Redis GET int failed (failing open): %s", exc)
            return default

    def incr(self, key: str, start: int = 1) -> int:
        try:
            # Ensure counter starts at `start` before incrementing if absent.
            self._client.setnx(key, start)
            return int(self._client.incr(key))
        except Exception as exc:
            logger.warning("Redis INCR failed (failing open): %s", exc)
            return start + 1

    def clear_namespace(self, prefix: str) -> None:
        try:
            pattern = f"{prefix}*"
            batch: list[str] = []
            for key in self._client.scan_iter(match=pattern, count=200):
                if key == _VERSION_KEY:
                    continue
                batch.append(key)
                if len(batch) >= 200:
                    self._client.delete(*batch)
                    batch.clear()
            if batch:
                self._client.delete(*batch)
        except Exception as exc:
            logger.warning("Redis clear_namespace failed: %s", exc)

    def size(self) -> int | None:
        return None


def _select_backend(
    settings: Settings,
) -> tuple[str, InMemoryTTLCache | RedisCacheBackend]:
    choice = settings.cache_backend
    redis_url = settings.redis_url.strip()

    if choice == "redis":
        if not redis_url:
            raise ValueError("CACHE_BACKEND=redis requires REDIS_URL to be set.")
        logger.info("Connecting to Redis cache at %s", redis_url)
        return "redis", RedisCacheBackend(redis_url)

    if choice == "auto" and redis_url:
        try:
            backend = RedisCacheBackend(redis_url)
            logger.info("Using Redis cache backend at %s", redis_url)
            return "redis", backend
        except Exception as exc:
            logger.warning(
                "Redis unavailable at %s (%s) — falling back to in-memory cache.",
                redis_url,
                exc,
            )

    logger.info(
        "Using in-memory TTL cache backend (max_items=%d).",
        settings.cache_max_memory_items,
    )
    return "memory", InMemoryTTLCache(max_items=settings.cache_max_memory_items)


class RAGCache:
    """High-level caching facade for answers, embeddings, and document listings."""

    def __init__(
        self,
        settings: Settings | None = None,
        backend: InMemoryTTLCache | RedisCacheBackend | None = None,
        backend_name: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.enabled = self.settings.cache_enabled
        if backend is not None:
            self._backend = backend
            self.backend_name = backend_name or type(backend).__name__
        elif self.enabled:
            self.backend_name, self._backend = _select_backend(self.settings)
        else:
            self.backend_name = "disabled"
            self._backend = InMemoryTTLCache(max_items=1)

        self._stats_lock = threading.Lock()
        self._hits: dict[str, int] = {"answer": 0, "embedding": 0, "documents": 0}
        self._misses: dict[str, int] = {"answer": 0, "embedding": 0, "documents": 0}
        self._bypasses: int = 0

    def _record_hit(self, bucket: str) -> None:
        with self._stats_lock:
            self._hits[bucket] += 1

    def _record_miss(self, bucket: str) -> None:
        with self._stats_lock:
            self._misses[bucket] += 1

    def _record_bypass(self) -> None:
        with self._stats_lock:
            self._bypasses += 1

    # ── Corpus versioning ───────────────────────────────────────────────────

    def get_corpus_version(self) -> int:
        if not self.enabled:
            return 1
        return self._backend.get_int(_VERSION_KEY, default=1)

    def invalidate_corpus(self) -> int:
        """Bump corpus_version so all stale answer and doc-list entries are bypassed."""
        if not self.enabled:
            return 1
        new_version = self._backend.incr(_VERSION_KEY, start=1)
        logger.info("Cache invalidated — corpus_version=%d.", new_version)
        return new_version

    # ── Key builders ────────────────────────────────────────────────────────

    def _answer_key(
        self,
        question: str,
        *,
        top_k: int,
        source_ids: list[str] | None,
        corpus_version: int,
        settings: Settings,
    ) -> str:
        payload = {
            "q": _normalize_text(question),
            "source_ids": sorted(set(source_ids)) if source_ids else ["__ALL__"],
            "top_k": int(top_k),
            "threshold": round(float(settings.qdrant_score_threshold), 6),
            "collection": settings.qdrant_collection,
            "embed_provider": settings.embed_provider,
            "embed_model": settings.active_embed_model,
            "embed_dim": settings.active_embed_dim,
            "llm_provider": settings.llm_provider,
            "llm_model": settings.active_llm_model,
            "corpus_version": corpus_version,
        }
        return f"{_KEY_PREFIX}:ans:{_hash_payload(payload)}"

    def _embedding_key(self, text: str, *, settings: Settings) -> str:
        payload = {
            "t": _normalize_text(text),
            "embed_provider": settings.embed_provider,
            "embed_model": settings.active_embed_model,
            "embed_dim": settings.active_embed_dim,
        }
        return f"{_KEY_PREFIX}:emb:{_hash_payload(payload)}"

    def _documents_key(self, *, corpus_version: int, settings: Settings) -> str:
        payload = {
            "collection": settings.qdrant_collection,
            "corpus_version": corpus_version,
        }
        return f"{_KEY_PREFIX}:docs:{_hash_payload(payload)}"

    # ── Answer cache ────────────────────────────────────────────────────────

    def get_answer(
        self,
        question: str,
        *,
        top_k: int,
        source_ids: list[str] | None = None,
        chat_history: list[dict[str, str]] | None = None,
        settings: Settings | None = None,
        corpus_version: int | None = None,
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        # Multi-turn follow-ups depend on conversation state and must not share cached answers.
        if chat_history:
            self._record_bypass()
            return None
        if not question or not question.strip():
            return None

        cfg = settings or self.settings
        version = corpus_version if corpus_version is not None else self.get_corpus_version()
        key = self._answer_key(
            question,
            top_k=top_k,
            source_ids=source_ids,
            corpus_version=version,
            settings=cfg,
        )
        raw = self._backend.get(key)
        if raw is None:
            self._record_miss("answer")
            return None

        try:
            data = json.loads(raw)
        except Exception:
            self._backend.delete(key)
            self._record_miss("answer")
            return None

        self._record_hit("answer")
        data["cached"] = True
        return data

    def set_answer(
        self,
        question: str,
        result: dict[str, Any],
        *,
        top_k: int,
        source_ids: list[str] | None = None,
        chat_history: list[dict[str, str]] | None = None,
        settings: Settings | None = None,
        corpus_version: int | None = None,
    ) -> None:
        if not self.enabled or chat_history or not question or not question.strip():
            return

        cfg = settings or self.settings
        version = corpus_version if corpus_version is not None else self.get_corpus_version()
        key = self._answer_key(
            question,
            top_k=top_k,
            source_ids=source_ids,
            corpus_version=version,
            settings=cfg,
        )
        is_empty = int(result.get("num_contexts", 0)) == 0
        ttl = (
            cfg.cache_empty_answer_ttl_seconds
            if is_empty
            else cfg.cache_answer_ttl_seconds
        )
        if ttl <= 0:
            return

        to_store = {k: v for k, v in result.items() if k != "cached"}
        self._backend.set(key, json.dumps(to_store), ttl)

    # ── Embedding cache ─────────────────────────────────────────────────────

    def get_embedding(
        self,
        text: str,
        *,
        settings: Settings | None = None,
    ) -> list[float] | None:
        if not self.enabled or not text or not text.strip():
            return None
        cfg = settings or self.settings
        key = self._embedding_key(text, settings=cfg)
        raw = self._backend.get(key)
        if raw is None:
            self._record_miss("embedding")
            return None
        try:
            vec = json.loads(raw)
        except Exception:
            self._backend.delete(key)
            self._record_miss("embedding")
            return None
        self._record_hit("embedding")
        return vec

    def set_embedding(
        self,
        text: str,
        vector: list[float],
        *,
        settings: Settings | None = None,
    ) -> None:
        if not self.enabled or not text or not text.strip() or not vector:
            return
        cfg = settings or self.settings
        ttl = cfg.cache_embedding_ttl_seconds
        if ttl <= 0:
            return
        key = self._embedding_key(text, settings=cfg)
        self._backend.set(key, json.dumps(vector), ttl)

    # ── Document list cache ─────────────────────────────────────────────────

    def get_documents(
        self,
        *,
        settings: Settings | None = None,
        corpus_version: int | None = None,
    ) -> list[dict[str, Any]] | None:
        if not self.enabled:
            return None
        cfg = settings or self.settings
        version = corpus_version if corpus_version is not None else self.get_corpus_version()
        key = self._documents_key(corpus_version=version, settings=cfg)
        raw = self._backend.get(key)
        if raw is None:
            self._record_miss("documents")
            return None
        try:
            docs = json.loads(raw)
        except Exception:
            self._backend.delete(key)
            self._record_miss("documents")
            return None
        self._record_hit("documents")
        return docs

    def set_documents(
        self,
        documents: list[dict[str, Any]],
        *,
        settings: Settings | None = None,
        corpus_version: int | None = None,
    ) -> None:
        if not self.enabled:
            return
        cfg = settings or self.settings
        ttl = cfg.cache_doc_list_ttl_seconds
        if ttl <= 0:
            return
        version = corpus_version if corpus_version is not None else self.get_corpus_version()
        key = self._documents_key(corpus_version=version, settings=cfg)
        self._backend.set(key, json.dumps(documents), ttl)

    # ── Workflow run status store ───────────────────────────────────────────

    def _run_key(self, event_id: str) -> str:
        return f"{_KEY_PREFIX}:run:{event_id}"

    def set_run_status(
        self,
        event_id: str,
        status: str,
        *,
        output: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        """Persist workflow run state so clients poll FastAPI instead of Inngest directly."""
        if not event_id:
            return
        payload: dict[str, Any] = {
            "event_id": event_id,
            "status": status,
            "updated_at": time.time(),
        }
        if output is not None:
            payload["output"] = output
        if error is not None:
            payload["error"] = error
        ttl = max(60, self.settings.cache_run_ttl_seconds)
        self._backend.set(self._run_key(event_id), json.dumps(payload), ttl)

    def get_run_status(self, event_id: str) -> dict[str, Any] | None:
        """Retrieve workflow run state for *event_id*, or None if unknown/expired."""
        if not event_id:
            return None
        raw = self._backend.get(self._run_key(event_id))
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except Exception:
            self._backend.delete(self._run_key(event_id))
            return None

    # ── Admin & stats ───────────────────────────────────────────────────────

    def clear(self) -> int:
        """Clear cached entries and bump corpus_version."""
        if not self.enabled:
            return 1
        self._backend.clear_namespace(f"{_KEY_PREFIX}:")
        return self.invalidate_corpus()

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            hits = dict(self._hits)
            misses = dict(self._misses)
            bypasses = self._bypasses

        total_hits = sum(hits.values())
        total_misses = sum(misses.values())
        total_lookups = total_hits + total_misses
        hit_rate = round(total_hits / total_lookups, 4) if total_lookups else 0.0

        return {
            "enabled": self.enabled,
            "backend": self.backend_name,
            "corpus_version": self.get_corpus_version(),
            "hits": hits,
            "misses": misses,
            "total_hits": total_hits,
            "total_misses": total_misses,
            "hit_rate": hit_rate,
            "multi_turn_bypasses": bypasses,
            "items": self._backend.size() if self.enabled else 0,
        }


@lru_cache(maxsize=1)
def get_cache() -> RAGCache:
    """Return the singleton RAGCache instance."""
    return RAGCache(settings=get_settings())


def reset_cache() -> None:
    """Clear the cached RAGCache singleton (primarily for tests)."""
    get_cache.cache_clear()
