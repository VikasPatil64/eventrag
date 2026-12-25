"""
Centralised application settings loaded from environment / .env file.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Inngest ─────────────────────────────────────────────────────────────
    inngest_app_id: str = "rag-app"
    inngest_dev_server_url: str = "http://127.0.0.1:8288"
    inngest_is_production: bool = False
    inngest_event_key: str = ""
    inngest_signing_key: str = ""

    # ── Backend API ────────────────────────────────────────────────────────
    api_base_url: str = "http://localhost:8000"

    # ── Provider selection ──────────────────────────────────────────────────
    embed_provider: Literal["local", "openai"] = "local"
    llm_provider: Literal["gemini", "openai"] = "gemini"

    # ── OpenAI ──────────────────────────────────────────────────────────────
    openai_api_key: str = ""
    openai_embed_model: str = "text-embedding-3-large"
    openai_embed_dim: int = 1536
    openai_llm_model: str = "gpt-4o-mini"
    embed_batch_size: int = 64

    # ── Local embeddings (sentence-transformers) ────────────────────────────
    local_embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    local_embed_dim: int = 384

    # ── Gemini ──────────────────────────────────────────────────────────────
    gemini_api_key: str = ""
    gemini_llm_model: str = "gemini-2.5-flash"

    # ── Qdrant ──────────────────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "docs"
    qdrant_score_threshold: float = 0.3
    # Safety guard: never drop existing vectors silently on dim mismatch unless enabled.
    qdrant_recreate_on_dim_mismatch: bool = False

    # ── Caching ─────────────────────────────────────────────────────────────
    cache_enabled: bool = True
    # "auto" uses Redis when REDIS_URL is set and reachable, else falls back to memory.
    cache_backend: Literal["auto", "memory", "redis"] = "auto"
    redis_url: str = ""
    cache_answer_ttl_seconds: int = 86400
    cache_empty_answer_ttl_seconds: int = 300
    cache_embedding_ttl_seconds: int = 86400
    cache_doc_list_ttl_seconds: int = 300
    cache_run_ttl_seconds: int = 3600
    cache_max_memory_items: int = 1024

    # ── Upload ──────────────────────────────────────────────────────────────
    upload_dir: str = "uploads"
    max_upload_size_mb: int = 50

    # ── Chunking ────────────────────────────────────────────────────────────
    chunk_size: int = 1024
    chunk_overlap: int = 200
    default_top_k: int = 5

    @property
    def active_embed_dim(self) -> int:
        """Return the embedding dimension for the active provider."""
        return self.local_embed_dim if self.embed_provider == "local" else self.openai_embed_dim

    @property
    def active_embed_model(self) -> str:
        """Return the embedding model name for the active provider."""
        return self.local_embed_model if self.embed_provider == "local" else self.openai_embed_model

    @property
    def active_llm_model(self) -> str:
        """Return the LLM model name for the active provider."""
        return self.gemini_llm_model if self.llm_provider == "gemini" else self.openai_llm_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance (cached after first call)."""
    return Settings()
