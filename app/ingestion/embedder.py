"""
Embedding service — dispatches to local (sentence-transformers) or OpenAI
based on the EMBED_PROVIDER setting.
"""

import threading

from app.config.settings import get_settings
from app.utils.logging_config import get_logger

logger = get_logger(__name__)

# OpenAI client singleton — only instantiated when EMBED_PROVIDER=openai.
_openai_client = None
_client_lock = threading.Lock()


def _get_openai_client():
    global _openai_client
    settings = get_settings()
    api_key = settings.openai_api_key.strip()
    if not api_key or api_key == "sk-proj-your-key-here":
        raise ValueError(
            "OPENAI_API_KEY is missing or still set to the placeholder value. "
            "Set a valid OPENAI_API_KEY in your .env file."
        )
    if _openai_client is None:
        with _client_lock:
            if _openai_client is None:
                from openai import OpenAI

                _openai_client = OpenAI(api_key=api_key)
                logger.debug(
                    "OpenAI embed client initialised (model=%s).",
                    settings.openai_embed_model,
                )
    return _openai_client


def _embed_openai(texts: list[str]) -> list[list[float]]:
    settings = get_settings()
    client = _get_openai_client()
    batch_size = max(1, settings.embed_batch_size)

    logger.info(
        "Embedding %d text(s) with OpenAI %s (dim=%d, batch_size=%d).",
        len(texts),
        settings.openai_embed_model,
        settings.openai_embed_dim,
        batch_size,
    )

    embeddings: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        try:
            response = client.embeddings.create(
                model=settings.openai_embed_model,
                input=batch,
                dimensions=settings.openai_embed_dim,
            )
        except Exception as exc:
            logger.error("OpenAI embedding failed (batch start=%d): %s", start, exc)
            raise
        embeddings.extend(item.embedding for item in response.data)

    logger.info("OpenAI embedding complete — %d vector(s).", len(embeddings))
    return embeddings


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of strings using the configured provider.

    Returns [] immediately for empty input — avoids unnecessary API calls.
    """
    if not texts:
        return []

    settings = get_settings()

    if settings.embed_provider == "local":
        from app.ingestion.local_embedder import embed_texts as _local_embed

        return _local_embed(texts)

    return _embed_openai(texts)
