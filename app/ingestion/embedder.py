"""
OpenAI embedding service.

FIX B-04: embed_texts([]) previously called the OpenAI API with an empty
          input list → API returned a 400 error → Inngest step died.
          Now returns [] immediately.

FIX B-15: Added structured logging for every embedding call.

NOTE on dimensions (B-02 background):
  text-embedding-3-large returns 1536 dims by default.
  Settings.openai_embed_dim is set to 1536 to match.
  If you later want 3072 dims you must BOTH:
    1. Set OPENAI_EMBED_DIM=3072 in .env
    2. Pass dimensions=settings.openai_embed_dim to the API call (done here).
  We always pass `dimensions=` now so the collection dim and API output
  stay in sync regardless of which value is configured.
"""

from openai import OpenAI

from app.config.settings import get_settings
from app.utils.logging_config import get_logger

logger = get_logger(__name__)

# Module-level singleton — instantiated once, reused across all calls.
# The original code created a new OpenAI() client on every import of
# data_loader.py which also blocked on network if the API was unreachable.
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    settings = get_settings()
    api_key = settings.openai_api_key.strip()
    if not api_key or api_key == "sk-proj-your-key-here":
        raise ValueError(
            "OPENAI_API_KEY is missing or still set to the placeholder value. "
            "Set a valid OPENAI_API_KEY in your .env file."
        )
    if _client is None:
        _client = OpenAI(api_key=api_key)
        logger.debug("OpenAI client initialised (model=%s)", settings.openai_embed_model)
    return _client


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of strings using the configured OpenAI embedding model.

    Automatically batches requests according to ``settings.embed_batch_size``
    so large documents do not exceed OpenAI API token/item limits.
    Returns an empty list when *texts* is empty (FIX B-04).
    """
    # FIX B-04: guard against empty input — was crashing the Inngest step.
    if not texts:
        logger.debug("embed_texts() called with empty list — returning []")
        return []

    settings = get_settings()
    client = _get_client()
    batch_size = max(1, settings.embed_batch_size)

    logger.info(
        "Embedding %d text(s) with %s (dim=%d, batch_size=%d)",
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
                # Always pass dimensions= so the actual output matches
                # whatever openai_embed_dim is configured to.
                dimensions=settings.openai_embed_dim,
            )
        except Exception as exc:
            logger.error("OpenAI embedding failed (batch start=%d): %s", start, exc)
            raise
        embeddings.extend(item.embedding for item in response.data)

    logger.info("Embedding complete — received %d vector(s)", len(embeddings))
    return embeddings
