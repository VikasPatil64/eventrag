"""
Gemini LLM provider using the google-genai SDK.

Called from main.py when LLM_PROVIDER=gemini, inside a ctx.step.run() block
so Inngest still provides step-level retry and memoisation.
"""

import threading

from app.config.settings import get_settings
from app.utils.logging_config import get_logger

logger = get_logger(__name__)

_client = None
_client_lock = threading.Lock()


def _get_client():
    global _client
    settings = get_settings()
    api_key = settings.gemini_api_key.strip()
    if not api_key or api_key == "your-gemini-api-key-here":
        raise ValueError(
            "GEMINI_API_KEY is missing or still set to the placeholder value. "
            "Set a valid GEMINI_API_KEY in your .env file."
        )
    if _client is None:
        with _client_lock:
            if _client is None:
                from google import genai

                _client = genai.Client(api_key=api_key)
                logger.debug(
                    "Gemini client initialised (model=%s).",
                    settings.gemini_llm_model,
                )
    return _client


def generate_answer(
    system_prompt: str,
    user_prompt: str,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    """
    Call Gemini and return the answer string.

    Raises on API errors so the Inngest step surfaces them cleanly.
    """
    from google.genai import types

    settings = get_settings()
    client = _get_client()

    contents = user_prompt
    if chat_history:
        turns = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in chat_history[-6:]
        )
        contents = f"Recent conversation:\n{turns}\n\n{user_prompt}"

    logger.info("Calling Gemini %s for answer generation.", settings.gemini_llm_model)
    try:
        response = client.models.generate_content(
            model=settings.gemini_llm_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
                max_output_tokens=1024,
            ),
        )
    except Exception as exc:
        logger.error("Gemini inference failed: %s", exc)
        raise

    answer = (response.text or "").strip()
    logger.info("Gemini answer received (%d chars).", len(answer))
    return answer
