"""
The only file that talks to an LLM provider (Groq's OpenAI-compatible REST API, via httpx).
Swapping provider is a one-file change. The API key is read from server settings and is
never logged, returned or placed in an error message.

The LLM is used for narration and intent parsing ONLY: it never decides an allocation and
is never the source of a number (see grounding.py for how that is enforced).
"""
import asyncio
import logging
from typing import Protocol

import httpx

from shared.config import get_settings

logger = logging.getLogger("quantai.explainability.llm")

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
REQUEST_TIMEOUT_SECONDS = 30.0
# Reasoning models (gpt-oss) spend part of this budget on hidden reasoning before the answer,
# so it must be generous; a reply cut off by the limit is rejected, never shown.
MAX_ATTEMPTS = 3
MAX_RETRY_WAIT_SECONDS = 20.0
MAX_OUTPUT_TOKENS = 2000


def _retry_delay(response) -> float:
    """Honour the provider's Retry-After (free tiers rate-limit), capped; else a short pause."""
    try:
        return min(max(float(response.headers.get("retry-after", 1.0)), 0.5), MAX_RETRY_WAIT_SECONDS)
    except (TypeError, ValueError, AttributeError):
        return 1.0


class LlmUnavailableError(Exception):
    """No key configured, or the provider failed. Callers degrade or return 503."""


class LlmTruncatedError(LlmUnavailableError):
    """The reply hit the token limit and is incomplete."""


class LlmClient(Protocol):
    model_name: str

    async def complete(self, messages: list[dict[str, str]], json_mode: bool = False) -> str: ...


class GroqClient:
    def __init__(self, api_key: str | None, model: str) -> None:
        self._api_key = api_key
        self.model_name = model

    async def complete(self, messages: list[dict[str, str]], json_mode: bool = False) -> str:
        if not self._api_key:
            raise LlmUnavailableError("GROQ_API_KEY is not configured on the server")

        payload: dict = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0,
            "max_tokens": MAX_OUTPUT_TOKENS,
        }
        if self.model_name.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"  # narration needs no deep reasoning; keeps latency down
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self._api_key}"}

        last_error = "unknown error"
        for attempt in range(MAX_ATTEMPTS):
            try:
                async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as http:
                    response = await http.post(GROQ_CHAT_URL, json=payload, headers=headers)
                if response.status_code == 200:
                    choice = response.json()["choices"][0]
                    if choice.get("finish_reason") == "length":
                        raise LlmTruncatedError("language model reply was cut off at the token limit")
                    return choice["message"]["content"] or ""
                last_error = f"HTTP {response.status_code}"
                if response.status_code not in (429, 500, 502, 503, 504):
                    break
                delay = _retry_delay(response)
            except LlmTruncatedError:
                raise
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last_error = type(exc).__name__
                delay = 1.0
            if attempt < MAX_ATTEMPTS - 1:
                await asyncio.sleep(delay)
        logger.warning("LLM request failed: %s", last_error)
        raise LlmUnavailableError(f"language model request failed ({last_error})")


def get_llm_client() -> LlmClient:
    """FastAPI dependency; tests override it with a scripted fake."""
    settings = get_settings()
    return GroqClient(settings.groq_api_key, settings.groq_model)
