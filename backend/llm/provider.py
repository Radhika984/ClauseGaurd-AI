"""Provider interface. Swap providers by implementing LLMProvider and changing build_provider()."""
from __future__ import annotations

import logging
from typing import Protocol

from backend.config import Settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Any provider failure (network, quota, blocked/empty response)."""


class LLMTimeout(LLMError):
    """Request exceeded the configured timeout."""


class LLMUnavailable(LLMError):
    """No usable provider (missing key, SDK not installed, unsupported provider)."""


class LLMProvider(Protocol):
    name: str
    model: str

    def generate_json(self, *, system: str, prompt: str, timeout_s: float, max_output_tokens: int) -> str:
        """Return the model's raw text, which the caller must parse and validate."""
        ...


def build_provider(settings: Settings) -> LLMProvider:
    """Create the configured provider or raise LLMUnavailable (never raises anything else)."""
    if settings.llm_provider != "gemini":
        raise LLMUnavailable(f"Unsupported LLM_PROVIDER '{settings.llm_provider}' (only 'gemini' is implemented).")
    if not settings.gemini_api_key:
        raise LLMUnavailable("GEMINI_API_KEY is not set.")
    from backend.llm.gemini_provider import GeminiProvider

    return GeminiProvider(api_key=settings.gemini_api_key, model=settings.llm_model)
