"""Gemini implementation using the official `google-genai` SDK (pip install google-genai)."""
from __future__ import annotations

from typing import Any, Optional

from backend.llm.provider import LLMError, LLMTimeout, LLMUnavailable


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str, model: str, client: Optional[Any] = None):
        self.model = model
        if client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise LLMUnavailable("google-genai is not installed (pip install google-genai).") from exc
            client = genai.Client(api_key=api_key)
        self._client = client

    def generate_json(self, *, system: str, prompt: str, timeout_s: float, max_output_tokens: int) -> str:
        config = {
            "system_instruction": system,
            "response_mime_type": "application/json",
            "temperature": 0.2,
            "max_output_tokens": max_output_tokens,
            "http_options": {"timeout": int(timeout_s * 1000)},  # SDK expects milliseconds
        }
        try:
            resp = self._client.models.generate_content(model=self.model, contents=prompt, config=config)
        except Exception as exc:  # noqa: BLE001 - normalised; message kept minimal to avoid leaking request data
            kind = type(exc).__name__
            if "timeout" in kind.lower() or "timed out" in str(exc).lower():
                raise LLMTimeout(f"Gemini request timed out after {timeout_s:.0f}s") from exc
            raise LLMError(f"Gemini request failed ({kind}, code={getattr(exc, 'code', None)})") from exc
        text = getattr(resp, "text", None)
        if not text or not text.strip():
            raise LLMError("Gemini returned an empty or blocked response")
        return text
