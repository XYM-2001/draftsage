"""Google Gemini Developer API provider using `google-genai` Interactions API.

Adheres strictly to current Gemini API guidelines:
- Uses `google-genai >= 3.8.0` (`from google import genai`) and `client.interactions.create(...)`.
- Defaults to `gemini-4-hydrogen` (configurable to `gemini-4-neon`, `gemini-4-carbon`,
  `gemini-3.5-flash-lite`; never legacy `gemini-2.5-*` / `gemini-2.0-*` / `gemini-1.5-*`).
- Omits deprecated sampling params (`temperature`, `top_p`, `top_k`) on Gemini 4 models.
- Enforces strict JSON Schema output via `response_format`.
"""

from __future__ import annotations

import asyncio
from typing import Any

from draftsage.config import ProviderConfig, SecretStore
from draftsage.llm.providers.base import (
    LLMCallResult,
    LLMProvider,
    ProviderUnavailableError,
    QuotaExhaustedError,
    looks_like_quota_error,
)
from draftsage.llm.schemas import (
    TokenUsage,
    compact_llm_json_schema,
    parse_llm_recommendation_payload,
)

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEPRECATED_PREFIXES = ("gemini-2.5", "gemini-2.0", "gemini-1.5", "gemini-1.0", "gemini-4-argon")


def normalize_gemini_model(model: str | None) -> str:
    chosen = (model or DEFAULT_GEMINI_MODEL).strip()
    if any(chosen.startswith(prefix) for prefix in DEPRECATED_PREFIXES):
        return DEFAULT_GEMINI_MODEL
    return chosen


class GeminiApiProvider(LLMProvider):
    provider_id = "gemini_api"
    display_name = "Gemini API (Google AI Studio)"
    quota_note = (
        "Automatic fallback using official `google-genai` Interactions API "
        "(gemini-4-hydrogen / gemini-4-neon / gemini-3.5-flash-lite). "
        "Create a key at https://aistudio.google.com/app/api-keys."
    )

    def __init__(self, config: ProviderConfig, secrets: SecretStore) -> None:
        self.config = config
        self.secrets = secrets

    async def check_availability(self) -> tuple[bool, str]:
        if not self.secrets.has_key("GEMINI_API_KEY"):
            return (
                False,
                "Missing GEMINI_API_KEY. Set it in Settings or .env (https://aistudio.google.com/app/api-keys).",
            )
        model = normalize_gemini_model(self.config.model)
        return (True, f"Ready (Interactions API · {model}).")

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        api_key = self.secrets.get("GEMINI_API_KEY")
        if not api_key:
            raise ProviderUnavailableError(
                "GEMINI_API_KEY is not configured. Get an API key at https://aistudio.google.com/app/api-keys."
            )

        model = normalize_gemini_model(self.config.model)
        schema = compact_llm_json_schema()

        def _invoke_sync() -> Any:
            from google import genai

            client = genai.Client(api_key=api_key)
            return client.interactions.create(
                model=model,
                system_instruction=system_instruction,
                input=user_prompt,
                generation_config={
                    "thinking_level": self.config.thinking_level or "minimal",
                    "max_output_tokens": 1100,
                },
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema,
                },
                store=False,
            )

        try:
            interaction = await asyncio.wait_for(
                asyncio.to_thread(_invoke_sync),
                timeout=self.config.timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise ProviderUnavailableError(
                f"Gemini API timed out after {int(self.config.timeout_seconds)}s."
            ) from exc
        except Exception as exc:
            msg = str(exc)
            if looks_like_quota_error(msg):
                raise QuotaExhaustedError(f"Gemini API quota/rate limit reached: {msg}") from exc
            raise ProviderUnavailableError(f"Gemini API request failed: {msg}") from exc

        output_text = getattr(interaction, "output_text", None)
        if not output_text or not str(output_text).strip():
            raise ProviderUnavailableError("Gemini API returned empty output_text.")

        cleaned = str(output_text).strip()
        if cleaned.startswith("```"):
            import re

            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned).strip()

        try:
            payload = parse_llm_recommendation_payload(cleaned)
        except Exception as exc:
            raise ProviderUnavailableError(
                f"Gemini API output failed schema validation: {exc}"
            ) from exc

        raw_usage = getattr(interaction, "usage", None)
        usage = TokenUsage(
            input_tokens=int(getattr(raw_usage, "total_input_tokens", 0) or getattr(raw_usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(raw_usage, "total_output_tokens", 0) or getattr(raw_usage, "output_tokens", 0) or 0),
            thinking_tokens=int(getattr(raw_usage, "total_thought_tokens", 0) or getattr(raw_usage, "thinking_tokens", 0) or 0),
            total_tokens=int(getattr(raw_usage, "total_tokens", 0) or 0),
        )
        if usage.total_tokens == 0:
            usage.total_tokens = usage.input_tokens + usage.output_tokens + usage.thinking_tokens

        return LLMCallResult(
            payload=payload,
            provider_id=self.provider_id,
            model_used=model,
            usage=usage,
        )
