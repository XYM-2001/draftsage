"""OpenAI-compatible LLM provider (supports OpenAI, OpenRouter, Groq, Ollama, LM Studio)."""

from __future__ import annotations

import json
from typing import Any

import httpx

from draftsage.config import ProviderConfig, SecretStore
from draftsage.llm.providers.base import (
    LLMCallResult,
    LLMProvider,
    ProviderUnavailableError,
    QuotaExhaustedError,
    looks_like_quota_error,
)
from draftsage.llm.schemas import DraftRecommendationPayload, TokenUsage


class OpenAICompatibleProvider(LLMProvider):
    provider_id = "openai_compatible"
    display_name = "OpenAI-Compatible / Local LLM"
    quota_note = (
        "Connects to any OpenAI-compatible API endpoint (Ollama, LM Studio, OpenRouter, "
        "Groq, or OpenAI). Local Ollama requires no API key."
    )

    def __init__(self, config: ProviderConfig, secrets: SecretStore) -> None:
        self.config = config
        self.secrets = secrets

    def _is_local_endpoint(self) -> bool:
        url = (self.config.base_url or "").lower()
        return "localhost" in url or "127.0.0.1" in url

    async def check_availability(self) -> tuple[bool, str]:
        if not self.config.base_url:
            return (False, "Base URL not configured.")
        if not self._is_local_endpoint() and not self.secrets.has_key("OPENAI_API_KEY"):
            return (False, "Missing OPENAI_API_KEY for remote OpenAI-compatible endpoint.")
        return (True, f"Configured ({self.config.base_url} · {self.config.model}).")

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        base_url = (self.config.base_url or "").rstrip("/")
        if not base_url:
            raise ProviderUnavailableError("OpenAI-compatible base_url is empty.")

        api_key = self.secrets.get("OPENAI_API_KEY")
        if not self._is_local_endpoint() and not api_key:
            raise ProviderUnavailableError("OPENAI_API_KEY is required for remote endpoint.")

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        schema_json = json.dumps(DraftRecommendationPayload.model_json_schema(), indent=2)
        body = {
            "model": self.config.model or "qwen2.5:14b",
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"{system_instruction}\n\n"
                        f"Respond with valid JSON strictly matching this schema:\n{schema_json}"
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
        }

        try:
            async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
                resp = await client.post(
                    f"{base_url}/chat/completions", headers=headers, json=body
                )
        except Exception as exc:
            raise ProviderUnavailableError(f"OpenAI-compatible connection failed: {exc}") from exc

        if resp.status_code == 429:
            raise QuotaExhaustedError(f"OpenAI-compatible rate limit / quota exceeded: {resp.text[:300]}")
        if resp.status_code >= 400:
            if looks_like_quota_error(resp.text):
                raise QuotaExhaustedError(f"OpenAI-compatible quota error: {resp.text[:300]}")
            raise ProviderUnavailableError(
                f"OpenAI-compatible HTTP {resp.status_code}: {resp.text[:300]}"
            )

        try:
            data = resp.json()
            choices = data.get("choices") if isinstance(data, dict) else None
            content = (
                choices[0].get("message", {}).get("content", "")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict)
                else ""
            )
            cleaned = str(content or "").strip()
            if cleaned.startswith("```"):
                import re

                cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
                cleaned = re.sub(r"\s*```$", "", cleaned).strip()
            if not cleaned:
                raise ProviderUnavailableError("OpenAI-compatible endpoint returned empty message content.")
            payload = DraftRecommendationPayload.model_validate_json(cleaned)
        except ProviderUnavailableError:
            raise
        except Exception as exc:
            raise ProviderUnavailableError(
                f"OpenAI-compatible output failed schema validation: {exc}"
            ) from exc

        raw_usage = data.get("usage") or {}
        usage = TokenUsage(
            input_tokens=int(raw_usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(raw_usage.get("completion_tokens", 0) or 0),
            total_tokens=int(raw_usage.get("total_tokens", 0) or 0),
        )
        return LLMCallResult(
            payload=payload,
            provider_id=self.provider_id,
            model_used=self.config.model or "openai-compat",
            usage=usage,
        )
