"""Google Gemini Developer API provider using `google-genai` Interactions API.

Adheres strictly to current Gemini API guidelines:
- Uses `google-genai >= 3.8.0` (`from google import genai`) and `client.interactions.create(...)`.
- Defaults to `gemini-helium` (configurable to `gemini-4-hydrogen`, `gemini-3.5-flash-lite`,
  `gemini-4-neon`, `gemini-4-carbon`; never legacy `gemini-2.5-*` / `gemini-2.0-*` / `gemini-1.5-*`).
- Omits deprecated sampling params (`temperature`, `top_p`, `top_k`) on Gemini 4 / Helium models.
- Enforces strict JSON Schema output via `response_format`.
"""

from __future__ import annotations

import asyncio
import time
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

DEFAULT_GEMINI_MODEL = "gemini-helium"
MODEL_ALIASES: dict[str, str] = {
    "gemini-4-helium": "gemini-helium",
}
DEPRECATED_PREFIXES = ("gemini-2.5", "gemini-2.0", "gemini-1.5", "gemini-1.0", "gemini-4-argon")
NO_MINIMAL_THINKING_PREFIXES = ("gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon")
_PRIORITY_ERROR_TOKENS = ("service_tier", "priority", "tier", "not available", "400", "403")


def normalize_gemini_model(model: str | None) -> str:
    chosen = (model or DEFAULT_GEMINI_MODEL).strip()
    if any(chosen.startswith(prefix) for prefix in DEPRECATED_PREFIXES):
        return DEFAULT_GEMINI_MODEL
    return MODEL_ALIASES.get(chosen.lower(), chosen)


def resolve_gemini_thinking_level(model: str, requested_level: str | None) -> str:
    """Keep `minimal` on models that support it (Helium, Flash-Lite); clamp to `low` on Gemini 4-*."""
    level = (requested_level or "minimal").strip().lower()
    if level == "minimal" and model.lower().startswith(NO_MINIMAL_THINKING_PREFIXES):
        return "low"
    return level


def _format_quota_error(msg: str) -> str:
    low = (msg or "").lower()
    if any(tok in low for tok in ("per day", "per_day", "rpd", "daily", "requestsperday")):
        return f"Gemini API daily quota reached: {msg}"
    if any(tok in low for tok in ("per minute", "per_minute", "rpm", "requestsperminute", "too many requests", "rate limit")):
        return f"Gemini API rate limit (RPM) reached: {msg}"
    return f"Gemini API quota/rate limit reached: {msg}"


class GeminiApiProvider(LLMProvider):
    provider_id = "gemini_api"
    display_name = "Gemini API (Google AI Studio)"
    quota_note = (
        "Automatic fallback using official `google-genai` Interactions API "
        "(gemini-helium / gemini-4-hydrogen / gemini-3.5-flash-lite / gemini-4-neon). "
        "Create a key at https://aistudio.google.com/app/api-keys."
    )

    def __init__(self, config: ProviderConfig, secrets: SecretStore) -> None:
        self.config = config
        self.secrets = secrets
        self._client: Any | None = None
        self._client_key: tuple[str, str, str] = ("", "", "")
        self._priority_supported: bool = True

    def _resolve_auth(self) -> tuple[str, str, str]:
        api_key = self.secrets.get("GEMINI_API_KEY")
        base_url = (self.config.base_url or "").strip().rstrip("/")
        passcode = self.secrets.get("GEMINI_RELAY_PASSCODE")
        return (api_key, base_url, passcode)

    def _get_client(self, api_key: str, base_url: str = "", passcode: str = "") -> Any:
        """Reuse a persistent google-genai Client so HTTP/2 + TLS connections stay warm across turns."""
        cache_key = (api_key, base_url, passcode)
        if self._client is not None and self._client_key == cache_key:
            return self._client
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
        from google import genai

        if base_url:
            headers = (
                {
                    "X-DraftSage-Passcode": passcode,
                    "Authorization": f"Bearer {passcode}",
                }
                if passcode
                else {}
            )
            self._client = genai.Client(
                api_key=api_key or "relay-proxy",
                http_options={"base_url": base_url, "headers": headers},
            )
        else:
            self._client = genai.Client(api_key=api_key)
        self._client_key = cache_key
        return self._client

    async def prewarm(self) -> None:
        api_key, base_url, passcode = self._resolve_auth()
        if not api_key and not base_url:
            return
        try:
            if base_url or passcode:
                await asyncio.to_thread(self._get_client, api_key, base_url, passcode)
            else:
                await asyncio.to_thread(self._get_client, api_key)
        except Exception:
            pass

    async def aclose(self) -> None:
        client = self._client
        self._client = None
        self._client_key = ("", "", "")
        if client is not None:
            try:
                aio = getattr(client, "aio", None)
                if aio is not None and hasattr(aio, "aclose"):
                    await aio.aclose()
            except Exception:
                pass
            try:
                if hasattr(client, "close"):
                    client.close()
            except Exception:
                pass

    async def check_availability(self) -> tuple[bool, str]:
        api_key, base_url, _ = self._resolve_auth()
        if not api_key and not base_url:
            return (
                False,
                "Missing GEMINI_API_KEY. Set it in Settings or .env (https://aistudio.google.com/app/api-keys).",
            )
        model = normalize_gemini_model(self.config.model)
        if base_url:
            return (True, f"Ready (Relay · {model}).")
        return (True, f"Ready (Interactions API · {model}).")

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        api_key, base_url, passcode = self._resolve_auth()
        if not api_key and not base_url:
            raise ProviderUnavailableError(
                "GEMINI_API_KEY is not configured. Get an API key at https://aistudio.google.com/app/api-keys."
            )

        effective_timeout = float(self.config.timeout_seconds)
        ctx_timeout = context.get("effective_timeout_seconds") if isinstance(context, dict) else None
        if (
            isinstance(ctx_timeout, (int, float))
            and not isinstance(ctx_timeout, bool)
            and 0 < float(ctx_timeout) < effective_timeout
        ):
            effective_timeout = float(ctx_timeout)

        model = normalize_gemini_model(self.config.model)
        schema = compact_llm_json_schema()
        client = (
            self._get_client(api_key, base_url, passcode)
            if (base_url or passcode)
            else self._get_client(api_key)
        )

        thinking_level = resolve_gemini_thinking_level(model, self.config.thinking_level)
        gen_cfg: dict[str, Any] = {
            "thinking_level": thinking_level,
            "thinking_summaries": "none",
            "max_output_tokens": 1200 if thinking_level == "minimal" else 2048,
        }
        resp_fmt: dict[str, Any] = {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema,
        }

        async def _invoke(use_priority: bool, timeout_val: float) -> Any:
            extra_kwargs: dict[str, Any] = {"service_tier": "priority"} if use_priority else {}
            aio = getattr(client, "aio", None)
            aio_interactions = getattr(aio, "interactions", None) if aio is not None else None
            if aio_interactions is not None and hasattr(aio_interactions, "create"):
                return await aio_interactions.create(
                    model=model,
                    system_instruction=system_instruction,
                    input=user_prompt,
                    generation_config=gen_cfg,
                    response_format=resp_fmt,
                    store=False,
                    timeout=timeout_val,
                    **extra_kwargs,
                )
            return await asyncio.to_thread(
                client.interactions.create,
                model=model,
                system_instruction=system_instruction,
                input=user_prompt,
                generation_config=gen_cfg,
                response_format=resp_fmt,
                store=False,
                **extra_kwargs,
            )

        started = time.monotonic()
        use_priority = self.config.service_tier == "priority" and self._priority_supported
        interaction: Any = None
        for attempt in range(2):
            wait_timeout = (
                effective_timeout
                if attempt == 0
                else max(0.2, effective_timeout - (time.monotonic() - started))
            )
            try:
                interaction = await asyncio.wait_for(
                    _invoke(use_priority, wait_timeout),
                    timeout=wait_timeout,
                )
                break
            except asyncio.TimeoutError as exc:
                raise ProviderUnavailableError(
                    f"Gemini API timed out after {int(effective_timeout)}s."
                ) from exc
            except Exception as exc:
                msg = str(exc)
                low_msg = msg.lower()
                if (
                    use_priority
                    and not looks_like_quota_error(msg)
                    and (
                        isinstance(exc, TypeError)
                        or any(tok in low_msg for tok in _PRIORITY_ERROR_TOKENS)
                    )
                ):
                    self._priority_supported = False
                    use_priority = False
                    if attempt == 0 and (effective_timeout - (time.monotonic() - started)) > 0.2:
                        continue
                if looks_like_quota_error(msg):
                    raise QuotaExhaustedError(_format_quota_error(msg)) from exc
                raise ProviderUnavailableError(f"Gemini API request failed: {msg}") from exc

        output_text = getattr(interaction, "output_text", None)
        if not output_text or not str(output_text).strip():
            raise ProviderUnavailableError("Gemini API returned empty output_text.")

        cleaned = str(output_text).strip()
        if cleaned.startswith("```"):
            import re

            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned).strip()

        turn_type = "ban" if isinstance(context, dict) and context.get("turn_type") == "ban" else "pick"
        try:
            payload = parse_llm_recommendation_payload(cleaned, turn_type=turn_type)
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

    async def generate_structured_json(
        self,
        system_instruction: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> tuple[dict[str, Any], str, str, TokenUsage]:
        import json as _json
        import re as _re

        api_key, base_url, passcode = self._resolve_auth()
        if not api_key and not base_url:
            raise ProviderUnavailableError("GEMINI_API_KEY is not configured.")

        effective_timeout = max(5.0, float(self.config.timeout_seconds))
        model = normalize_gemini_model(self.config.model)
        client = (
            self._get_client(api_key, base_url, passcode)
            if (base_url or passcode)
            else self._get_client(api_key)
        )
        gen_cfg: dict[str, Any] = {
            "thinking_level": resolve_gemini_thinking_level(model, self.config.thinking_level),
            "thinking_summaries": "none",
            "max_output_tokens": 800,
        }
        resp_fmt: dict[str, Any] = {
            "type": "text",
            "mime_type": "application/json",
            "schema": json_schema,
        }

        async def _invoke(use_priority: bool, timeout_val: float) -> Any:
            extra_kwargs: dict[str, Any] = {"service_tier": "priority"} if use_priority else {}
            aio = getattr(client, "aio", None)
            aio_interactions = getattr(aio, "interactions", None) if aio is not None else None
            if aio_interactions is not None and hasattr(aio_interactions, "create"):
                return await aio_interactions.create(
                    model=model,
                    system_instruction=system_instruction,
                    input=user_prompt,
                    generation_config=gen_cfg,
                    response_format=resp_fmt,
                    store=False,
                    timeout=timeout_val,
                    **extra_kwargs,
                )
            return await asyncio.to_thread(
                client.interactions.create,
                model=model,
                system_instruction=system_instruction,
                input=user_prompt,
                generation_config=gen_cfg,
                response_format=resp_fmt,
                store=False,
                **extra_kwargs,
            )

        started = time.monotonic()
        use_priority = self.config.service_tier == "priority" and self._priority_supported
        interaction: Any = None
        for attempt in range(2):
            wait_timeout = (
                effective_timeout
                if attempt == 0
                else max(0.2, effective_timeout - (time.monotonic() - started))
            )
            try:
                interaction = await asyncio.wait_for(
                    _invoke(use_priority, wait_timeout),
                    timeout=wait_timeout,
                )
                break
            except asyncio.TimeoutError as exc:
                raise ProviderUnavailableError(
                    f"Gemini API timed out after {int(effective_timeout)}s."
                ) from exc
            except Exception as exc:
                msg = str(exc)
                low_msg = msg.lower()
                if (
                    use_priority
                    and not looks_like_quota_error(msg)
                    and (
                        isinstance(exc, TypeError)
                        or any(tok in low_msg for tok in _PRIORITY_ERROR_TOKENS)
                    )
                ):
                    self._priority_supported = False
                    use_priority = False
                    if attempt == 0 and (effective_timeout - (time.monotonic() - started)) > 0.2:
                        continue
                if looks_like_quota_error(msg):
                    raise QuotaExhaustedError(_format_quota_error(msg)) from exc
                raise ProviderUnavailableError(f"Gemini API request failed: {msg}") from exc

        output_text = getattr(interaction, "output_text", None)
        if not output_text or not str(output_text).strip():
            raise ProviderUnavailableError("Gemini API returned empty output_text.")
        cleaned = str(output_text).strip()
        if cleaned.startswith("```"):
            cleaned = _re.sub(r"^```(?:json)?\s*", "", cleaned, flags=_re.IGNORECASE)
            cleaned = _re.sub(r"\s*```$", "", cleaned).strip()
        try:
            parsed = _json.loads(cleaned)
        except Exception as exc:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if 0 <= start < end:
                parsed = _json.loads(cleaned[start : end + 1])
            else:
                raise ProviderUnavailableError(f"Gemini API returned invalid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ProviderUnavailableError("Gemini API structured JSON output must be an object.")

        raw_usage = getattr(interaction, "usage", None)
        usage = TokenUsage(
            input_tokens=int(getattr(raw_usage, "total_input_tokens", 0) or getattr(raw_usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(raw_usage, "total_output_tokens", 0) or getattr(raw_usage, "output_tokens", 0) or 0),
            thinking_tokens=int(getattr(raw_usage, "total_thought_tokens", 0) or getattr(raw_usage, "thinking_tokens", 0) or 0),
            total_tokens=int(getattr(raw_usage, "total_tokens", 0) or 0),
        )
        if usage.total_tokens == 0:
            usage.total_tokens = usage.input_tokens + usage.output_tokens + usage.thinking_tokens
        return (parsed, self.provider_id, model, usage)

