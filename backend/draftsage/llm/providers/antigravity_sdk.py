"""Google Antigravity Python SDK (`google-antigravity`) provider.

Uses `Agent`, `LocalAgentConfig`, `BudgetConfig`, structured `response_schema`,
and optional native `McpStreamableHttpServer` connection to OP.GG's official MCP
server (`https://mcp-api.op.gg/mcp`). Detects `StopReason.RESOURCE_EXHAUSTED` and
token budget halts so `LLMRouter` can fail over automatically.
"""

from __future__ import annotations

import asyncio
import importlib.util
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
    FastLLMRecommendationPayload,
    TokenUsage,
    parse_llm_recommendation_payload,
)


class AntigravitySdkProvider(LLMProvider):
    provider_id = "antigravity_sdk"
    display_name = "Antigravity Python SDK"
    quota_note = (
        "Uses `google-antigravity` SDK with BudgetConfig & optional direct OP.GG MCP tool access. "
        "Requires `pip install google-antigravity` and `GEMINI_API_KEY` or Vertex ADC."
    )

    def __init__(
        self,
        config: ProviderConfig,
        secrets: SecretStore,
        opgg_mcp_url: str = "https://mcp-api.op.gg/mcp",
    ) -> None:
        self.config = config
        self.secrets = secrets
        self.opgg_mcp_url = opgg_mcp_url

    @staticmethod
    def _sdk_installed() -> bool:
        return importlib.util.find_spec("google.antigravity") is not None

    async def check_availability(self) -> tuple[bool, str]:
        if not self._sdk_installed():
            return (
                False,
                "`google-antigravity` package not installed (`pip install google-antigravity`).",
            )
        if not self.secrets.has_key("GEMINI_API_KEY"):
            return (
                False,
                "Missing GEMINI_API_KEY (get one at https://aistudio.google.com/app/api-keys).",
            )
        return (True, f"Ready (model: {self.config.model or 'gemini-helium'}).")

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        if not self._sdk_installed():
            raise ProviderUnavailableError("`google-antigravity` Python package is not installed.")
        api_key = self.secrets.get("GEMINI_API_KEY")
        if not api_key:
            raise ProviderUnavailableError(
                "GEMINI_API_KEY is required for Antigravity SDK hosted models."
            )

        effective_timeout = float(self.config.timeout_seconds)
        ctx_timeout = context.get("effective_timeout_seconds") if isinstance(context, dict) else None
        if (
            isinstance(ctx_timeout, (int, float))
            and not isinstance(ctx_timeout, bool)
            and 0 < float(ctx_timeout) < effective_timeout
        ):
            effective_timeout = float(ctx_timeout)

        from google.antigravity import Agent, LocalAgentConfig, types  # type: ignore[import-not-found]

        mcp_servers = []
        if self.config.use_opgg_mcp_directly and self.opgg_mcp_url:
            mcp_servers.append(
                types.McpStreamableHttpServer(name="opgg", url=self.opgg_mcp_url)
            )

        budget = types.BudgetConfig(
            max_model_calls=2 if mcp_servers else 1,
            max_tool_calls=2 if mcp_servers else 0,
            max_total_tokens=self.config.soft_token_budget if self.config.soft_token_budget > 0 else 12000,
        )

        model_name = self.config.model or "gemini-helium"
        cfg_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "system_instructions": system_instruction,
            "response_schema": FastLLMRecommendationPayload,
            "mcp_servers": mcp_servers,
            "budget_config": budget,
            "model": model_name,
        }

        agent_config = LocalAgentConfig(**cfg_kwargs)
        turn_type = "ban" if isinstance(context, dict) and context.get("turn_type") == "ban" else "pick"

        async def _run_agent() -> LLMCallResult:
            async with Agent(config=agent_config) as agent:
                response = await agent.chat(user_prompt)
                structured = await response.structured_output()

                stop_reason = getattr(response, "stop_reason", None)
                stop_name = str(stop_reason).upper() if stop_reason is not None else ""
                if any(
                    flag in stop_name
                    for flag in ("RESOURCE_EXHAUSTED", "MAX_TOTAL_TOKENS", "MAX_OUTPUT_TOKENS")
                ):
                    raise QuotaExhaustedError(
                        f"Antigravity SDK hit quota/budget limit ({stop_name})."
                    )

                if not structured:
                    raise ProviderUnavailableError(
                        "Antigravity SDK did not return structured JSON output."
                    )

                payload = parse_llm_recommendation_payload(structured, turn_type=turn_type)
                raw_usage = getattr(agent.conversation, "total_usage", None)
                usage = TokenUsage(
                    input_tokens=int(getattr(raw_usage, "prompt_token_count", 0) or 0),
                    output_tokens=int(getattr(raw_usage, "candidates_token_count", 0) or 0),
                    thinking_tokens=int(getattr(raw_usage, "thoughts_token_count", 0) or 0),
                    total_tokens=int(getattr(raw_usage, "total_token_count", 0) or 0),
                )
                return LLMCallResult(
                    payload=payload,
                    provider_id=self.provider_id,
                    model_used=model_name,
                    usage=usage,
                )

        try:
            return await asyncio.wait_for(_run_agent(), timeout=effective_timeout)
        except asyncio.TimeoutError as exc:
            raise ProviderUnavailableError(
                f"Antigravity SDK timed out after {int(effective_timeout)}s."
            ) from exc
        except QuotaExhaustedError:
            raise
        except Exception as exc:
            if looks_like_quota_error(str(exc)):
                raise QuotaExhaustedError(f"Antigravity SDK quota exhausted: {exc}") from exc
            raise ProviderUnavailableError(f"Antigravity SDK error: {exc}") from exc
