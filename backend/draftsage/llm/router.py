"""Configurable LLM Provider Router with automatic Antigravity -> Gemini API failover.

Features:
- User-configurable provider priority order (`provider_order`).
- Per-provider soft token budget caps (`soft_token_budget`) so DraftSage can
  proactively switch from Antigravity to Gemini API before hitting hard account blocks.
- Reactive failover on `QuotaExhaustedError` (429 / RESOURCE_EXHAUSTED / CLI quota 0%)
  and `ProviderUnavailableError` with timed cooldowns and live WebSocket notifications.
- Built-in `simulate_antigravity_exhausted` switch so users can verify failover UX live.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Awaitable, Callable

from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.antigravity_cli import AntigravityCliProvider
from draftsage.llm.providers.antigravity_sdk import AntigravitySdkProvider
from draftsage.llm.providers.base import (
    LLMCallResult,
    LLMProvider,
    ProviderUnavailableError,
    QuotaExhaustedError,
)
from draftsage.llm.providers.gemini_api import GeminiApiProvider
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.providers.openai_compat import OpenAICompatibleProvider
from draftsage.llm.schemas import FailoverEvent, ProviderHealth

logger = logging.getLogger(__name__)

FailoverCallback = Callable[[FailoverEvent], Awaitable[None]]


class LLMRouter:
    """Routes draft recommendation requests through an ordered failover chain."""

    def __init__(
        self,
        config: AppConfig,
        secrets: SecretStore,
        on_failover: FailoverCallback | None = None,
    ) -> None:
        self.config = config
        self.secrets = secrets
        self.on_failover = on_failover

        self._session_tokens: dict[str, int] = {}
        self._requests_served: dict[str, int] = {}
        self._exhausted_until: dict[str, float] = {}
        self._exhausted_reason: dict[str, str] = {}
        self._active_provider_id: str = ""
        self._recent_failovers: list[FailoverEvent] = []

        self._providers: dict[str, LLMProvider] = {}
        self.rebuild_providers()

    def rebuild_providers(self) -> None:
        p = self.config.llm.providers
        self._providers = {
            "antigravity_cli": AntigravityCliProvider(p["antigravity_cli"]),
            "antigravity_sdk": AntigravitySdkProvider(
                p["antigravity_sdk"],
                self.secrets,
                opgg_mcp_url=self.config.opgg.mcp_url,
            ),
            "gemini_api": GeminiApiProvider(p["gemini_api"], self.secrets),
            "openai_compatible": OpenAICompatibleProvider(p["openai_compatible"], self.secrets),
            "statistical_fallback": StatisticalFallbackProvider(),
        }

    def register_provider(self, provider: LLMProvider) -> None:
        """Allow registering custom or mock providers (useful for plugins & unit tests)."""
        self._providers[provider.provider_id] = provider

    def reset_exhaustion(self, provider_id: str | None = None) -> None:
        if provider_id:
            self._exhausted_until.pop(provider_id, None)
            self._exhausted_reason.pop(provider_id, None)
            self._session_tokens[provider_id] = 0
        else:
            self._exhausted_until.clear()
            self._exhausted_reason.clear()
            self._session_tokens.clear()
            self.config.llm.simulate_antigravity_exhausted = False

    def _is_soft_budget_exceeded(self, provider_id: str) -> bool:
        pcfg = self.config.llm.providers.get(provider_id)
        if not pcfg or pcfg.soft_token_budget <= 0:
            return False
        return self._session_tokens.get(provider_id, 0) >= pcfg.soft_token_budget

    def _is_in_cooldown(self, provider_id: str) -> bool:
        until = self._exhausted_until.get(provider_id, 0.0)
        if until <= time.time():
            self._exhausted_until.pop(provider_id, None)
            self._exhausted_reason.pop(provider_id, None)
            return False
        return True

    def _mark_exhausted(self, provider_id: str, reason: str, cooldown_seconds: int = 900) -> None:
        self._exhausted_until[provider_id] = time.time() + cooldown_seconds
        self._exhausted_reason[provider_id] = reason

    async def get_provider_statuses(self) -> list[ProviderHealth]:
        statuses: list[ProviderHealth] = []
        now = time.time()
        ordered = list(self.config.llm.provider_order)
        for pid in self._providers:
            if pid not in ordered:
                ordered.append(pid)

        for pid in ordered:
            provider = self._providers.get(pid)
            pcfg = self.config.llm.providers.get(pid)
            if not provider or not pcfg:
                continue

            tokens_used = self._session_tokens.get(pid, 0)
            served = self._requests_served.get(pid, 0)
            cooldown = max(0, int(self._exhausted_until.get(pid, 0.0) - now))

            if not pcfg.enabled:
                status = "disabled"
                reason = "Disabled in configuration."
            elif pid in {"antigravity_cli", "antigravity_sdk"} and self.config.llm.simulate_antigravity_exhausted:
                status = "exhausted"
                reason = "Simulated Antigravity quota exhaustion (testing auto-failover to Gemini API)."
            elif self._is_soft_budget_exceeded(pid):
                status = "exhausted"
                reason = f"Soft token budget reached ({tokens_used:,}/{pcfg.soft_token_budget:,} tokens)."
            elif cooldown > 0:
                status = "exhausted"
                reason = self._exhausted_reason.get(pid, "Quota exhausted (cooldown active).")
            else:
                ok, msg = await provider.check_availability()
                if not ok:
                    status = "unavailable"
                    reason = msg
                elif pid == self._active_provider_id:
                    status = "active"
                    reason = msg
                else:
                    status = "ready"
                    reason = msg

            statuses.append(
                ProviderHealth(
                    provider_id=pid,
                    display_name=provider.display_name,
                    enabled=pcfg.enabled,
                    model=pcfg.model,
                    status=status,  # type: ignore[arg-type]
                    reason=reason,
                    session_tokens_used=tokens_used,
                    soft_token_budget=pcfg.soft_token_budget,
                    requests_served=served,
                    cooldown_remaining_seconds=cooldown,
                    quota_note=provider.quota_note,
                )
            )
        return statuses

    async def route_recommendation(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> tuple[LLMCallResult, list[FailoverEvent]]:
        """Execute the configured provider chain with automatic quota failover."""
        failover_events: list[FailoverEvent] = []
        skipped_reasons: list[tuple[str, str, str]] = []  # (pid, reason_code, detail)

        ordered = [
            pid
            for pid in self.config.llm.provider_order
            if pid in self._providers
            and self.config.llm.providers.get(pid)
            and self.config.llm.providers[pid].enabled
        ]
        # Always keep deterministic fallback as the final safety net
        if "statistical_fallback" not in ordered and "statistical_fallback" in self._providers:
            ordered.append("statistical_fallback")

        for idx, pid in enumerate(ordered):
            provider = self._providers[pid]
            next_pid = ordered[idx + 1] if idx + 1 < len(ordered) else "none"

            # Check simulated exhaustion toggle (lets users test Antigravity -> Gemini failover live)
            if pid in {"antigravity_cli", "antigravity_sdk"} and self.config.llm.simulate_antigravity_exhausted:
                evt = FailoverEvent(
                    from_provider=pid,
                    to_provider=next_pid,
                    reason="simulated_quota_exhausted",
                    detail="Simulated Antigravity quota exhaustion — automatically switching to next provider.",
                )
                failover_events.append(evt)
                self._record_failover(evt)
                if self.on_failover:
                    await self.on_failover(evt)
                continue

            # Proactive soft token budget check
            if self._is_soft_budget_exceeded(pid):
                pcfg = self.config.llm.providers[pid]
                detail = (
                    f"{provider.display_name} reached configured soft token budget "
                    f"({self._session_tokens.get(pid, 0):,}/{pcfg.soft_token_budget:,}). "
                    f"Auto-switching to {next_pid}."
                )
                evt = FailoverEvent(
                    from_provider=pid,
                    to_provider=next_pid,
                    reason="soft_budget_exceeded",
                    detail=detail,
                )
                failover_events.append(evt)
                self._record_failover(evt)
                if self.on_failover:
                    await self.on_failover(evt)
                continue

            # Cooldown check from earlier quota exhaustion
            if self._is_in_cooldown(pid):
                detail = self._exhausted_reason.get(pid, "Provider in quota cooldown.")
                evt = FailoverEvent(
                    from_provider=pid,
                    to_provider=next_pid,
                    reason="quota_cooldown",
                    detail=f"{detail} Routing directly to {next_pid}.",
                )
                failover_events.append(evt)
                continue

            try:
                result = await provider.generate_recommendations(
                    system_instruction=system_instruction,
                    user_prompt=user_prompt,
                    context=context,
                )
                self._active_provider_id = pid
                self._requests_served[pid] = self._requests_served.get(pid, 0) + 1
                self._session_tokens[pid] = (
                    self._session_tokens.get(pid, 0) + result.usage.total_tokens
                )
                return result, failover_events

            except QuotaExhaustedError as exc:
                logger.warning("Provider %s quota exhausted: %s. Failing over to %s.", pid, exc, next_pid)
                self._mark_exhausted(pid, str(exc), cooldown_seconds=900)
                evt = FailoverEvent(
                    from_provider=pid,
                    to_provider=next_pid,
                    reason="quota_exhausted",
                    detail=str(exc),
                )
                failover_events.append(evt)
                self._record_failover(evt)
                if self.on_failover:
                    await self.on_failover(evt)

            except ProviderUnavailableError as exc:
                logger.info("Provider %s unavailable (%s); trying %s.", pid, exc, next_pid)
                skipped_reasons.append((pid, "provider_unavailable", str(exc)))
                evt = FailoverEvent(
                    from_provider=pid,
                    to_provider=next_pid,
                    reason="provider_unavailable",
                    detail=str(exc),
                )
                failover_events.append(evt)
                self._record_failover(evt)
                if self.on_failover:
                    await self.on_failover(evt)

            except Exception as exc:
                logger.exception("Unexpected error from provider %s: %s", pid, exc)
                evt = FailoverEvent(
                    from_provider=pid,
                    to_provider=next_pid,
                    reason="provider_error",
                    detail=str(exc),
                )
                failover_events.append(evt)
                self._record_failover(evt)
                if self.on_failover:
                    await self.on_failover(evt)

        raise RuntimeError(
            f"All configured LLM providers failed: {skipped_reasons}"
        )

    def _record_failover(self, event: FailoverEvent) -> None:
        self._recent_failovers.append(event)
        self._recent_failovers = self._recent_failovers[-20:]

    @property
    def active_provider_id(self) -> str:
        return self._active_provider_id

    @property
    def recent_failovers(self) -> list[FailoverEvent]:
        return list(self._recent_failovers)
