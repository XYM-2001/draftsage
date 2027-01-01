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

import asyncio
import hashlib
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
from draftsage.llm.schemas import FailoverEvent, ProviderHealth, TokenUsage

logger = logging.getLogger(__name__)

FailoverCallback = Callable[[FailoverEvent], Awaitable[None]]


class LLMRouter:
    """Routes draft recommendation requests through an ordered failover chain with semantic caching."""

    def __init__(
        self,
        config: AppConfig,
        secrets: SecretStore,
        on_failover: FailoverCallback | None = None,
        cache_ttl_seconds: float = 600.0,
        cache_max_entries: int = 64,
        enable_response_cache: bool = False,
    ) -> None:
        self.config = config
        self.secrets = secrets
        self.on_failover = on_failover
        self._cache_ttl_seconds = cache_ttl_seconds
        self._cache_max_entries = cache_max_entries
        self.enable_response_cache = enable_response_cache

        self._session_tokens: dict[str, int] = {}
        self._session_tokens_saved: dict[str, int] = {}
        self._cache_hits: dict[str, int] = {}
        self._requests_served: dict[str, int] = {}
        self._exhausted_until: dict[str, float] = {}
        self._exhausted_reason: dict[str, str] = {}
        self._unavailable_until: dict[str, float] = {}
        self._unavailable_reason: dict[str, str] = {}
        self._active_provider_id: str = ""
        self._recent_failovers: list[FailoverEvent] = []
        # Semantic LRU TTL cache: key -> (expires_at, LLMCallResult, original_tokens)
        self._response_cache: dict[str, tuple[float, LLMCallResult, int]] = {}
        # In-flight coalescing so duplicate concurrent calls share 1 paid LLM request
        self._inflight: dict[str, asyncio.Task[tuple[LLMCallResult, list[FailoverEvent]]]] = {}
        self._inflight_waiters: dict[str, int] = {}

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
        self._unavailable_until.clear()
        self._unavailable_reason.clear()
        self._response_cache.clear()

    async def arebuild_providers(self) -> None:
        """Rebuild providers and cleanly close replaced HTTP clients & temp directories."""
        old_providers = list(self._providers.values())
        self.rebuild_providers()
        for provider in old_providers:
            try:
                await provider.aclose()
            except Exception:
                pass

    async def aclose(self) -> None:
        for provider in self._providers.values():
            try:
                await provider.aclose()
            except Exception:
                pass
        self._response_cache.clear()

    def register_provider(self, provider: LLMProvider) -> None:
        """Allow registering custom or mock providers (useful for plugins & unit tests)."""
        self._providers[provider.provider_id] = provider
        self._unavailable_until.pop(provider.provider_id, None)
        self._unavailable_reason.pop(provider.provider_id, None)
        self._response_cache.clear()

    def clear_response_cache(self) -> None:
        self._response_cache.clear()

    def trim_expired_cache(self) -> int:
        """Remove expired semantic response cache entries without clearing fresh hits."""
        now = time.monotonic()
        expired = [k for k, entry in self._response_cache.items() if now >= entry[0]]
        for k in expired:
            self._response_cache.pop(k, None)
        return len(expired)

    def reset_exhaustion(self, provider_id: str | None = None) -> None:
        if provider_id:
            self._exhausted_until.pop(provider_id, None)
            self._exhausted_reason.pop(provider_id, None)
            self._unavailable_until.pop(provider_id, None)
            self._unavailable_reason.pop(provider_id, None)
            self._session_tokens[provider_id] = 0
        else:
            self._exhausted_until.clear()
            self._exhausted_reason.clear()
            self._unavailable_until.clear()
            self._unavailable_reason.clear()
            self._session_tokens.clear()
            self.config.llm.simulate_antigravity_exhausted = False
        self._response_cache.clear()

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

    def _is_temporarily_unavailable(self, provider_id: str) -> bool:
        until = self._unavailable_until.get(provider_id, 0.0)
        if until <= time.time():
            self._unavailable_until.pop(provider_id, None)
            self._unavailable_reason.pop(provider_id, None)
            return False
        return True

    def _mark_unavailable(self, provider_id: str, reason: str) -> None:
        if provider_id == "statistical_fallback":
            return
        low = reason.lower()
        if any(tok in low for tok in ("not found", "not configured", "missing", "not installed", "not signed in", "invalid api key")):
            cooldown = 60
        elif any(tok in low for tok in ("timed out", "timeout", "unreachable", "connection")):
            cooldown = 12
        else:
            cooldown = 20
        self._unavailable_until[provider_id] = time.time() + cooldown
        self._unavailable_reason[provider_id] = reason

    def _make_cache_key(
        self,
        provider_id: str,
        model: str,
        system_instruction: str,
        user_prompt: str,
    ) -> str:
        raw = f"{provider_id}\0{model}\0{system_instruction}\0{user_prompt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def _cache_get(self, key: str) -> tuple[LLMCallResult, int] | None:
        entry = self._response_cache.get(key)
        if entry is None:
            return None
        expires_at, result, orig_tokens = entry
        if time.monotonic() >= expires_at:
            self._response_cache.pop(key, None)
            return None
        # Refresh LRU position
        self._response_cache.pop(key, None)
        self._response_cache[key] = entry
        return result, orig_tokens

    def _cache_put(self, key: str, result: LLMCallResult, orig_tokens: int) -> None:
        if key in self._response_cache:
            del self._response_cache[key]
        elif len(self._response_cache) >= self._cache_max_entries:
            oldest = next(iter(self._response_cache))
            del self._response_cache[oldest]
        self._response_cache[key] = (
            time.monotonic() + self._cache_ttl_seconds,
            result,
            orig_tokens,
        )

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
            tokens_saved = self._session_tokens_saved.get(pid, 0)
            cache_hits = self._cache_hits.get(pid, 0)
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
            elif self._is_temporarily_unavailable(pid):
                status = "unavailable"
                reason = self._unavailable_reason.get(pid, "Provider temporarily unavailable.")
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
                    session_tokens_saved=tokens_saved,
                    cache_hits=cache_hits,
                    soft_token_budget=pcfg.soft_token_budget,
                    requests_served=served,
                    cooldown_remaining_seconds=cooldown,
                    quota_note=provider.quota_note,
                )
            )
        return statuses

    def _ordered_enabled_providers(self) -> list[str]:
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
        return ordered

    def _first_eligible_remote_provider(self, ordered: list[str]) -> tuple[str, str] | None:
        for pid in ordered:
            if pid == "statistical_fallback":
                return None
            if pid in {"antigravity_cli", "antigravity_sdk"} and self.config.llm.simulate_antigravity_exhausted:
                continue
            if (
                self._is_soft_budget_exceeded(pid)
                or self._is_in_cooldown(pid)
                or self._is_temporarily_unavailable(pid)
            ):
                continue
            pcfg = self.config.llm.providers.get(pid)
            return pid, (pcfg.model if pcfg else "")
        return None

    def _has_backup_remote_provider(self, ordered: list[str], after_idx: int) -> bool:
        """Return True if a later remote provider is eligible and has required credentials/binary."""
        for pid in ordered[after_idx + 1 :]:
            if pid == "statistical_fallback":
                continue
            if pid in {"antigravity_cli", "antigravity_sdk"} and self.config.llm.simulate_antigravity_exhausted:
                continue
            if (
                self._is_soft_budget_exceeded(pid)
                or self._is_in_cooldown(pid)
                or self._is_temporarily_unavailable(pid)
            ):
                continue
            provider = self._providers.get(pid)
            if provider is None:
                continue
            if pid in {"gemini_api", "antigravity_sdk"}:
                if not self.secrets.has_key("GEMINI_API_KEY"):
                    continue
                return True
            if pid == "openai_compatible":
                pcfg = self.config.llm.providers.get(pid)
                base_url = (pcfg.base_url if pcfg else "").strip()
                if not base_url:
                    continue
                low_url = base_url.lower()
                is_local = "localhost" in low_url or "127.0.0.1" in low_url
                if not is_local:
                    is_local_fn = getattr(provider, "_is_local_endpoint", None)
                    if callable(is_local_fn):
                        is_local = bool(is_local_fn())
                if is_local or self.secrets.has_key("OPENAI_API_KEY"):
                    return True
                continue
            if pid == "antigravity_cli":
                bin_fn = getattr(provider, "_binary_path", None)
                if callable(bin_fn) and not bin_fn():
                    continue
                return True
            return True
        return False

    async def route_recommendation(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
        use_cache: bool | None = None,
    ) -> tuple[LLMCallResult, list[FailoverEvent]]:
        """Execute the configured provider chain with automatic quota failover and optional semantic cache."""
        ordered = self._ordered_enabled_providers()
        effective_cache = self.enable_response_cache if use_cache is None else use_cache

        async def _await_coalesced(
            key: str,
            shared_task: asyncio.Task[tuple[LLMCallResult, list[FailoverEvent]]],
        ) -> tuple[LLMCallResult, list[FailoverEvent]] | None:
            self._inflight_waiters[key] = self._inflight_waiters.get(key, 0) + 1
            caller_cancelled = False
            try:
                return await asyncio.shield(shared_task)
            except asyncio.CancelledError:
                if shared_task.cancelled():
                    return None
                caller_cancelled = True
                raise
            finally:
                remaining = self._inflight_waiters.get(key, 1) - 1
                if remaining <= 0:
                    self._inflight_waiters.pop(key, None)
                    if self._inflight.get(key) is shared_task:
                        self._inflight.pop(key, None)
                    if caller_cancelled and not shared_task.done():
                        shared_task.cancel()
                else:
                    self._inflight_waiters[key] = remaining

        # Check semantic cache & in-flight coalescing before spending tokens on identical board states
        cache_key: str | None = None
        coalesced_retry = False
        if effective_cache and user_prompt:
            eligible = self._first_eligible_remote_provider(ordered)
            if eligible is not None:
                c_pid, c_model = eligible
                cache_key = self._make_cache_key(c_pid, c_model, system_instruction, user_prompt)
                cached_hit = self._cache_get(cache_key)
                if cached_hit is not None:
                    cached_res, orig_tokens = cached_hit
                    hit_pid = cached_res.provider_id
                    self._active_provider_id = hit_pid
                    self._requests_served[hit_pid] = self._requests_served.get(hit_pid, 0) + 1
                    self._cache_hits[hit_pid] = self._cache_hits.get(hit_pid, 0) + 1
                    self._session_tokens_saved[hit_pid] = (
                        self._session_tokens_saved.get(hit_pid, 0) + max(0, orig_tokens)
                    )
                    return (
                        LLMCallResult(
                            payload=cached_res.payload.model_copy(deep=True),
                            provider_id=cached_res.provider_id,
                            model_used=cached_res.model_used,
                            usage=TokenUsage(cached=True),
                        ),
                        [],
                    )
                existing_task = self._inflight.get(cache_key)
                if existing_task is not None and not existing_task.done():
                    shared_res = await _await_coalesced(cache_key, existing_task)
                    if shared_res is None:
                        coalesced_retry = True
                    else:
                        res, evts = shared_res
                        hit_pid = res.provider_id
                        if hit_pid != "statistical_fallback":
                            self._cache_hits[hit_pid] = self._cache_hits.get(hit_pid, 0) + 1
                            self._session_tokens_saved[hit_pid] = (
                                self._session_tokens_saved.get(hit_pid, 0) + max(0, res.usage.total_tokens)
                            )
                        return (
                            LLMCallResult(
                                payload=res.payload.model_copy(deep=True),
                                provider_id=res.provider_id,
                                model_used=res.model_used,
                                usage=TokenUsage(cached=True),
                            ),
                            list(evts),
                        )

        async def _execute() -> tuple[LLMCallResult, list[FailoverEvent]]:
            failover_events: list[FailoverEvent] = []
            skipped_reasons: list[tuple[str, str, str]] = []
            route_start = time.monotonic()
            turn_budget = context.get("turn_time_budget_s")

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

                # Fast 0ms skip for providers that recently failed availability/timeout checks
                if self._is_temporarily_unavailable(pid):
                    detail = self._unavailable_reason.get(pid, "Provider temporarily unavailable.")
                    skipped_reasons.append((pid, "provider_unavailable", detail))
                    evt = FailoverEvent(
                        from_provider=pid,
                        to_provider=next_pid,
                        reason="provider_unavailable",
                        detail=f"{detail} Routing directly to {next_pid}.",
                    )
                    failover_events.append(evt)
                    continue

                call_context = context
                if (
                    pid != "statistical_fallback"
                    and isinstance(turn_budget, (int, float))
                    and not isinstance(turn_budget, bool)
                    and turn_budget > 0
                ):
                    remaining_budget = max(4.0, float(turn_budget) - (time.monotonic() - route_start))
                    pcfg = self.config.llm.providers.get(pid)
                    base_to = float(pcfg.timeout_seconds) if pcfg else 12.0
                    if self._has_backup_remote_provider(ordered, idx):
                        eff_timeout = min(base_to, max(6.0, min(10.0, remaining_budget * 0.65)))
                    else:
                        eff_timeout = min(base_to, max(6.0, remaining_budget))
                    call_context = {**context, "effective_timeout_seconds": eff_timeout}

                try:
                    result = await provider.generate_recommendations(
                        system_instruction=system_instruction,
                        user_prompt=user_prompt,
                        context=call_context,
                    )
                    self._active_provider_id = pid
                    self._requests_served[pid] = self._requests_served.get(pid, 0) + 1
                    self._session_tokens[pid] = (
                        self._session_tokens.get(pid, 0) + result.usage.total_tokens
                    )
                    if effective_cache and pid != "statistical_fallback" and user_prompt:
                        pcfg = self.config.llm.providers.get(pid)
                        actual_key = self._make_cache_key(
                            pid,
                            pcfg.model if pcfg else result.model_used,
                            system_instruction,
                            user_prompt,
                        )
                        self._cache_put(actual_key, result, result.usage.total_tokens)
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
                    self._mark_unavailable(pid, str(exc))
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

        if cache_key is None or coalesced_retry:
            return await _execute()

        task = asyncio.create_task(_execute())

        def _swallow_exc(t: asyncio.Task[Any]) -> None:
            if not t.cancelled():
                try:
                    t.exception()
                except BaseException:
                    pass

        task.add_done_callback(_swallow_exc)
        self._inflight[cache_key] = task
        shared_res = await _await_coalesced(cache_key, task)
        if shared_res is None:
            return await _execute()
        return shared_res

    async def route_structured_json(
        self,
        system_instruction: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> tuple[dict[str, Any], str, str, TokenUsage]:
        """Try enabled non-fallback providers in priority order for structured JSON synthesis."""
        ordered = [pid for pid in self._ordered_enabled_providers() if pid != "statistical_fallback"]
        last_err: str = "No enabled remote LLM providers configured."

        for pid in ordered:
            provider = self._providers[pid]
            if pid in {"antigravity_cli", "antigravity_sdk"} and self.config.llm.simulate_antigravity_exhausted:
                last_err = f"{pid}: simulated quota exhaustion."
                continue
            if self._is_soft_budget_exceeded(pid):
                last_err = f"{pid}: soft token budget exceeded."
                continue
            if self._is_in_cooldown(pid):
                last_err = self._exhausted_reason.get(pid, f"{pid}: quota cooldown.")
                continue
            if self._is_temporarily_unavailable(pid):
                last_err = self._unavailable_reason.get(pid, f"{pid}: temporarily unavailable.")
                continue

            try:
                ok, msg = await provider.check_availability()
                if not ok:
                    last_err = msg
                    continue
                data, used_pid, model_used, usage = await provider.generate_structured_json(
                    system_instruction=system_instruction,
                    user_prompt=user_prompt,
                    json_schema=json_schema,
                )
                self._requests_served[used_pid] = self._requests_served.get(used_pid, 0) + 1
                self._session_tokens[used_pid] = (
                    self._session_tokens.get(used_pid, 0) + usage.total_tokens
                )
                return (data, used_pid, model_used, usage)
            except QuotaExhaustedError as exc:
                logger.warning("Structured JSON provider %s quota exhausted: %s", pid, exc)
                self._mark_exhausted(pid, str(exc), cooldown_seconds=900)
                last_err = str(exc)
            except ProviderUnavailableError as exc:
                msg = str(exc)
                if "does not support" not in msg.lower():
                    self._mark_unavailable(pid, msg)
                last_err = msg
            except Exception as exc:
                logger.debug("Structured JSON provider %s error: %s", pid, exc)
                last_err = str(exc)

        raise ProviderUnavailableError(
            f"All non-fallback LLM providers unavailable for structured JSON: {last_err}"
        )

    def _record_failover(self, event: FailoverEvent) -> None:
        self._recent_failovers.append(event)
        self._recent_failovers = self._recent_failovers[-20:]

    async def prewarm_primary_provider(self) -> None:
        eligible = self._first_eligible_remote_provider(self._ordered_enabled_providers())
        if not eligible:
            return
        pid, _ = eligible
        provider = self._providers.get(pid)
        prewarm = getattr(provider, "prewarm", None)
        if callable(prewarm):
            try:
                await prewarm()
            except Exception:
                return

    async def stop_warm_workers(self) -> None:
        for provider in self._providers.values():
            stop_worker = getattr(provider, "stop_warm_worker", None)
            if callable(stop_worker):
                try:
                    await stop_worker()
                except Exception:
                    continue

    @property
    def active_provider_id(self) -> str:
        return self._active_provider_id

    @property
    def recent_failovers(self) -> list[FailoverEvent]:
        return list(self._recent_failovers)
