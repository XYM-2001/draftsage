"""Tests for configurable LLM provider routing and Antigravity -> Gemini API failover."""

from __future__ import annotations

from typing import Any

import pytest

from draftsage.config import AppConfig, ProviderConfig, SecretStore
from draftsage.llm.providers.antigravity_cli import AntigravityCliProvider
from draftsage.llm.providers.base import (
    LLMCallResult,
    LLMProvider,
    QuotaExhaustedError,
)
from draftsage.llm.providers.gemini_api import (
    normalize_gemini_model,
    resolve_gemini_thinking_level,
)
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    ChampionRecommendation,
    DraftRecommendationPayload,
    TokenUsage,
)


def _sample_payload(prefix: str) -> DraftRecommendationPayload:
    return DraftRecommendationPayload(
        turn_type="pick",
        strategic_summary=f"{prefix} tactical summary.",
        team_comp_gap="Needs AP control and reliable engage.",
        recommendations=[
            ChampionRecommendation(
                rank=1,
                champion_name="Galio",
                tag="Hard Counter",
                confidence_score=91,
                meta_win_rate=52.6,
                matchup_delta=3.8,
                rationale="Shuts down Sylas skirmishes and enables Jarvan IV dive.",
            ),
            ChampionRecommendation(
                rank=2,
                champion_name="Orianna",
                tag="Team Synergy",
                confidence_score=88,
                meta_win_rate=51.8,
                matchup_delta=2.2,
                rationale="Ball delivery with Jarvan IV and Ornn wins teamfights.",
            ),
            ChampionRecommendation(
                rank=3,
                champion_name="Ahri",
                tag="Comfort + Meta",
                confidence_score=85,
                meta_win_rate=52.1,
                matchup_delta=2.3,
                rationale="High personal mastery and safe pick potential.",
            ),
        ],
    )


class FakeProvider(LLMProvider):
    def __init__(
        self,
        provider_id: str,
        display_name: str,
        *,
        fail_with_quota: bool = False,
        tokens_per_call: int = 1200,
    ) -> None:
        self.provider_id = provider_id
        self.display_name = display_name
        self.fail_with_quota = fail_with_quota
        self.tokens_per_call = tokens_per_call
        self.calls = 0

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "Mock ready")

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        self.calls += 1
        if self.fail_with_quota:
            raise QuotaExhaustedError(f"{self.provider_id} quota exhausted (RESOURCE_EXHAUSTED)")
        return LLMCallResult(
            payload=_sample_payload(self.provider_id),
            provider_id=self.provider_id,
            model_used=f"{self.provider_id}-model",
            usage=TokenUsage(
                input_tokens=self.tokens_per_call // 2,
                output_tokens=self.tokens_per_call // 2,
                total_tokens=self.tokens_per_call,
            ),
        )


@pytest.mark.asyncio
async def test_automatic_failover_from_antigravity_to_gemini_on_quota_exhausted():
    cfg = AppConfig()
    cfg.llm.provider_order = ["antigravity_cli", "gemini_api", "statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())

    agy_mock = FakeProvider("antigravity_cli", "Antigravity CLI", fail_with_quota=True)
    gemini_mock = FakeProvider("gemini_api", "Gemini API", fail_with_quota=False)
    router.register_provider(agy_mock)
    router.register_provider(gemini_mock)

    failover_notifications = []

    async def on_failover(evt):
        failover_notifications.append(evt)

    router.on_failover = on_failover

    result, events = await router.route_recommendation("sys", "user", {"turn_type": "pick"})

    assert result.provider_id == "gemini_api"
    assert agy_mock.calls == 1
    assert gemini_mock.calls == 1
    assert len(events) == 1
    assert events[0].from_provider == "antigravity_cli"
    assert events[0].to_provider == "gemini_api"
    assert events[0].reason == "quota_exhausted"
    assert len(failover_notifications) == 1

    # Second call should skip antigravity_cli immediately via cooldown and go straight to gemini_api
    result2, events2 = await router.route_recommendation("sys", "user", {"turn_type": "pick"})
    assert result2.provider_id == "gemini_api"
    assert agy_mock.calls == 1
    assert gemini_mock.calls == 2
    assert any(e.reason == "quota_cooldown" for e in events2)


@pytest.mark.asyncio
async def test_soft_token_budget_proactively_switches_to_gemini():
    cfg = AppConfig()
    cfg.llm.provider_order = ["antigravity_cli", "gemini_api", "statistical_fallback"]
    cfg.llm.providers["antigravity_cli"].soft_token_budget = 1000
    router = LLMRouter(cfg, SecretStore())

    agy_mock = FakeProvider("antigravity_cli", "Antigravity CLI", tokens_per_call=1200)
    gemini_mock = FakeProvider("gemini_api", "Gemini API", tokens_per_call=900)
    router.register_provider(agy_mock)
    router.register_provider(gemini_mock)

    # First call uses Antigravity and consumes 1,200 tokens (> 1,000 soft cap)
    res1, _ = await router.route_recommendation("sys", "user", {"turn_type": "pick"})
    assert res1.provider_id == "antigravity_cli"

    # Second call proactively switches to Gemini API without calling Antigravity again!
    res2, events2 = await router.route_recommendation("sys", "user", {"turn_type": "pick"})
    assert res2.provider_id == "gemini_api"
    assert agy_mock.calls == 1
    assert gemini_mock.calls == 1
    assert events2[0].reason == "soft_budget_exceeded"


@pytest.mark.asyncio
async def test_falls_back_to_zero_token_statistical_engine_when_all_llms_exhausted():
    cfg = AppConfig()
    cfg.llm.provider_order = ["antigravity_cli", "gemini_api", "statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())

    router.register_provider(FakeProvider("antigravity_cli", "Antigravity CLI", fail_with_quota=True))
    router.register_provider(FakeProvider("gemini_api", "Gemini API", fail_with_quota=True))

    context = {
        "turn_type": "pick",
        "role": "MIDDLE",
        "unavailable_champions": ["Zed", "Sylas"],
        "enemy_champions": ["Sylas", "Lee Sin"],
        "ally_champions": ["Ornn", "Jarvan IV"],
        "comfort_pool": ["Ahri", "Orianna", "Galio"],
        "recent_champions": [
            {"champion_name": "Ahri", "win_rate": 64.3, "games": 14},
            {"champion_name": "Galio", "win_rate": 66.7, "games": 6},
        ],
        "masteries": [{"champion_name": "Ahri", "mastery_points": 284500}],
        "lane_meta": [
            {
                "champion_name": "Galio",
                "tier": 1,
                "win_rate": 52.6,
                "strong_against": [{"opponent": "Sylas", "win_rate": 55.4, "delta": 3.8}],
                "weak_against": [],
                "synergies": [{"ally": "Jarvan IV", "win_rate": 56.1, "synergy_delta": 3.9}],
            },
            {
                "champion_name": "Ahri",
                "tier": 1,
                "win_rate": 52.1,
                "strong_against": [{"opponent": "Sylas", "win_rate": 53.4, "delta": 2.3}],
                "weak_against": [],
                "synergies": [{"ally": "Jarvan IV", "win_rate": 54.1, "synergy_delta": 2.2}],
            },
            {
                "champion_name": "Orianna",
                "tier": 1,
                "win_rate": 51.8,
                "strong_against": [],
                "weak_against": [],
                "synergies": [{"ally": "Ornn", "win_rate": 54.5, "synergy_delta": 2.5}],
            },
            {
                "champion_name": "Vex",
                "tier": 1,
                "win_rate": 52.4,
                "strong_against": [{"opponent": "Sylas", "win_rate": 54.3, "delta": 3.0}],
                "weak_against": [],
                "synergies": [],
            },
        ],
        "team_comp_needs": {"needed_damage_type": "AP", "needs_engage": False},
        "champion_traits": {
            "galio": {"damage_type": "AP", "traits": ["tank", "anti_ap"]},
            "ahri": {"damage_type": "AP", "traits": ["pick", "blind_safe"]},
        },
    }

    res, events = await router.route_recommendation("sys", "user", context)
    assert res.provider_id == "statistical_fallback"
    assert len(res.payload.recommendations) >= 3
    assert len(events) == 2


def test_deprecated_gemini_models_replaced_with_gemini_helium_and_aliases():
    assert normalize_gemini_model("gemini-2.5-flash") == "gemini-helium"
    assert normalize_gemini_model("gemini-2.0-flash") == "gemini-helium"
    assert normalize_gemini_model("gemini-1.5-pro") == "gemini-helium"
    assert normalize_gemini_model("gemini-4-argon") == "gemini-helium"
    assert normalize_gemini_model("gemini-4-helium") == "gemini-helium"
    assert normalize_gemini_model("Gemini-4-Helium") == "gemini-helium"
    assert normalize_gemini_model("gemini-helium") == "gemini-helium"
    assert normalize_gemini_model("gemini-4-hydrogen") == "gemini-4-hydrogen"
    assert normalize_gemini_model("gemini-4-neon") == "gemini-4-neon"


def test_resolve_gemini_thinking_level_clamps_minimal_only_where_unsupported():
    assert resolve_gemini_thinking_level("gemini-helium", "minimal") == "minimal"
    assert resolve_gemini_thinking_level("gemini-3.5-flash-lite", "minimal") == "minimal"
    assert resolve_gemini_thinking_level("gemini-4-hydrogen", "minimal") == "low"
    assert resolve_gemini_thinking_level("gemini-4-neon", "minimal") == "low"
    assert resolve_gemini_thinking_level("gemini-4-carbon", "minimal") == "low"
    assert resolve_gemini_thinking_level("gemini-4-hydrogen", "medium") == "medium"
    assert resolve_gemini_thinking_level("gemini-4-neon", "high") == "high"


def test_antigravity_cli_effort_flag_honors_model_suffixes():
    low_p = AntigravityCliProvider(ProviderConfig(model="gemini-helium-low", thinking_level="medium"))
    assert low_p._resolve_effort_flag() == "low"
    med_p = AntigravityCliProvider(ProviderConfig(model="gemini-helium-medium", thinking_level="minimal"))
    assert med_p._resolve_effort_flag() == "medium"
    high_p = AntigravityCliProvider(ProviderConfig(model="gemini-helium-high", thinking_level="minimal"))
    assert high_p._resolve_effort_flag() == "high"
    xhigh_p = AntigravityCliProvider(ProviderConfig(model="gemini-helium-xhigh", thinking_level="minimal"))
    assert xhigh_p._resolve_effort_flag() == "xhigh"
