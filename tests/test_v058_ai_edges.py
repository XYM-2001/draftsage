"""Regression tests for DraftSage v0.5.8 AI, compliance, and heuristic edge cases."""

from __future__ import annotations

import math
import time
from typing import Any

import pytest

from draftsage.agent.draft_agent import DRAFT_SYSTEM_INSTRUCTION, DraftAdvisorAgent
from draftsage.compliance.policy import validate_recommendation_bundle
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.base import LLMCallResult, LLMProvider
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    ChampionRecommendation,
    DraftRecommendationPayload,
    TokenUsage,
)
from draftsage.services.ddragon import _CORE_CHAMPIONS, DataDragonService
from draftsage.services.lcu_watcher import DraftSlot, DraftState, BanEntry
from draftsage.services.opgg_mcp import ChampionMetaStats, OpggMcpClient
from draftsage.services.riot_api import build_demo_player_profile


class _StaticMockProvider(LLMProvider):
    provider_id = "gemini_api"
    display_name = "Static Mock Provider"

    def __init__(self, payload: DraftRecommendationPayload) -> None:
        self._payload = payload

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "ready")

    async def generate_recommendations(
        self, system_instruction: str, user_prompt: str, context: dict[str, Any]
    ) -> LLMCallResult:
        return LLMCallResult(
            payload=self._payload,
            provider_id=self.provider_id,
            model_used="mock-v058",
            usage=TokenUsage(input_tokens=100, output_tokens=80, total_tokens=180),
        )


def _make_draft(
    ddragon: DataDragonService,
    *,
    role: str = "TOP",
    bans: list[str] | None = None,
    allies: list[tuple[str, str]] | None = None,
    enemies: list[tuple[str, str]] | None = None,
) -> DraftState:
    ally_map = dict(allies or [])
    enemy_map = dict(enemies or [])
    roles = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")
    my_team = []
    for idx, r in enumerate(roles):
        cname = ally_map.get(r, "")
        info = ddragon.get_by_name(cname) if cname else None
        my_team.append(
            DraftSlot(
                cell_id=idx,
                assigned_position=r,
                display_label="You" if r == role else f"Ally {idx + 1}",
                is_self=(r == role),
                champion_id=info.champion_id if info else 0,
                champion_name=info.name if info else "",
                champion_key=info.key if info else "",
                icon_url=info.icon_url if info else "",
                locked=bool(info),
            )
        )
    their_team = []
    for idx, r in enumerate(roles):
        cname = enemy_map.get(r, "")
        info = ddragon.get_by_name(cname) if cname else None
        their_team.append(
            DraftSlot(
                cell_id=5 + idx,
                assigned_position=r,
                display_label=f"Enemy {idx + 1}",
                is_self=False,
                champion_id=info.champion_id if info else 0,
                champion_name=info.name if info else "",
                champion_key=info.key if info else "",
                icon_url=info.icon_url if info else "",
                locked=bool(info),
            )
        )
    return DraftState(
        source="simulator",
        gameflow_phase="ChampSelect",
        is_my_turn=True,
        turn_action_type="pick",
        local_role=role,
        my_team=my_team,
        their_team=their_team,
        their_bans=[BanEntry(champion_name=b) for b in (bans or [])],
        anonymized=True,
    )


def test_validate_recommendation_bundle_scans_all_text_fields() -> None:
    base = [
        {"champion_name": "Ahri", "rationale": "Safe waveclear."},
        {"champion_name": "Orianna", "rationale": "Teamfight control."},
        {"champion_name": "Galio", "rationale": "Anti-AP peel."},
    ]

    for field, value in [
        ("tradeoff", "Check augment win rate before picking."),
        ("tag", "Calculated MMR pick"),
        ("synergy_notes", ["Track enemy ult timer for roams."]),
        ("counter_notes", ["Beats hidden elo abusers."]),
    ]:
        recs = [dict(r) for r in base]
        recs[0][field] = value
        violations = validate_recommendation_bundle(recs, set())
        assert violations, f"Expected compliance violation in field '{field}'"


@pytest.mark.asyncio
async def test_finalize_response_canonicalizes_aliases_and_drops_hallucinations() -> None:
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="TOP")
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable")
    top_meta = [
        ChampionMetaStats(champion_name="Garen", role="TOP", tier=1, win_rate=52.5, win_rate_rank=1, pick_rate=7.0),
        ChampionMetaStats(champion_name="Malphite", role="TOP", tier=1, win_rate=52.2, win_rate_rank=2, pick_rate=6.0),
        ChampionMetaStats(champion_name="Ornn", role="TOP", tier=2, win_rate=51.8, win_rate_rank=3, pick_rate=5.0),
        ChampionMetaStats(champion_name="Shen", role="TOP", tier=2, win_rate=51.5, win_rate_rank=4, pick_rate=4.5),
        ChampionMetaStats(champion_name="Wukong", role="TOP", tier=2, win_rate=51.2, win_rate_rank=5, pick_rate=4.0),
    ]

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": top_meta, "JUNGLE": [], "MIDDLE": [], "BOTTOM": [], "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]

    # Case 1: Banned Wukong returned as "MonkeyKing" + hallucinated champ + forbidden tradeoff text
    bad_payload = DraftRecommendationPayload(
        turn_type="pick",
        strategic_summary="Solid top options.",
        team_comp_gap="Need frontline.",
        recommendations=[
            ChampionRecommendation(rank=1, champion_name="MonkeyKing", tag="Bruiser", confidence_score=90, rationale="Teamfight."),
            ChampionRecommendation(rank=2, champion_name="NotARealChamp", tag="Meta", confidence_score=88, rationale="Fake."),
            ChampionRecommendation(
                rank=3,
                champion_name="Garen",
                tag="Safe",
                confidence_score=86,
                rationale="Simple lane.",
                tradeoff="Check augment win rate before locking.",
            ),
        ],
    )
    cfg = AppConfig()
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    router = LLMRouter(cfg, SecretStore(), enable_response_cache=False)
    router.register_provider(_StaticMockProvider(bad_payload))
    agent = DraftAdvisorAgent(dd, opgg, router)

    draft = _make_draft(dd, role="TOP", bans=["Wukong"])
    resp = await agent.recommend_with_llm(draft, profile)
    names = [r.champion_name for r in resp.recommendations]
    assert resp.compliance_verified is True
    assert len(names) >= 3
    assert "Wukong" not in names
    assert "MonkeyKing" not in names
    assert "NotARealChamp" not in names
    assert all("augment win rate" not in (r.tradeoff or "").lower() for r in resp.recommendations)
    assert all(dd.get_by_name(n) is not None for n in names)

    # Case 2: Duplicate alias ("MonkeyKing" + "Wukong") unbanned triggers deduplication
    dup_payload = DraftRecommendationPayload(
        turn_type="pick",
        strategic_summary="Top options.",
        team_comp_gap="Frontline.",
        recommendations=[
            ChampionRecommendation(rank=1, champion_name="MonkeyKing", tag="Engage", confidence_score=90, rationale="R engage."),
            ChampionRecommendation(rank=2, champion_name="Wukong", tag="Bruiser", confidence_score=88, rationale="Duplicate."),
            ChampionRecommendation(rank=3, champion_name="Garen", tag="Safe", confidence_score=85, rationale="Simple."),
        ],
    )
    router.register_provider(_StaticMockProvider(dup_payload))
    resp_dup = await agent.recommend_with_llm(_make_draft(dd, role="TOP"), profile)
    dup_names = [r.champion_name for r in resp_dup.recommendations]
    assert resp_dup.compliance_verified is True
    assert len(dup_names) == len(set(dup_names))
    assert "Wukong" in dup_names
    assert "MonkeyKing" not in dup_names

    # Case 3: Clean alias canonicalized without needing fallback
    clean_alias_payload = DraftRecommendationPayload(
        turn_type="pick",
        strategic_summary="Balanced options.",
        team_comp_gap="Frontline.",
        recommendations=[
            ChampionRecommendation(rank=1, champion_name="MonkeyKing", tag="Engage", confidence_score=90, rationale="R engage."),
            ChampionRecommendation(rank=2, champion_name="Malphite", tag="Tank", confidence_score=88, rationale="Armor."),
            ChampionRecommendation(rank=3, champion_name="Garen", tag="Safe", confidence_score=85, rationale="Simple."),
        ],
    )
    router.register_provider(_StaticMockProvider(clean_alias_payload))
    resp_alias = await agent.recommend_with_llm(_make_draft(dd, role="TOP"), profile)
    alias_names = [r.champion_name for r in resp_alias.recommendations]
    assert resp_alias.compliance_verified is True
    assert alias_names == ["Wukong", "Malphite", "Garen"]

    await opgg.aclose()
    await router.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,turn_type", [("draft", "pick"), ("draft", "ban"), ("aram", "pick"), ("aram_mayhem", "pick")])
async def test_heuristic_handles_empty_or_sub_three_candidates_cleanly(mode: str, turn_type: str) -> None:
    provider = StatisticalFallbackProvider()
    unavailable = ["MonkeyKing", "Ahri", "Garen"]
    allies = ["Ornn", "Vi"]
    context: dict[str, Any] = {
        "game_mode": mode,
        "turn_type": turn_type,
        "role": "TOP",
        "lane_meta": [],
        "all_roles_meta": {},
        "unavailable_champions": unavailable,
        "ally_champions": allies,
        "self_intent_champion": "Darius",
    }
    res = await provider.generate_recommendations("sys", "prompt", context)
    names = [r.champion_name for r in res.payload.recommendations]
    assert 3 <= len(names) <= 5
    assert len(set(names)) == len(names)
    forbidden_low = {"wukong", "monkeyking", "ahri", "garen"}
    if turn_type == "ban":
        forbidden_low.update({"ornn", "vi", "darius"})
    assert all(n.lower() not in forbidden_low for n in names)

    # Partial pool (only 2 unbanned champs) keeps both and pads cleanly to 3
    partial_ctx = {
        **context,
        "unavailable_champions": ["Wukong", "Ahri", "Garen"],
        "lane_meta": [
            {"champion_name": "Malphite", "win_rate": 52.0, "pick_rate": 6.0, "tier": 1, "win_rate_rank": 1},
            {"champion_name": "Shen", "win_rate": 51.5, "pick_rate": 4.0, "tier": 2, "win_rate_rank": 2},
            {"champion_name": "Wukong", "win_rate": 55.0, "pick_rate": 9.0, "tier": 1, "win_rate_rank": 1},
        ],
    }
    partial_res = await provider.generate_recommendations("sys", "prompt", partial_ctx)
    p_names = [r.champion_name for r in partial_res.payload.recommendations]
    assert len(p_names) == 3
    assert "Malphite" in p_names and "Shen" in p_names
    assert "Wukong" not in p_names


@pytest.mark.asyncio
async def test_heuristic_raises_when_entire_champion_roster_is_unavailable() -> None:
    provider = StatisticalFallbackProvider()
    all_names = [name for _, _, name, _, _, _ in _CORE_CHAMPIONS]
    with pytest.raises(ValueError, match="Unable to produce 3 legal distinct"):
        await provider.generate_recommendations(
            "sys",
            "prompt",
            {"game_mode": "draft", "turn_type": "pick", "role": "MIDDLE", "lane_meta": [], "unavailable_champions": all_names},
        )


def test_compute_personal_readiness_and_competitive_mastery_guards() -> None:
    now_ms = int(time.time() * 1000)

    # NaN / inf float inputs do not raise and yield finite comfort_score
    r_nan = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=40_000,
        personal_games=8,
        personal_wr=float("nan"),
        personal_kda=float("nan"),
        meta_wr=float("inf"),
        weighted_counter_pts=float("nan"),
        comp_bonus=float("-inf"),
        now_ms=now_ms,
    )
    assert math.isfinite(r_nan["comfort_score"])
    assert math.isfinite(r_nan["raw_ev_delta"])
    assert r_nan["is_cold_form"] is False
    assert r_nan["is_hot_streak"] is False

    # WR clamped to [0, 100]
    r_high = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=10_000, personal_games=10, personal_wr=150.0, target_role="MIDDLE", now_ms=now_ms
    )
    assert "10g/100%" in r_high["prompt_tag"]
    r_low = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=10_000, personal_games=10, personal_wr=-20.0, target_role="MIDDLE", now_ms=now_ms
    )
    assert "10g/0%" in r_low["prompt_tag"]
    assert r_low["is_cold_form"] is True

    # Superscript / non-ASCII streak digit rejected without ValueError
    r_streak = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=20_000,
        personal_games=5,
        personal_wr=55.0,
        recent_streak="W²",
        now_ms=now_ms,
    )
    assert "W²" not in r_streak["prompt_tag"]

    # Epoch-seconds last_play_time_ms normalized to ms (5 days ago -> not rusty)
    five_days_ago_sec = int(now_ms / 1000) - (5 * 86_400)
    r_sec = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=60_000,
        last_play_time_ms=five_days_ago_sec,
        personal_games=0,
        now_ms=now_ms,
    )
    assert r_sec["days_since_played"] is not None
    assert 4 <= r_sec["days_since_played"] <= 6
    assert r_sec["is_rusty"] is False

    # is_cold_form gated on role_match
    r_offrole = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=50_000,
        personal_games=10,
        personal_wr=20.0,
        personal_role="TOP",
        target_role="MIDDLE",
        now_ms=now_ms,
    )
    assert r_offrole["role_match"] is False
    assert r_offrole["is_cold_form"] is False

    r_samerole = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=50_000,
        personal_games=10,
        personal_wr=20.0,
        personal_role="MIDDLE",
        target_role="MIDDLE",
        now_ms=now_ms,
    )
    assert r_samerole["role_match"] is True
    assert r_samerole["is_cold_form"] is True

    # is_competitive_mastery_candidate rejects NaN/inf fields
    valid = {"comfort_score": 4.0, "weighted_counter_pts": 0.0, "score": 60.0, "fit_tags": []}
    assert StatisticalFallbackProvider.is_competitive_mastery_candidate(valid, ref_score=65.0) is True
    for bad_field, bad_val in [
        ("comfort_score", float("nan")),
        ("comfort_score", float("inf")),
        ("weighted_counter_pts", float("nan")),
        ("score", float("nan")),
        ("score", float("-inf")),
    ]:
        assert (
            StatisticalFallbackProvider.is_competitive_mastery_candidate(
                {**valid, bad_field: bad_val}, ref_score=65.0
            )
            is False
        )
    assert StatisticalFallbackProvider.is_competitive_mastery_candidate(valid, ref_score=float("nan")) is False


def test_opgg_min_pick_rate_zero_is_preserved() -> None:
    lane_meta = [
        {"champion_name": "Ahri", "win_rate": 54.0, "win_rate_rank": 1, "tier": 1, "pick_rate": 0.5, "ban_rate": 5.0},
    ]
    ctx_zero = {
        "role": "MIDDLE",
        "lane_meta": lane_meta,
        "unavailable_champions": [],
        "enemy_champions": [],
        "ally_champions": [],
        "opgg_min_pick_rate": 0.0,
    }
    ctx_default = {**ctx_zero, "opgg_min_pick_rate": 1.0}

    pick_zero = StatisticalFallbackProvider.score_pick_candidates(ctx_zero)[0]
    pick_default = StatisticalFallbackProvider.score_pick_candidates(ctx_default)[0]
    assert pick_zero["score"] > pick_default["score"] + 10.0

    ban_zero = StatisticalFallbackProvider.score_ban_candidates(ctx_zero)[0]
    ban_default = StatisticalFallbackProvider.score_ban_candidates(ctx_default)[0]
    assert ban_zero["score"] > ban_default["score"] + 10.0


@pytest.mark.asyncio
async def test_aram_zero_allies_skips_poke_bonus_and_assassin_penalty() -> None:
    provider = StatisticalFallbackProvider()
    lane_meta = [
        {"champion_name": "Zed", "win_rate": 50.0, "pick_rate": 5.0, "tier": 2, "win_rate_rank": 2},
        {"champion_name": "Xerath", "win_rate": 50.0, "pick_rate": 5.0, "tier": 2, "win_rate_rank": 1},
        {"champion_name": "Garen", "win_rate": 50.0, "pick_rate": 5.0, "tier": 2, "win_rate_rank": 3},
    ]
    traits = {
        "zed": {"damage_type": "AD", "traits": ["assassin"]},
        "xerath": {"damage_type": "AP", "traits": ["poke", "artillery"]},
        "garen": {"damage_type": "AD", "traits": ["bruiser"]},
    }
    ctx_empty = {
        "game_mode": "aram",
        "turn_type": "pick",
        "lane_meta": lane_meta,
        "champion_traits": traits,
        "ally_champions": [],
        "team_comp_needs": {"picked_count": 0, "tank_count": 0, "engage_count": 0, "poke_count": 0},
    }
    res_empty = await provider.generate_recommendations("sys", "prompt", ctx_empty)
    by_name_empty = {r.champion_name: r for r in res_empty.payload.recommendations}
    assert by_name_empty["Zed"].matchup_delta == 0.0
    assert by_name_empty["Xerath"].matchup_delta == 0.0
    assert all("without allied frontline" not in n for n in by_name_empty["Zed"].counter_notes)
    assert all("long-range poke" not in n for n in by_name_empty["Xerath"].counter_notes)

    ctx_one_ally = {
        **ctx_empty,
        "ally_champions": ["Sivir"],
        "team_comp_needs": {"picked_count": 1, "tank_count": 0, "engage_count": 0, "poke_count": 0},
    }
    res_one = await provider.generate_recommendations("sys", "prompt", ctx_one_ally)
    by_name_one = {r.champion_name: r for r in res_one.payload.recommendations}
    assert by_name_one["Zed"].matchup_delta < 0.0
    assert by_name_one["Xerath"].matchup_delta > 0.0


def test_shortlist_draft_candidates_fills_when_scored_candidates_empty() -> None:
    names = [
        "Aatrox", "Darius", "Garen", "Malphite", "Ornn", "Shen",
        "Ahri", "Orianna", "Syndra", "Viktor", "Lux", "Xerath",
    ]
    available_meta = [
        {"champion_name": n, "win_rate": 53.0 - idx * 0.2, "pick_rate": 5.0}
        for idx, n in enumerate(names)
    ]
    traits = {
        n.lower(): {"damage_type": "AD" if idx < 6 else "AP", "traits": []}
        for idx, n in enumerate(names)
    }
    ctx = {
        "turn_type": "pick",
        "role": "TOP",
        "champion_traits": traits,
        "team_comp_needs": {"needed_damage_type": "AD", "damage_skew_severity": "critical", "pure_ap_count": 3},
    }
    shortlisted = DraftAdvisorAgent._shortlist_draft_candidates(
        available_meta=available_meta,
        context=ctx,
        target_enemies_low=set(),
        allies_low=set(),
        max_candidates=11,
        scored_candidates=[],
    )
    assert len(shortlisted) == 11
    short_names = [m["champion_name"] for m in shortlisted]
    # All 6 AD champions should be included before any avoided AP champions
    assert all(n in short_names for n in names[:6])


def test_draft_system_instruction_invariants() -> None:
    assert len(DRAFT_SYSTEM_INSTRUCTION) <= 850
    assert "COUNTERS, WIN RATE & COMP FIT OVER MASTERY" in DRAFT_SYSTEM_INSTRUCTION
