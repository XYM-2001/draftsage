"""Regression tests for DraftSage v0.5.10 AI, heuristic, and OP.GG sanity fixes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from draftsage.agent.draft_agent import DraftAdvisorAgent, _trim_board_synergies
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.base import LLMCallResult, LLMProvider
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    AramAugmentRecommendation,
    ChampionRecommendation,
    DraftRecommendationPayload,
    TokenUsage,
)
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import BenchChampion, DraftSlot, DraftState
from draftsage.services.opgg_mcp import (
    AramAugmentInfo,
    ChampionMetaStats,
    MatchupEdge,
    OpggMcpClient,
)
from draftsage.services.riot_api import build_demo_player_profile


class _MockLlmProvider(LLMProvider):
    provider_id = "gemini_api"
    display_name = "Mock LLM Provider"

    def __init__(self, payload: DraftRecommendationPayload) -> None:
        self._payload = payload

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "ready")

    async def generate_recommendations(
        self, system_instruction: str, user_prompt: str, context: dict[str, Any]
    ) -> LLMCallResult:
        return LLMCallResult(
            payload=self._payload.model_copy(deep=True),
            provider_id=self.provider_id,
            model_used="mock-v0510",
            usage=TokenUsage(input_tokens=100, output_tokens=80, total_tokens=180),
        )


def _slot(
    cell_id: int,
    role: str,
    champ: str = "",
    *,
    is_self: bool = False,
    team: str = "Ally",
    intent: str = "",
) -> DraftSlot:
    return DraftSlot(
        cell_id=cell_id,
        assigned_role=role,
        display_label="You" if is_self else f"{team} {cell_id + 1}",
        is_self=is_self,
        champion_name=champ,
        intent_champion_name=intent,
        locked_in=bool(champ),
    )


def _meta_dict(
    name: str,
    *,
    role: str = "MIDDLE",
    wr: float = 51.0,
    pr: float = 6.0,
    br: float = 4.0,
    tier: int = 2,
    rank: int = 5,
    strong: list[dict[str, Any]] | None = None,
    weak: list[dict[str, Any]] | None = None,
    synergies: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "champion_name": name,
        "role": role,
        "win_rate": wr,
        "pick_rate": pr,
        "ban_rate": br,
        "tier": tier,
        "win_rate_rank": rank,
        "strong_against": strong or [],
        "weak_against": weak or [],
        "synergies": synergies or [],
    }


# ---------------------------------------------------------------------------
# 1. AramAugmentRecommendation.rarity populated in Stage 1 & Stage 2
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_aram_mayhem_augment_rarity_populated_stage1_and_stage2() -> None:
    dd = DataDragonService()
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline")
    cfg = AppConfig()
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    router = LLMRouter(cfg, SecretStore(), enable_response_cache=False)

    mock_payload = DraftRecommendationPayload(
        turn_type="pick",
        strategic_summary="Jinx hypercarry high-rolls in Mayhem.",
        team_comp_gap="Balanced frontline and backline DPS.",
        recommendations=[
            ChampionRecommendation(
                rank=1,
                champion_name="Jinx",
                tag="Keep Current · Mayhem High-Roll",
                pool_status="current",
                confidence_score=92,
                rationale="Huge crit and attack speed scaling with top Mayhem augments.",
                tradeoff="Needs peel against engage.",
            ),
            ChampionRecommendation(
                rank=2,
                champion_name="Brand",
                tag="Swap from Bench · Top ARAM WR",
                pool_status="bench",
                confidence_score=86,
                rationale="Infernal Conduit burn melts clumped enemies.",
                tradeoff="Immobile against dive.",
                recommended_augments=[
                    AramAugmentRecommendation(
                        id=1051,
                        name="Infernal Conduit",
                        tier=0,
                        grade="S+",
                        description="Abilities apply stacking burns.",
                    ),
                ],
            ),
            ChampionRecommendation(
                rank=3,
                champion_name="Amumu",
                tag="Swap from Bench · Frontline",
                pool_status="bench",
                confidence_score=82,
                rationale="Reliable engage frontline.",
                tradeoff="Takes poke before level 6.",
            ),
        ],
    )
    router.register_provider(_MockLlmProvider(mock_payload))
    agent = DraftAdvisorAgent(dd, opgg, router)
    profile = build_demo_player_profile(dd, preferred_role="BOTTOM")

    draft = DraftState(
        source="lcu",
        gameflow_phase="ChampSelect",
        game_mode="aram_mayhem",
        phase="BAN_PICK",
        local_cell_id=0,
        is_my_turn=True,
        turn_action_type="pick",
        my_team=[
            _slot(0, "ARAM", "Jinx", is_self=True),
            _slot(1, "ARAM", "Ornn"),
            _slot(2, "ARAM", "Lux"),
        ],
        bench_champions=[
            BenchChampion(champion_name="Brand"),
            BenchChampion(champion_name="Amumu"),
        ],
    )

    # Stage 1 (heuristic instant)
    stage1 = await agent.recommend_instant(draft, profile)
    s1_jinx = next(r for r in stage1.recommendations if r.champion_name == "Jinx")
    assert s1_jinx.recommended_augments
    s1_by_name = {a.name: a for a in s1_jinx.recommended_augments}
    assert s1_by_name["Scopier Weapons"].rarity == "gold"
    assert s1_by_name["Dual Wield"].rarity == "prismatic"
    assert all(a.rarity in {"silver", "gold", "prismatic"} for a in s1_jinx.recommended_augments)

    # Stage 2 (LLM hydration for empty augments AND backfill for LLM-provided augment missing rarity)
    stage2 = await agent.recommend_with_llm(draft, profile)
    s2_jinx = next(r for r in stage2.recommendations if r.champion_name == "Jinx")
    assert s2_jinx.recommended_augments
    s2_by_name = {a.name: a for a in s2_jinx.recommended_augments}
    assert s2_by_name["Scopier Weapons"].rarity == "gold"
    assert s2_by_name["Dual Wield"].rarity == "prismatic"
    s2_brand = next(r for r in stage2.recommendations if r.champion_name == "Brand")
    assert s2_brand.recommended_augments[0].rarity == "prismatic"

    await opgg.aclose()
    await router.aclose()


# ---------------------------------------------------------------------------
# 2. Negative / zero enemy anti-synergies are NOT scored as Combo Denial Bans
# ---------------------------------------------------------------------------


def test_ban_scoring_ignores_negative_and_zero_enemy_anti_synergies() -> None:
    lulu_anti = _meta_dict(
        "Lulu",
        role="UTILITY",
        wr=50.5,
        pr=6.0,
        br=4.0,
        synergies=[{"ally": "Ezreal", "win_rate": 45.5, "synergy_delta": -4.5}],
    )
    karma_no_delta_neg = _meta_dict(
        "Karma",
        role="UTILITY",
        wr=50.5,
        pr=6.0,
        br=4.0,
        synergies=[{"ally": "Ezreal", "win_rate": 47.0}],
    )
    nami_zero = _meta_dict(
        "Nami",
        role="UTILITY",
        wr=50.5,
        pr=6.0,
        br=4.0,
        synergies=[{"ally": "Ezreal", "win_rate": 52.0, "synergy_delta": 0.0}],
    )
    lux_pos = _meta_dict(
        "Lux",
        role="UTILITY",
        wr=50.5,
        pr=6.0,
        br=4.0,
        synergies=[{"ally": "Ezreal", "win_rate": 54.0, "synergy_delta": 3.0}],
    )
    braum_no_delta_pos = _meta_dict(
        "Braum",
        role="UTILITY",
        wr=50.5,
        pr=6.0,
        br=4.0,
        synergies=[{"ally": "Ezreal", "win_rate": 53.5}],
    )

    ctx = {
        "role": "UTILITY",
        "lane_meta": [lulu_anti, karma_no_delta_neg, nami_zero, lux_pos, braum_no_delta_pos],
        "all_roles_meta": {
            "UTILITY": [lulu_anti, karma_no_delta_neg, nami_zero, lux_pos, braum_no_delta_pos],
        },
        "enemy_champions": ["Ezreal"],
        "ally_champions": [],
        "unavailable_champions": [],
    }
    scored = StatisticalFallbackProvider.score_ban_candidates(ctx)
    by_name = {x["stat"]["champion_name"]: x for x in scored}

    for champ in ("Lulu", "Karma", "Nami"):
        assert "COMBO_DENY" not in by_name[champ]["fit_tags"]
        assert by_name[champ]["synergy_denial"] == []
        assert by_name[champ]["synergy_denial_bonus"] == 0.0

    assert "COMBO_DENY" in by_name["Lux"]["fit_tags"]
    assert by_name["Lux"]["synergy_denial_bonus"] == pytest.approx(14.4)
    assert "COMBO_DENY" in by_name["Braum"]["fit_tags"]
    assert by_name["Braum"]["synergy_denial_bonus"] == pytest.approx(16.8)
    assert by_name["Lux"]["score"] > by_name["Lulu"]["score"]


# ---------------------------------------------------------------------------
# 3. Null-safe OP.GG live JSON parsing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_opgg_live_json_null_fields_do_not_crash() -> None:
    async def _mock_call(tool_name: str, arguments: dict[str, Any]) -> Any:
        if tool_name == "lol_list_lane_meta_champions":
            return {
                "data": {
                    "positions": {
                        "top": [{"champion": "Garen", "play": 1000, "win": 520, "ban_rate": None, "pick_rate": None, "tier": None}],
                        "jungle": [{"champion": "Amumu", "play": None, "win": None, "win_rate": None, "pick_rate": None, "ban_rate": None, "tier": None}],
                        "mid": [{"champion": "Ahri", "play": 1000, "win": 530, "ban_rate": None}],
                        "adc": [{"champion": "Jinx", "play": 1000, "win": 525, "ban_rate": 0.08}],
                        "support": [{"champion": "Thresh", "play": 1000, "win": 510, "ban_rate": None}],
                    }
                }
            }
        if tool_name == "lol_get_champion_synergies":
            return {
                "data": {
                    "synergies": [
                        {"synergy_champion_name": "Lulu", "play": None, "win": None, "win_rate": None},
                        {"synergy_champion_name": "Thresh", "play": 500, "win": 270, "win_rate": None},
                    ]
                }
            }
        if tool_name == "lol_get_champion_analysis":
            return {
                "data": {
                    "summary": {
                        "average_stats": {
                            "win_rate": 0.52,
                            "pick_rate": None,
                            "tier": None,
                            "play": None,
                        }
                    }
                }
            }
        return {}

    client = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline")
    client.call_tool = _mock_call  # type: ignore[method-assign]

    all_lanes = await client._fetch_all_lanes_live()
    assert set(all_lanes.keys()) == {"TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"}
    assert all_lanes["MIDDLE"][0].champion_name == "Ahri"
    assert all_lanes["MIDDLE"][0].win_rate == 53.0

    # _parse_champion_analysis must survive explicit nulls in every section
    parsed = OpggMcpClient._parse_champion_analysis(
        "Ahri",
        "MIDDLE",
        {
            "summary": {
                "average_stats": {
                    "win_rate": None,
                    "pick_rate": None,
                    "ban_rate": None,
                    "play": None,
                    "tier": None,
                }
            },
            "strong_counters": [
                {"champion_name": "Veigar", "play": None, "win": None, "my_win_rate": None, "win_rate": None},
                {"champion_name": "Lux", "play": 0, "win": None, "my_win_rate": None, "win_rate": 0.55},
            ],
            "weak_counters": [
                {"champion_name": "Galio", "play": None, "win": None, "my_win_rate": None},
            ],
            "counters": [
                {"champion_name": "Zed", "play": None, "win_rate": None},
            ],
            "synergies": {
                "jungle": [{"synergy_champion_name": "Vi", "play": None, "win": None, "win_rate": None}],
            },
        },
        fallback=None,
    )
    assert parsed.win_rate == 50.0
    assert any(e.opponent == "Lux" and e.win_rate == 55.0 for e in parsed.strong_against)
    assert any(e.opponent == "Galio" for e in parsed.weak_against)

    # Also survives {"summary": None}
    parsed_null_summary = OpggMcpClient._parse_champion_analysis(
        "Ahri", "MIDDLE", {"summary": None}, fallback=None
    )
    assert parsed_null_summary.win_rate == 50.0

    # Synergies & ARAM single-champ null safety
    syns = await client.get_champion_synergies("Jinx", "BOTTOM", "UTILITY")
    assert any(e.ally == "Thresh" and e.win_rate == 54.0 for e in syns)

    aram_stat = await client.get_aram_champion_stats("Ahri", include_augments=False, force_refresh=True)
    assert aram_stat.win_rate == 52.0
    await client.aclose()


# ---------------------------------------------------------------------------
# 4. Stage-1 ARAM: Mayhem champion trait lookup (no bruiser fallback on enchanters/ADCs)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage1_aram_mayhem_trait_lookup_and_extra_champions_override() -> None:
    dd = DataDragonService()
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore(), enable_response_cache=False)
    agent = DraftAdvisorAgent(dd, opgg, router)
    profile = build_demo_player_profile(dd, preferred_role="UTILITY")

    draft = DraftState(
        source="lcu",
        gameflow_phase="ChampSelect",
        game_mode="aram_mayhem",
        phase="BAN_PICK",
        local_cell_id=0,
        is_my_turn=True,
        turn_action_type="pick",
        my_team=[
            _slot(0, "ARAM", "Sona", is_self=True),
            _slot(1, "ARAM", "Ornn"),
            _slot(2, "ARAM", "Lux"),
        ],
        bench_champions=[
            BenchChampion(champion_name="Caitlyn"),
            BenchChampion(champion_name="Lulu"),
            BenchChampion(champion_name="Ashe"),
        ],
    )

    stage1 = await agent.recommend_instant(draft, profile)
    by_name = {r.champion_name: r for r in stage1.recommendations}
    for champ in ("Sona", "Caitlyn", "Lulu", "Ashe"):
        assert champ in by_name
        aug_names = {a.name for a in by_name[champ].recommended_augments}
        assert aug_names, f"{champ} should have Mayhem augments"
        assert "Dashing" not in aug_names, f"{champ} must not get bruiser augment Dashing"
        assert "Goliath" not in aug_names, f"{champ} must not get bruiser augment Goliath"
    assert {"Recursion", "Eureka"} & {a.name for a in by_name["Sona"].recommended_augments}
    assert {"Scopier Weapons", "Dual Wield", "Tap Dancer", "Upgrade Infinity Edge", "Soul Siphon"} & {
        a.name for a in by_name["Caitlyn"].recommended_augments
    }

    # Direct opgg.get_aram_meta without trait_lookup must still replace offline bruiser augments
    # when extra_champions provides real traits
    opgg_direct = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline")
    sona_info = dd.get_by_name("Sona")
    cait_info = dd.get_by_name("Caitlyn")
    assert sona_info is not None and cait_info is not None
    direct_stats = await opgg_direct.get_aram_meta(
        mayhem=True,
        extra_champions=[
            (sona_info.name, sona_info.champion_id, list(sona_info.traits), sona_info.damage_type),
            (cait_info.name, cait_info.champion_id, list(cait_info.traits), cait_info.damage_type),
        ],
        fetch_live=False,
    )
    direct_by_name = {s.champion_name: s for s in direct_stats}
    sona_augs = {a.name for a in direct_by_name["Sona"].top_augments}
    cait_augs = {a.name for a in direct_by_name["Caitlyn"].top_augments}
    assert "Dashing" not in sona_augs and "Goliath" not in sona_augs
    assert "Dashing" not in cait_augs and "Goliath" not in cait_augs
    assert {"Recursion", "Eureka"} & sona_augs
    assert {"Scopier Weapons", "Dual Wield", "Tap Dancer", "Upgrade Infinity Edge", "Soul Siphon"} & cait_augs

    # Cached live OP.GG augments must NOT be overwritten by offline fallback
    live_aug = AramAugmentInfo(id=9999, name="Live Custom Aug", rarity="prismatic", tier=0)
    opgg_direct._mem_aram_champs["sona"] = (
        time.monotonic() + 300.0,
        ChampionMetaStats(
            champion_name="Sona",
            role="ARAM",
            win_rate=55.0,
            top_augments=[live_aug],
            data_source="opgg_mcp",
        ),
    )
    preserved = await opgg_direct.get_aram_meta(
        mayhem=True,
        extra_champions=[(sona_info.name, sona_info.champion_id, list(sona_info.traits), sona_info.damage_type)],
        fetch_live=False,
    )
    preserved_sona = next(s for s in preserved if s.champion_name == "Sona")
    assert preserved_sona.top_augments[0].name == "Live Custom Aug"

    await opgg.aclose()
    await opgg_direct.aclose()
    await router.aclose()


# ---------------------------------------------------------------------------
# 5. Stage-1 vs Stage-2 matchup_delta consistency & Hard Counter gate
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_matchup_delta_sign_alignment_stage_parity_and_hard_counter_gate() -> None:
    # 5A: opgg_mcp never puts negative delta in strong_against or positive delta in weak_against
    jinx_parsed = OpggMcpClient._parse_champion_analysis(
        "Jinx",
        "BOTTOM",
        {
            "summary": {"average_stats": {"win_rate": 0.54, "play": 10000}},
            "strong_counters": [
                {"champion_name": "Ashe", "play": 450, "win": 234},  # 52% WR vs 54% baseline -> -1.5
                {"champion_name": "Sivir", "play": 450, "win": 252},  # 56% WR vs 54% baseline -> +1.5
            ],
            "weak_counters": [
                {"champion_name": "Draven", "play": 450, "win": 207, "my_win_rate": 0.46},  # 46% -> -6.0
            ],
        },
        fallback=None,
    )
    assert all(e.delta >= 0.0 for e in jinx_parsed.strong_against)
    assert all(e.delta <= 0.0 for e in jinx_parsed.weak_against)
    assert any(e.opponent == "Sivir" and e.delta == 1.5 for e in jinx_parsed.strong_against)
    assert any(e.opponent == "Ashe" and e.delta == -1.5 for e in jinx_parsed.weak_against)

    azir_parsed = OpggMcpClient._parse_champion_analysis(
        "Azir",
        "MIDDLE",
        {
            "summary": {"average_stats": {"win_rate": 0.45, "play": 5000}},
            "weak_counters": [
                {"champion_name": "Sylas", "play": 450, "my_win_rate": 0.47},  # <50% WR -> stays weak with <0 delta
                {"champion_name": "Yuumi", "play": 450, "my_win_rate": 0.52},  # >50% WR -> moves to strong with >0 delta
            ],
            "counters": [
                {"champion_name": "Lux", "play": 450, "win_rate": 0.44},
            ],
        },
        fallback=None,
    )
    assert all(e.delta >= 0.0 for e in azir_parsed.strong_against)
    assert all(e.delta <= 0.0 for e in azir_parsed.weak_against)
    assert any(e.opponent == "Sylas" and e.delta < 0.0 for e in azir_parsed.weak_against)
    assert any(e.opponent == "Yuumi" and e.delta > 0.0 for e in azir_parsed.strong_against)

    # 5B: Stage 1 & Stage 2 produce identical matchup_delta (using sc_item["matchup_delta_mean"])
    dd = DataDragonService()
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline")
    bot_meta = [
        jinx_parsed.model_copy(update={"tier": 1, "win_rate_rank": 1, "pick_rate": 10.0}),
        ChampionMetaStats(
            champion_name="Caitlyn",
            role="BOTTOM",
            tier=1,
            win_rate=53.5,
            win_rate_rank=2,
            pick_rate=9.0,
            strong_against=[MatchupEdge(opponent="Ashe", win_rate=53.0, delta=2.0, games=450)],
            weak_against=[MatchupEdge(opponent="Leona", win_rate=48.0, delta=-2.0, games=450)],
        ),
        ChampionMetaStats(
            champion_name="Kai'Sa",
            role="BOTTOM",
            tier=1,
            win_rate=53.2,
            win_rate_rank=3,
            pick_rate=12.0,
            strong_against=[MatchupEdge(opponent="Ashe", win_rate=54.0, delta=3.2, games=500)],
        ),
    ]

    async def _mock_all() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": []}

    async def _mock_analysis(*_args: Any, **_kwargs: Any) -> ChampionMetaStats | None:
        return None

    async def _mock_synergies(*_args: Any, **_kwargs: Any) -> list[Any]:
        return []

    opgg.get_all_roles_meta = _mock_all  # type: ignore[method-assign]
    opgg.get_champion_analysis = _mock_analysis  # type: ignore[method-assign]
    opgg.get_champion_synergies = _mock_synergies  # type: ignore[method-assign]
    mock_stage2_payload = DraftRecommendationPayload(
        turn_type="pick",
        strategic_summary="Bot lane options into Ashe and Leona.",
        team_comp_gap="Need consistent DPS.",
        recommendations=[
            ChampionRecommendation(
                rank=1, champion_name="Kai'Sa", tag="Hard Counter", confidence_score=91,
                matchup_delta=0.0, rationale="Beats Ashe.", tradeoff="Short range.",
            ),
            ChampionRecommendation(
                rank=2, champion_name="Caitlyn", tag="Blind-Safe Flex", confidence_score=85,
                matchup_delta=0.0, rationale="Even spread.", tradeoff="Mid-game dip.",
            ),
            ChampionRecommendation(
                rank=3, champion_name="Jinx", tag="Top Win Rate", confidence_score=80,
                matchup_delta=0.0, rationale="High scaling.", tradeoff="Vulnerable to Ashe.",
            ),
        ],
    )
    cfg = AppConfig()
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    router = LLMRouter(cfg, SecretStore(), enable_response_cache=False)
    router.register_provider(_MockLlmProvider(mock_stage2_payload))
    agent = DraftAdvisorAgent(dd, opgg, router)
    profile = build_demo_player_profile(dd, preferred_role="BOTTOM")

    draft = DraftState(
        source="lcu",
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="red",
        local_cell_id=3,
        local_role="BOTTOM",
        is_my_turn=True,
        turn_action_type="pick",
        my_team=[
            _slot(0, "TOP", "Ornn"),
            _slot(1, "JUNGLE", "Vi"),
            _slot(2, "MIDDLE", "Ahri"),
            _slot(3, "BOTTOM", "", is_self=True),
            _slot(4, "UTILITY", "Thresh"),
        ],
        their_team=[
            _slot(10, "TOP", "Garen", team="Enemy"),
            _slot(11, "JUNGLE", "Lee Sin", team="Enemy"),
            _slot(12, "MIDDLE", "Syndra", team="Enemy"),
            _slot(13, "BOTTOM", "Ashe", team="Enemy"),
            _slot(14, "UTILITY", "Leona", team="Enemy"),
        ],
    )
    s1 = await agent.recommend_instant(draft, profile)
    s2 = await agent.recommend_with_llm(draft, profile)
    s1_by_name = {r.champion_name: r.matchup_delta for r in s1.recommendations}
    s2_by_name = {r.champion_name: r.matchup_delta for r in s2.recommendations}
    for champ in ("Kai'Sa", "Caitlyn", "Jinx"):
        assert s1_by_name[champ] == s2_by_name[champ], f"Stage 1/2 mismatch for {champ}"
    assert s2_by_name["Jinx"] == -1.5
    assert s2_by_name["Caitlyn"] == 0.0
    assert s2_by_name["Kai'Sa"] == 3.2

    # 5C: Hard Counter gate requires matchup_delta_mean > 0 even when weighted_counter_pts >= 2.0
    hc_ctx = {
        "role": "MIDDLE",
        "opgg_min_pick_rate": 1.0,
        "enemy_champions": ["Sylas", "Lee Sin", "Jinx"],
        "ally_champions": [],
        "unavailable_champions": [],
        "lane_matchup_read": {
            "enemy_lane_opponent": "Sylas",
            "enemy_lane_status": "revealed_assigned",
        },
        "lane_meta": [
            # Direct lane +4.0 (*1.55 = +6.2), cross-role -2.1, -2.1 => weighted=+2.0, mean=-0.1
            _meta_dict(
                "Orianna",
                wr=51.0,
                pr=7.0,
                strong=[{"opponent": "Sylas", "win_rate": 54.0, "delta": 4.0}],
                weak=[
                    {"opponent": "Lee Sin", "win_rate": 47.9, "delta": -2.1},
                    {"opponent": "Jinx", "win_rate": 47.9, "delta": -2.1},
                ],
            ),
            _meta_dict("Ahri", wr=51.0, pr=7.0),
            _meta_dict("Viktor", wr=50.8, pr=6.0),
        ],
        "champion_traits": {
            "orianna": {"damage_type": "AP", "traits": ["control_mage"]},
            "ahri": {"damage_type": "AP", "traits": ["mobility"]},
            "viktor": {"damage_type": "AP", "traits": ["control_mage"]},
        },
    }
    scored = StatisticalFallbackProvider.score_pick_candidates(hc_ctx)
    ori = next(x for x in scored if x["name"] == "Orianna")
    assert ori["weighted_counter_pts"] == pytest.approx(2.0)
    assert ori["matchup_delta_mean"] == -0.1
    assert ori["tag"] != "Hard Counter"

    # Also verify _recommend_picks fallback tag promotion never assigns Hard Counter when mean <= 0
    recs = StatisticalFallbackProvider()._recommend_picks(hc_ctx).recommendations
    ori_card = next(r for r in recs if r.champion_name == "Orianna")
    assert ori_card.tag != "Hard Counter"

    await opgg.aclose()
    await router.aclose()


# ---------------------------------------------------------------------------
# 6. Synergy cache includes self.tier & offline fallback filters by target role
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_synergy_cache_scopes_by_tier_and_filters_offline_curated_roles(tmp_path: Path) -> None:
    cache = SqliteCache(tmp_path / "syn_tier.db")
    call_count = 0

    async def _mock_call(tool_name: str, arguments: dict[str, Any]) -> Any:
        nonlocal call_count
        call_count += 1
        win = 560 if call_count == 1 else 525
        return {"data": {"synergies": [{"synergy_champion_name": "Lulu", "play": 1000, "win": win}]}}

    client = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", cache=cache, tier="emerald_plus")
    client.call_tool = _mock_call  # type: ignore[method-assign]

    em_edges = await client.get_champion_synergies("Jinx", "BOTTOM", "UTILITY")
    assert next(e for e in em_edges if e.ally == "Lulu").win_rate == 56.0
    assert cache.get("opgg:syn:v3:jinx:BOTTOM:UTILITY:emerald_plus") is not None

    # Switching tier must NOT serve emerald_plus cached synergies
    client.tier = "diamond_plus"
    assert client.get_cached_champion_synergies("Jinx", "BOTTOM", "UTILITY") is None
    dia_edges = await client.get_champion_synergies("Jinx", "BOTTOM", "UTILITY")
    assert call_count == 2
    assert next(e for e in dia_edges if e.ally == "Lulu").win_rate == 52.5
    assert cache.get("opgg:syn:v3:jinx:BOTTOM:UTILITY:diamond_plus") is not None

    # Switching back to emerald_plus serves emerald_plus cache cleanly
    client.tier = "emerald_plus"
    em_cached = client.get_cached_champion_synergies("Jinx", "BOTTOM", "UTILITY")
    assert em_cached is not None
    assert next(e for e in em_cached if e.ally == "Lulu").win_rate == 56.0

    # Offline fallback must filter curated_edges by target lane role
    offline_client = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline")
    offline_client._live_fail_until = time.monotonic() + 300.0
    nilah_jg = await offline_client.get_champion_synergies("Nilah", "BOTTOM", "JUNGLE")
    jg_names = {e.ally for e in nilah_jg}
    assert not (jg_names & {"Taric", "Soraka", "Sona"})

    nilah_sup = await offline_client.get_champion_synergies("Nilah", "BOTTOM", "UTILITY")
    sup_names = {e.ally for e in nilah_sup}
    assert {"Taric", "Soraka", "Sona"}.issubset(sup_names)

    await client.aclose()
    await offline_client.aclose()
    cache.close()


# ---------------------------------------------------------------------------
# 7. _trim_board_synergies sorts by (synergy_delta, win_rate)
# ---------------------------------------------------------------------------


def test_trim_board_synergies_sorts_by_synergy_delta() -> None:
    entries = [
        # 26 neutral-delta entries with artificially high raw win_rate (54.0%)
        {"ally": f"Neutral{i}", "win_rate": 54.0, "synergy_delta": 0.2 - i * 0.01}
        for i in range(26)
    ]
    # High positive delta with modest raw WR + severe negative anti-synergy with high raw WR
    entries.append({"ally": "TopDeltaDuo", "win_rate": 51.2, "synergy_delta": 4.5})
    entries.append({"ally": "WorstAntiDuo", "win_rate": 55.0, "synergy_delta": -4.8})
    entries.append({"ally": "NullFields", "win_rate": None, "synergy_delta": None})

    trimmed = _trim_board_synergies(entries, top_n=16, bottom_n=8)
    assert len(trimmed) == 24
    assert trimmed[0]["ally"] == "TopDeltaDuo"
    assert trimmed[-1]["ally"] == "WorstAntiDuo"


# ---------------------------------------------------------------------------
# 8. _calibrate_confidence differentiation & ban off-role negative base penalty
# ---------------------------------------------------------------------------


def test_confidence_calibration_range_ban_gap_and_offrole_negative_base() -> None:
    cal = StatisticalFallbackProvider._calibrate_confidence

    # Full [58, 96] span reachable
    assert cal(250.0, mode="pick") == 96
    assert cal(-50.0, mode="pick") == 58
    assert cal(200.0, mode="ban") == 96
    assert cal(-50.0, mode="ban") == 58

    # High-score differentiation: 180 vs 179 must not tie at 93/93
    c1 = cal(180.0, mode="pick", rank=1, top_score=180.0)
    c2 = cal(179.0, mode="pick", rank=2, top_score=180.0)
    c3 = cal(178.0, mode="pick", rank=3, top_score=180.0)
    c4 = cal(177.0, mode="pick", rank=4, top_score=180.0)
    assert c1 > c2 > c3 > c4
    assert c1 == 95 and c2 == 94

    # Ban mode gap attenuation & tie-breaking
    b1 = cal(125.0, mode="ban", rank=1, top_score=125.0)
    b2 = cal(124.0, mode="ban", rank=2, top_score=125.0)
    b3 = cal(110.0, mode="ban", rank=3, top_score=125.0)
    b3_no_gap = cal(110.0, mode="ban", rank=3, top_score=None)
    assert b1 > b2 > b3
    assert b3 < b3_no_gap

    # Strict monotonicity across fine grids
    grid = [float(x) for x in range(-20, 220, 3)]
    for mode in ("pick", "ban"):
        vals = [cal(s, mode=mode) for s in grid]
        assert vals == sorted(vals)
        vals_ranked = [cal(s, mode=mode, rank=2, top_score=220.0) for s in grid]
        assert vals_ranked == sorted(vals_ranked)

    # _recommend_bans passes top_score and differentiates close top ban scores
    ban_ctx = {
        "role": "MIDDLE",
        "lane_meta": [
            _meta_dict("Syndra", wr=54.5, pr=10.0, br=22.0, tier=1, rank=1),
            _meta_dict("Ahri", wr=54.3, pr=10.0, br=21.0, tier=1, rank=2),
            _meta_dict("Orianna", wr=54.1, pr=10.0, br=20.0, tier=1, rank=3),
            _meta_dict("Viktor", wr=53.9, pr=10.0, br=19.0, tier=1, rank=4),
        ],
        "all_roles_meta": {},
        "enemy_champions": [],
        "ally_champions": [],
        "unavailable_champions": [],
    }
    ban_recs = StatisticalFallbackProvider()._recommend_bans(ban_ctx).recommendations
    assert len(ban_recs) == 4
    assert ban_recs[0].confidence_score > ban_recs[1].confidence_score

    # Off-role negative base must be penalized (base - 4.0), never rewarded via base * 0.72
    bad_stat = _meta_dict("Teemo", role="TOP", wr=46.0, pr=0.4, br=0.5, tier=5, rank=50)
    base_ctx = {
        "role": "MIDDLE",
        "opgg_min_pick_rate": 1.0,
        "lane_meta": [_meta_dict("Ahri", role="MIDDLE", wr=51.0, pr=6.0, br=4.0)],
        "all_roles_meta": {
            "TOP": [
                {
                    **bad_stat,
                    "strong_against": [{"opponent": "Garen", "win_rate": 53.0, "delta": 2.0}],
                }
            ]
        },
        "enemy_champions": [],
        "ally_champions": ["Garen"],
        "unavailable_champions": [],
    }
    off_role_res = StatisticalFallbackProvider.score_ban_candidates(base_ctx)
    same_role_res = StatisticalFallbackProvider.score_ban_candidates(
        {**base_ctx, "role": "TOP", "lane_meta": [bad_stat]}
    )
    teemo_off = next(x for x in off_role_res if x["stat"]["champion_name"] == "Teemo")
    teemo_same = next(x for x in same_role_res if x["stat"]["champion_name"] == "Teemo")
    assert teemo_off["same_role"] is False
    assert teemo_same["same_role"] is True
    assert teemo_off["score"] == pytest.approx(teemo_same["score"] - 4.0)
