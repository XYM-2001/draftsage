"""Comprehensive tests for full 5v5 Team Composition Intelligence across Draft & ARAM."""

from __future__ import annotations

import json
from typing import Any

import pytest

from draftsage.agent.draft_agent import DRAFT_SYSTEM_INSTRUCTION, DraftAdvisorAgent
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.base import LLMCallResult, LLMProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    ChampionRecommendation,
    DraftRecommendationPayload,
    TokenUsage,
    compact_llm_json_schema,
)
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import DraftSlot, DraftState, compute_team_comp
from draftsage.services.opgg_mcp import ChampionMetaStats, MatchupEdge, OpggMcpClient
from draftsage.services.riot_api import build_demo_player_profile


class _StubbornAllApMockLlm(LLMProvider):
    """Simulates a remote LLM that ignores team comp and stubbornly returns 4 AP bot mages."""

    provider_id = "gemini_api"
    display_name = "Stubborn All-AP Mock"

    def __init__(self) -> None:
        self.last_prompt = ""

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "ready")

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        self.last_prompt = user_prompt
        return LLMCallResult(
            payload=DraftRecommendationPayload(
                turn_type="pick",
                strategic_summary="Lane-only bot counters.",
                team_comp_gap="AP heavy.",
                recommendations=[
                    ChampionRecommendation(
                        rank=i,
                        champion_name=cname,
                        tag="Hard Counter",
                        confidence_score=92 - i,
                        meta_win_rate=54.0,
                        rationale=f"{cname} counters enemy bot.",
                        counter_notes=["Lane counter"],
                        synergy_notes=["Burst"],
                        tradeoff="Squishy.",
                    )
                    for i, cname in enumerate(["Swain", "Brand", "Seraphine", "Ziggs"], start=1)
                ],
            ),
            provider_id=self.provider_id,
            model_used="mock-stubborn",
            usage=TokenUsage(input_tokens=400, output_tokens=200, total_tokens=600),
        )


def _slot(
    cell_id: int,
    role: str,
    champ: str = "",
    *,
    is_self: bool = False,
    intent: str = "",
    team: str = "Ally",
) -> DraftSlot:
    return DraftSlot(
        cell_id=cell_id,
        display_label="You" if is_self else f"{team} {cell_id + 1}",
        assigned_role=role,
        champion_name=champ,
        intent_champion_name=intent,
        is_self=is_self,
        is_acting_now=is_self,
        action_type="pick" if is_self else "",
        locked_in=bool(champ),
    )


def _make_draft(
    ddragon: DataDragonService,
    *,
    my_role: str,
    my_allies: list[tuple[str, str]],
    enemies: list[tuple[str, str]],
    self_hover: str = "",
) -> DraftState:
    my_slots: list[DraftSlot] = []
    cid = 0
    for r, c in my_allies:
        my_slots.append(_slot(cid, r, c, team="Ally"))
        cid += 1
    my_slots.append(_slot(cid, my_role, "", is_self=True, intent=self_hover))

    their_slots: list[DraftSlot] = []
    for idx, (r, c) in enumerate(enemies):
        their_slots.append(_slot(10 + idx, r, c, team="Enemy"))

    return DraftState(
        source="lcu",
        lcu_connected=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=cid,
        local_role=my_role,
        is_my_turn=True,
        turn_action_type="pick",
        my_team=my_slots,
        their_team=their_slots,
        team_comp=compute_team_comp(my_slots, ddragon, is_enemy=False),
        enemy_comp=compute_team_comp(their_slots, ddragon, is_enemy=True),
    )


def test_ddragon_accurate_damage_and_comp_traits() -> None:
    dd = DataDragonService()
    assert dd.get_by_name("Gwen").damage_type == "AP"
    assert dd.get_by_name("Singed").damage_type == "AP"
    assert dd.get_by_name("Teemo").damage_type == "AP"
    assert dd.get_by_name("Brand").damage_type == "AP"
    assert dd.get_by_name("Swain").damage_type == "AP"
    assert dd.get_by_name("Seraphine").damage_type == "AP"
    assert dd.get_by_name("Ziggs").damage_type == "AP"
    assert dd.get_by_name("Jinx").damage_type == "AD"
    assert "immobile" in dd.get_by_name("Jinx").traits
    assert "anti_dive" in dd.get_by_name("Xayah").traits
    assert "anti_tank" in dd.get_by_name("Vayne").traits
    assert dd.get_by_name("Kai'Sa").damage_type == "MIXED"


@pytest.mark.asyncio
async def test_bot_lane_with_three_ap_allies_never_recommends_ap_even_with_self_hover_and_high_wr_ap_mages() -> None:
    """Reproduces the exact user report: 3 AP allies + Bot lane turn with high-WR AP bot mages."""
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="BOTTOM")
    cfg = AppConfig()
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    router = LLMRouter(cfg, SecretStore(), enable_response_cache=False)
    stubborn_llm = _StubbornAllApMockLlm()
    router.register_provider(stubborn_llm)

    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    # Inject realistic Bot Lane OP.GG meta where AP mages sit at the very top of WR AND counter enemy Caitlyn!
    bot_meta = [
        ChampionMetaStats(
            champion_name="Swain", role="BOTTOM", tier=1, win_rate=54.8, win_rate_rank=1, pick_rate=2.4, ban_rate=2.0,
            strong_against=[MatchupEdge(opponent="Caitlyn", win_rate=54.5, delta=4.5)],
        ),
        ChampionMetaStats(
            champion_name="Brand", role="BOTTOM", tier=1, win_rate=54.4, win_rate_rank=2, pick_rate=2.1, ban_rate=3.0,
            strong_against=[MatchupEdge(opponent="Caitlyn", win_rate=54.0, delta=4.0)],
        ),
        ChampionMetaStats(
            champion_name="Seraphine", role="BOTTOM", tier=1, win_rate=54.1, win_rate_rank=3, pick_rate=2.5, ban_rate=1.5,
            strong_against=[MatchupEdge(opponent="Caitlyn", win_rate=53.8, delta=3.8)],
        ),
        ChampionMetaStats(
            champion_name="Ziggs", role="BOTTOM", tier=1, win_rate=53.9, win_rate_rank=4, pick_rate=2.8, ban_rate=1.5,
            strong_against=[MatchupEdge(opponent="Caitlyn", win_rate=53.5, delta=3.5)],
        ),
        ChampionMetaStats(champion_name="Jinx", role="BOTTOM", tier=1, win_rate=52.1, win_rate_rank=5, pick_rate=14.0, ban_rate=6.0),
        ChampionMetaStats(champion_name="Ashe", role="BOTTOM", tier=1, win_rate=51.8, win_rate_rank=6, pick_rate=10.5, ban_rate=3.0),
        ChampionMetaStats(champion_name="Sivir", role="BOTTOM", tier=2, win_rate=51.6, win_rate_rank=7, pick_rate=6.0, ban_rate=1.5),
        ChampionMetaStats(champion_name="Xayah", role="BOTTOM", tier=2, win_rate=51.3, win_rate_rank=8, pick_rate=7.0, ban_rate=2.0),
        ChampionMetaStats(champion_name="Kai'Sa", role="BOTTOM", tier=1, win_rate=51.0, win_rate_rank=9, pick_rate=18.0, ban_rate=8.0),
        ChampionMetaStats(champion_name="Caitlyn", role="BOTTOM", tier=1, win_rate=51.2, win_rate_rank=10, pick_rate=15.0, ban_rate=12.0),
    ]

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    # Even with self hovering Jinx (AD), the OTHER 4 allies have 3 pure AP (Mordekaiser, Lillia, Ahri) + Thresh!
    draft = _make_draft(
        dd,
        my_role="BOTTOM",
        my_allies=[
            ("TOP", "Mordekaiser"),
            ("JUNGLE", "Lillia"),
            ("MIDDLE", "Ahri"),
            ("UTILITY", "Thresh"),
        ],
        enemies=[("BOTTOM", "Caitlyn"), ("UTILITY", "Lux")],
        self_hover="Jinx",
    )

    # Stage 1: Instant Non-LLM recommendation MUST NOT pick any AP champions!
    instant = await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    assert len(instant.recommendations) == 4
    instant_dmgs = [dd.get_by_name(r.champion_name).damage_type for r in instant.recommendations]
    assert "AP" not in instant_dmgs, f"3-AP team got AP recommendations: {[(r.champion_name, dd.get_by_name(r.champion_name).damage_type) for r in instant.recommendations]}"
    assert instant_dmgs[0] == "AD", f"Expected pure AD rank #1 for 3-AP Bot team, got {instant.recommendations[0].champion_name}"

    # Stage 2: LLM prompt sees comp.ap=3, comp.need='AD(critical)', candidate 'd' & 't', AND post-check blocks stubborn all-AP LLM!
    ai_rec = await agent.recommend_with_llm(draft, profile)
    prompt_obj = json.loads(stubborn_llm.last_prompt)
    assert prompt_obj["board"]["comp"]["ap"] == 3
    assert prompt_obj["board"]["comp"]["ad"] == 0
    assert "AD" in prompt_obj["board"]["comp"]["need"]
    assert all("d" in c for c in prompt_obj["cands"])
    assert len(DRAFT_SYSTEM_INSTRUCTION) + len(stubborn_llm.last_prompt) + len(json.dumps(compact_llm_json_schema(), separators=(",", ":"))) < 5000

    ai_dmgs = [dd.get_by_name(r.champion_name).damage_type for r in ai_rec.recommendations]
    assert "AP" not in ai_dmgs, f"Stubborn all-AP LLM slipped past comp guard: {[r.champion_name for r in ai_rec.recommendations]}"
    assert len(ai_rec.recommendations) == 4
    await opgg.aclose()
    await router.aclose()


@pytest.mark.asyncio
async def test_bot_lane_with_three_ad_allies_elevates_ap_and_mixed_carries() -> None:
    """When Top/Jgl/Mid are all pure AD (Aatrox + Lee Sin + Zed), AP/Mixed bot carries shine!"""
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="BOTTOM")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    bot_meta = [
        ChampionMetaStats(champion_name="Jinx", role="BOTTOM", tier=1, win_rate=52.0, win_rate_rank=1, pick_rate=14.0),
        ChampionMetaStats(champion_name="Caitlyn", role="BOTTOM", tier=1, win_rate=51.8, win_rate_rank=2, pick_rate=12.0),
        ChampionMetaStats(champion_name="Ziggs", role="BOTTOM", tier=2, win_rate=51.7, win_rate_rank=3, pick_rate=2.5),
        ChampionMetaStats(champion_name="Seraphine", role="BOTTOM", tier=2, win_rate=51.6, win_rate_rank=4, pick_rate=2.2),
        ChampionMetaStats(champion_name="Kai'Sa", role="BOTTOM", tier=1, win_rate=51.2, win_rate_rank=5, pick_rate=18.0),
        ChampionMetaStats(champion_name="Kog'Maw", role="BOTTOM", tier=2, win_rate=51.3, win_rate_rank=6, pick_rate=3.0),
    ]

    async def _mock_role_meta(role: str, include_low_pick_rate: bool = False) -> list[ChampionMetaStats]:
        return bot_meta if role.upper() == "BOTTOM" else []

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": []}

    opgg.get_role_meta = _mock_role_meta  # type: ignore[method-assign]
    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    draft = _make_draft(
        dd,
        my_role="BOTTOM",
        my_allies=[("TOP", "Aatrox"), ("JUNGLE", "Lee Sin"), ("MIDDLE", "Zed"), ("UTILITY", "Thresh")],
        enemies=[("TOP", "Malphite"), ("JUNGLE", "Sejuani")],
    )
    rec = await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    top2_dmgs = [dd.get_by_name(r.champion_name).damage_type for r in rec.recommendations[:2]]
    assert all(d in {"AP", "MIXED"} for d in top2_dmgs), f"Expected AP/MIXED Bot carries into 3-AD team + Malphite/Sejuani, got {[(r.champion_name, dd.get_by_name(r.champion_name).damage_type) for r in rec.recommendations]}"
    await opgg.aclose()
    await router.aclose()


@pytest.mark.asyncio
async def test_zero_frontline_top_lane_prioritizes_tanks_and_engage_over_squishy_carries() -> None:
    """When Jgl/Mid/Bot/Sup have 0 tanks and 0 engage, Top lane prioritizes frontline engage tanks."""
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="TOP")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    top_meta = [
        ChampionMetaStats(champion_name="Quinn", role="TOP", tier=1, win_rate=52.8, win_rate_rank=1, pick_rate=2.5),
        ChampionMetaStats(champion_name="Teemo", role="TOP", tier=1, win_rate=52.5, win_rate_rank=2, pick_rate=3.0),
        ChampionMetaStats(champion_name="Jayce", role="TOP", tier=2, win_rate=51.8, win_rate_rank=3, pick_rate=4.5),
        ChampionMetaStats(champion_name="Ornn", role="TOP", tier=1, win_rate=51.4, win_rate_rank=4, pick_rate=5.0),
        ChampionMetaStats(champion_name="Malphite", role="TOP", tier=1, win_rate=51.6, win_rate_rank=5, pick_rate=6.0),
        ChampionMetaStats(champion_name="Sion", role="TOP", tier=2, win_rate=51.1, win_rate_rank=6, pick_rate=4.0),
    ]

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": top_meta, "JUNGLE": [], "MIDDLE": [], "BOTTOM": [], "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    draft = _make_draft(
        dd,
        my_role="TOP",
        my_allies=[("JUNGLE", "Kindred"), ("MIDDLE", "Viktor"), ("BOTTOM", "Jinx"), ("UTILITY", "Soraka")],
        enemies=[("TOP", "Camille"), ("JUNGLE", "Lee Sin"), ("MIDDLE", "Zed")],
    )
    rec = await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    top_names = [r.champion_name for r in rec.recommendations[:2]]
    assert any(n in {"Ornn", "Malphite", "Sion"} for n in top_names), f"Expected frontline tank top pick, got {top_names}"
    assert rec.recommendations[0].champion_name in {"Ornn", "Malphite", "Sion"}
    await opgg.aclose()
    await router.aclose()


@pytest.mark.asyncio
async def test_dive_and_assassins_with_zero_peel_prefers_self_peeling_adc_over_immobile_hypercarry() -> None:
    """Into Zed + Kha'Zix + Camille with 0 allied peel/tanks, Xayah/Ezreal/Sivir beat immobile Jinx/Kog'Maw."""
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="BOTTOM")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    bot_meta = [
        ChampionMetaStats(champion_name="Jinx", role="BOTTOM", tier=1, win_rate=52.2, win_rate_rank=1, pick_rate=14.0),
        ChampionMetaStats(champion_name="Kog'Maw", role="BOTTOM", tier=1, win_rate=52.1, win_rate_rank=2, pick_rate=3.0),
        ChampionMetaStats(champion_name="Xayah", role="BOTTOM", tier=2, win_rate=51.4, win_rate_rank=3, pick_rate=7.5),
        ChampionMetaStats(champion_name="Ezreal", role="BOTTOM", tier=2, win_rate=51.2, win_rate_rank=4, pick_rate=16.0),
        ChampionMetaStats(champion_name="Sivir", role="BOTTOM", tier=2, win_rate=51.3, win_rate_rank=5, pick_rate=5.5),
        ChampionMetaStats(champion_name="Tristana", role="BOTTOM", tier=2, win_rate=51.2, win_rate_rank=6, pick_rate=6.0),
    ]

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    draft = _make_draft(
        dd,
        my_role="BOTTOM",
        my_allies=[("TOP", "Jayce"), ("JUNGLE", "Nidalee"), ("MIDDLE", "Xerath"), ("UTILITY", "Lux")],
        enemies=[("TOP", "Camille"), ("JUNGLE", "Kha'Zix"), ("MIDDLE", "Zed")],
    )
    rec = await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    assert rec.recommendations[0].champion_name in {"Xayah", "Ezreal", "Sivir", "Tristana"}, (
        f"Expected self-peeling ADC rank #1 vs heavy dive + 0 peel, got {rec.recommendations[0].champion_name}"
    )
    await opgg.aclose()
    await router.aclose()


@pytest.mark.asyncio
async def test_enemy_multi_tank_boosts_tank_shredders_over_jhin() -> None:
    """Against Ornn + Sejuani + Leona, anti-tank ADCs (Vayne/Kog'Maw/Varus/Kai'Sa) crush Jhin."""
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="BOTTOM")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    bot_meta = [
        ChampionMetaStats(champion_name="Jhin", role="BOTTOM", tier=1, win_rate=52.3, win_rate_rank=1, pick_rate=16.0),
        ChampionMetaStats(champion_name="Vayne", role="BOTTOM", tier=2, win_rate=51.5, win_rate_rank=2, pick_rate=7.0),
        ChampionMetaStats(champion_name="Kog'Maw", role="BOTTOM", tier=2, win_rate=51.6, win_rate_rank=3, pick_rate=3.0),
        ChampionMetaStats(champion_name="Kai'Sa", role="BOTTOM", tier=1, win_rate=51.2, win_rate_rank=4, pick_rate=18.0),
        ChampionMetaStats(champion_name="Caitlyn", role="BOTTOM", tier=2, win_rate=51.1, win_rate_rank=5, pick_rate=12.0),
    ]

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    draft = _make_draft(
        dd,
        my_role="BOTTOM",
        my_allies=[("TOP", "Aatrox"), ("JUNGLE", "Lillia"), ("MIDDLE", "Orianna"), ("UTILITY", "Lulu")],
        enemies=[("TOP", "Ornn"), ("JUNGLE", "Sejuani"), ("UTILITY", "Leona")],
    )
    rec = await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    assert rec.recommendations[0].champion_name in {"Vayne", "Kog'Maw", "Kai'Sa"}
    assert rec.recommendations[0].champion_name != "Jhin"
    await opgg.aclose()
    await router.aclose()


@pytest.mark.asyncio
async def test_mid_lane_with_three_ad_allies_never_recommends_fourth_ad() -> None:
    """When Top/Jgl/Bot are all AD (Darius, Vi, Jinx), Mid lane never stacks a 4th AD champion."""
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="MIDDLE")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    mid_meta = [
        ChampionMetaStats(champion_name="Zed", role="MIDDLE", tier=1, win_rate=53.5, win_rate_rank=1, pick_rate=9.0),
        ChampionMetaStats(champion_name="Talon", role="MIDDLE", tier=1, win_rate=53.2, win_rate_rank=2, pick_rate=5.0),
        ChampionMetaStats(champion_name="Naafiri", role="MIDDLE", tier=1, win_rate=53.0, win_rate_rank=3, pick_rate=4.0),
        ChampionMetaStats(champion_name="Ahri", role="MIDDLE", tier=1, win_rate=51.8, win_rate_rank=4, pick_rate=11.0),
        ChampionMetaStats(champion_name="Orianna", role="MIDDLE", tier=1, win_rate=51.5, win_rate_rank=5, pick_rate=7.0),
        ChampionMetaStats(champion_name="Viktor", role="MIDDLE", tier=2, win_rate=51.3, win_rate_rank=6, pick_rate=6.0),
        ChampionMetaStats(champion_name="Syndra", role="MIDDLE", tier=2, win_rate=51.1, win_rate_rank=7, pick_rate=7.0),
    ]

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": mid_meta, "BOTTOM": [], "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    draft = _make_draft(
        dd,
        my_role="MIDDLE",
        my_allies=[("TOP", "Darius"), ("JUNGLE", "Vi"), ("BOTTOM", "Jinx"), ("UTILITY", "Thresh")],
        enemies=[("TOP", "Malphite"), ("MIDDLE", "Lux")],
    )
    rec = await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    dmgs = [dd.get_by_name(r.champion_name).damage_type for r in rec.recommendations]
    assert "AD" not in dmgs, f"3-AD team got AD mid pick: {[(r.champion_name, dd.get_by_name(r.champion_name).damage_type) for r in rec.recommendations]}"
    await opgg.aclose()
    await router.aclose()


@pytest.mark.asyncio
async def test_allied_yasuo_and_no_engage_boosts_knockup_engage_support() -> None:
    """When allied Mid is Yasuo and team has 0 engage/frontline, knockup engage supports rise to #1."""
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="UTILITY")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    sup_meta = [
        ChampionMetaStats(champion_name="Soraka", role="UTILITY", tier=1, win_rate=52.3, win_rate_rank=1, pick_rate=5.0),
        ChampionMetaStats(champion_name="Sona", role="UTILITY", tier=1, win_rate=52.2, win_rate_rank=2, pick_rate=4.0),
        ChampionMetaStats(champion_name="Nautilus", role="UTILITY", tier=1, win_rate=51.4, win_rate_rank=3, pick_rate=11.0),
        ChampionMetaStats(champion_name="Alistar", role="UTILITY", tier=2, win_rate=51.3, win_rate_rank=4, pick_rate=5.0),
        ChampionMetaStats(champion_name="Rell", role="UTILITY", tier=2, win_rate=51.2, win_rate_rank=5, pick_rate=4.5),
    ]

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": [], "UTILITY": sup_meta}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    draft = _make_draft(
        dd,
        my_role="UTILITY",
        my_allies=[("TOP", "Teemo"), ("JUNGLE", "Nidalee"), ("MIDDLE", "Yasuo"), ("BOTTOM", "Caitlyn")],
        enemies=[("MIDDLE", "Xerath"), ("BOTTOM", "Ezreal")],
    )
    rec = await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    assert rec.recommendations[0].champion_name in {"Nautilus", "Alistar", "Rell"}
    await opgg.aclose()
    await router.aclose()
