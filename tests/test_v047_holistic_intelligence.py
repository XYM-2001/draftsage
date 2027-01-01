"""Comprehensive regression tests for DraftSage v0.4.7 holistic multi-factor draft intelligence.

Covers:
1. Full OP.GG /counters HTML Next.js RSC parsing + Bayesian low-sample shrinkage + baseline-relative deltas.
2. Holistic 5-pillar Bot-lane pick (3 AP allies + Nautilus vs Caitlyn + Lux) with tiny-PR cheese shrinkage.
3. Negative Bot+Sup duo anti-synergy separation (e.g. Lulu+Ezreal 46.2% warned, never praised).
4. Bidirectional Support (UTILITY) intelligence for both Ally Bot synergy and Enemy 2v2 Bot-lane counters.
5. Full-AD Bot-lane awareness (MIXED/AP elevation + true-damage anti-tank Vayne protection).
6. Stage 2 LLM prompt synthesis (`vs+`, `vs-`, `syn+`, `syn-`, `fit`, `sc`) within strict token budget (<4800 chars).
7. Honest signed `matchup_delta` hydration in `_finalize_response` for both counters and counter-traps.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from draftsage.agent.draft_agent import DRAFT_SYSTEM_INSTRUCTION, DraftAdvisorAgent
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.base import LLMCallResult, LLMProvider
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    ChampionRecommendation,
    DraftRecommendationPayload,
    TokenUsage,
    compact_llm_json_schema,
)
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import DraftSlot, DraftState, compute_team_comp
from draftsage.services.opgg_mcp import (
    ChampionMetaStats,
    MatchupEdge,
    OpggMcpClient,
    SynergyEdge,
    parse_opgg_counters_page,
)
from draftsage.services.riot_api import build_demo_player_profile


def _slot(
    cell_id: int,
    role: str,
    champ: str = "",
    *,
    is_self: bool = False,
    team: str = "Ally",
) -> DraftSlot:
    return DraftSlot(
        cell_id=cell_id,
        display_label="You" if is_self else f"{team} {cell_id + 1}",
        assigned_role=role,
        champion_name=champ,
        is_self=is_self,
        is_acting_now=is_self,
        action_type="pick" if is_self else "",
        locked_in=bool(champ),
    )


def _make_draft(
    dd: DataDragonService,
    *,
    my_role: str,
    my_allies: list[tuple[str, str]],
    enemies: list[tuple[str, str]],
) -> DraftState:
    my_slots: list[DraftSlot] = []
    cid = 0
    for r, c in my_allies:
        my_slots.append(_slot(cid, r, c, team="Ally"))
        cid += 1
    my_slots.append(_slot(cid, my_role, "", is_self=True))

    their_slots = [_slot(10 + idx, r, c, team="Enemy") for idx, (r, c) in enumerate(enemies)]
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
        team_comp=compute_team_comp(my_slots, dd, is_enemy=False),
        enemy_comp=compute_team_comp(their_slots, dd, is_enemy=True),
    )


def test_parse_opgg_counters_page_extracts_full_table_and_shrinks_low_sample() -> None:
    """OP.GG Next.js RSC /counters parser extracts strong/weak matchups and shrinks tiny-sample outliers."""
    rsc_payload = {
        "data": [
            # Strong real counter against Caitlyn (Caitlyn only wins 45.2% over 2500 games)
            {"play": 2500, "win": 1130, "win_rate": 0.452, "champion": {"name": "Sivir"}},
            # Tiny-sample off-meta outlier (only 40 games) -> must be Bayesian-shrunk below Sivir!
            {"play": 40, "win": 16, "win_rate": 0.40, "champion": {"name": "Vel'Koz"}},
            # Baseline-relative counter: Caitlyn has 53.0% baseline WR, only 50.1% vs Miss Fortune (-2.9% rel)
            {"play": 3000, "win": 1503, "win_rate": 0.501, "champion": {"name": "Miss Fortune"}},
            # Caitlyn strong against Vayne (54.6% WR over 2200 games)
            {"play": 2200, "win": 1201, "win_rate": 0.546, "champion": {"name": "Vayne"}},
            # Caitlyn strong against Ezreal (53.8% WR over 4000 games)
            {"play": 4000, "win": 2152, "win_rate": 0.538, "champion": {"name": "Ezreal"}},
        ]
    }
    escaped = json.dumps(rsc_payload).replace('"', '\\"')
    fake_html = f'<html><script>self.__next_f.push([1,"12:{escaped}"])</script></html>'

    strong, weak = parse_opgg_counters_page(fake_html, baseline_wr=53.0)
    weak_names = [e.opponent for e in weak]
    strong_names = [e.opponent for e in strong]

    assert "Sivir" in weak_names
    assert "Miss Fortune" not in weak_names  # 50.1% WR is winning, never a negative counter!
    assert "Vayne" in strong_names
    assert "Ezreal" in strong_names

    sivir_edge = next(e for e in weak if e.opponent == "Sivir")
    velkoz_edge = next((e for e in weak if e.opponent == "Vel'Koz"), None)
    assert sivir_edge.delta < -4.0
    # 40-game outlier shrinks toward 53.0% baseline (50.6% WR > 50%), so it must NOT enter weak_against!
    assert velkoz_edge is None


@pytest.mark.asyncio
async def test_bot_with_three_ap_allies_and_nautilus_vs_caitlyn_lux_balances_all_factors() -> None:
    """Real multi-factor scenario: 3 AP allies + Nautilus Sup vs Caitlyn + Lux.

    Must:
      - Never pick a 4th AP champion (Swain) or tiny-PR cheese mage (Vel'Koz 0.2% PR).
      - Avoid negative-synergy Ezreal (47.6% duo WR with Nautilus).
      - Elevate AD/MIXED picks that balance damage, synergize with Nautilus, and handle Caitlyn+Lux.
    """
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="BOTTOM")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    bot_meta = [
        ChampionMetaStats(champion_name="Vel'Koz", role="BOTTOM", tier=2, win_rate=55.5, win_rate_rank=1, pick_rate=0.2),
        ChampionMetaStats(champion_name="Swain", role="BOTTOM", tier=1, win_rate=54.6, win_rate_rank=2, pick_rate=2.2),
        ChampionMetaStats(champion_name="Miss Fortune", role="BOTTOM", tier=1, win_rate=52.2, win_rate_rank=3, pick_rate=10.5),
        ChampionMetaStats(champion_name="Sivir", role="BOTTOM", tier=1, win_rate=51.9, win_rate_rank=4, pick_rate=7.0),
        ChampionMetaStats(champion_name="Samira", role="BOTTOM", tier=2, win_rate=51.4, win_rate_rank=5, pick_rate=6.5),
        ChampionMetaStats(champion_name="Kai'Sa", role="BOTTOM", tier=1, win_rate=51.3, win_rate_rank=6, pick_rate=18.0),
        ChampionMetaStats(champion_name="Ezreal", role="BOTTOM", tier=2, win_rate=50.6, win_rate_rank=7, pick_rate=15.0),
        ChampionMetaStats(champion_name="Jinx", role="BOTTOM", tier=2, win_rate=51.0, win_rate_rank=8, pick_rate=13.0),
        ChampionMetaStats(champion_name="Caitlyn", role="BOTTOM", tier=1, win_rate=51.5, win_rate_rank=9, pick_rate=14.0),
    ]

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": []}

    async def _mock_analysis(champ: str, role: str) -> ChampionMetaStats | None:
        if champ.lower() == "caitlyn":
            return ChampionMetaStats(
                champion_name="Caitlyn",
                role="BOTTOM",
                win_rate=51.5,
                weak_against=[
                    MatchupEdge(opponent="Vel'Koz", win_rate=43.0, delta=-7.0),
                    MatchupEdge(opponent="Swain", win_rate=45.0, delta=-5.0),
                    MatchupEdge(opponent="Sivir", win_rate=46.2, delta=-3.8),
                    MatchupEdge(opponent="Miss Fortune", win_rate=47.0, delta=-3.0),
                    MatchupEdge(opponent="Samira", win_rate=47.4, delta=-2.6),
                ],
                strong_against=[
                    MatchupEdge(opponent="Ezreal", win_rate=53.5, delta=3.5),
                ],
            )
        return None

    async def _mock_synergies(champ: str, role: str, partner_role: str) -> list[SynergyEdge]:
        if champ.lower() == "nautilus":
            return [
                SynergyEdge(ally="Samira", win_rate=53.8, synergy_delta=3.8),
                SynergyEdge(ally="Kai'Sa", win_rate=53.4, synergy_delta=3.4),
                SynergyEdge(ally="Miss Fortune", win_rate=52.9, synergy_delta=2.9),
                SynergyEdge(ally="Ezreal", win_rate=47.6, synergy_delta=-2.4),
            ]
        return []

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    opgg.get_champion_analysis = _mock_analysis  # type: ignore[method-assign]
    opgg.get_champion_synergies = _mock_synergies  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    draft = _make_draft(
        dd,
        my_role="BOTTOM",
        my_allies=[
            ("TOP", "Mordekaiser"),
            ("JUNGLE", "Lillia"),
            ("MIDDLE", "Ahri"),
            ("UTILITY", "Nautilus"),
        ],
        enemies=[("BOTTOM", "Caitlyn"), ("UTILITY", "Lux")],
    )
    rec = await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    names = [r.champion_name for r in rec.recommendations]

    assert "Swain" not in names, f"4th AP Swain leaked into Bot picks: {names}"
    assert "Vel'Koz" not in names, f"0.2% PR cheese Vel'Koz leaked into Bot picks: {names}"
    assert "Ezreal" not in names[:3], f"Negative-duo countered Ezreal ranked too high: {names}"
    assert names[0] in {"Miss Fortune", "Sivir", "Samira", "Kai'Sa"}, f"Unexpected #1 pick: {names}"
    await opgg.aclose()
    await router.aclose()


def test_negative_bot_sup_synergy_is_flagged_as_warning_never_praised() -> None:
    """Negative OP.GG duo (Lulu + Ezreal 46.2% / -3.8%) is flagged in syn_neg & counter_notes, never synergy_notes."""
    dd = DataDragonService()
    context: dict[str, Any] = {
        "role": "BOTTOM",
        "opgg_ranking_priority": "win_rate",
        "opgg_min_pick_rate": 1.0,
        "unavailable_champions": [],
        "enemy_champions": ["Kai'Sa", "Nautilus"],
        "ally_champions": ["Lulu"],
        "recent_champions": [],
        "masteries": [],
        "lane_meta": [
            {"champion_name": "Ezreal", "win_rate": 51.4, "pick_rate": 16.0, "tier": 1, "win_rate_rank": 1},
            {"champion_name": "Kog'Maw", "win_rate": 51.6, "pick_rate": 3.5, "tier": 2, "win_rate_rank": 2},
            {"champion_name": "Jinx", "win_rate": 51.5, "pick_rate": 14.0, "tier": 1, "win_rate_rank": 3},
        ],
        "ally_board_synergies": {
            "Lulu": [
                {"ally": "Kog'Maw", "win_rate": 54.5, "synergy_delta": 4.5},
                {"ally": "Jinx", "win_rate": 53.6, "synergy_delta": 3.6},
                {"ally": "Ezreal", "win_rate": 46.2, "synergy_delta": -3.8},
            ]
        },
        "lane_matchup_read": {
            "is_bot_duo": True,
            "ally_lane_partner": "Lulu",
            "enemy_lane_opponent": "Kai'Sa",
            "enemy_lane_status": "revealed_assigned",
            "enemy_lane_partner": "Nautilus",
        },
        "team_comp_needs": {"picked_count": 1, "enchanter_count": 1},
        "enemy_comp_threats": {"threat_tags": []},
        "champion_traits": {
            c.lower(): {"damage_type": dd.get_by_name(c).damage_type, "traits": list(dd.get_by_name(c).traits)}
            for c in ["Ezreal", "Kog'Maw", "Jinx", "Lulu", "Kai'Sa", "Nautilus"]
        },
    }

    scored = StatisticalFallbackProvider.score_pick_candidates(context)
    by_name = {s["name"]: s for s in scored}

    assert scored[0]["name"] in {"Kog'Maw", "Jinx"}
    assert scored[-1]["name"] == "Ezreal"

    ez = by_name["Ezreal"]
    assert any("Lulu" in s for s in ez["syn_neg"])
    assert not any("Lulu" in s for s in ez["syn_pos"])
    assert not any("Lulu" in n for n in ez["synergy_notes"])
    assert any("Weak Bot+Sup duo" in n for n in ez["counter_notes"])
    assert "WEAK_DUO" in ez["fit_tags"]

    kog = by_name["Kog'Maw"]
    assert any("Lulu" in s for s in kog["syn_pos"])
    assert "BOT_DUO" in kog["fit_tags"]


@pytest.mark.asyncio
async def test_support_pick_adapts_to_ally_bot_and_enemy_2v2_matchup() -> None:
    """UTILITY recommendations adapt bidirectionally to Ally Bot AND Enemy 2v2 Bot+Sup matchup."""
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="UTILITY")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    sup_meta = [
        ChampionMetaStats(champion_name="Nautilus", role="UTILITY", tier=1, win_rate=51.4, win_rate_rank=1, pick_rate=11.0),
        ChampionMetaStats(champion_name="Rell", role="UTILITY", tier=1, win_rate=51.5, win_rate_rank=2, pick_rate=5.0),
        ChampionMetaStats(champion_name="Braum", role="UTILITY", tier=1, win_rate=51.5, win_rate_rank=3, pick_rate=5.5),
        ChampionMetaStats(champion_name="Janna", role="UTILITY", tier=1, win_rate=51.6, win_rate_rank=4, pick_rate=6.0),
        ChampionMetaStats(champion_name="Lulu", role="UTILITY", tier=1, win_rate=51.5, win_rate_rank=5, pick_rate=9.5),
        ChampionMetaStats(champion_name="Sona", role="UTILITY", tier=2, win_rate=51.8, win_rate_rank=6, pick_rate=4.0),
    ]

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": [], "UTILITY": sup_meta}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    # Scenario A: Ally Samira vs immobile enemy Jinx + Lux poke -> Engage Support shines!
    draft_engage = _make_draft(
        dd,
        my_role="UTILITY",
        my_allies=[("TOP", "Gwen"), ("JUNGLE", "Viego"), ("MIDDLE", "Ahri"), ("BOTTOM", "Samira")],
        enemies=[("BOTTOM", "Jinx"), ("UTILITY", "Lux")],
    )
    rec_engage = await agent.recommend_non_llm(draft_engage, profile, refining_with_ai=False)
    assert rec_engage.recommendations[0].champion_name in {"Nautilus", "Rell"}, (
        f"Expected engage support for Samira vs Jinx+Lux, got {[r.champion_name for r in rec_engage.recommendations]}"
    )

    # Scenario B: Ally Jinx vs enemy Samira + Nautilus all-in (with ally frontline already covered) -> Peel/Warden shines!
    draft_peel = _make_draft(
        dd,
        my_role="UTILITY",
        my_allies=[("TOP", "Ornn"), ("JUNGLE", "Sejuani"), ("MIDDLE", "Orianna"), ("BOTTOM", "Jinx")],
        enemies=[("BOTTOM", "Samira"), ("UTILITY", "Nautilus")],
    )
    rec_peel = await agent.recommend_non_llm(draft_peel, profile, refining_with_ai=False)
    assert rec_peel.recommendations[0].champion_name in {"Braum", "Janna", "Lulu"}, (
        f"Expected peel/disengage support for Jinx vs Samira+Nautilus, got {[r.champion_name for r in rec_peel.recommendations]}"
    )

    await opgg.aclose()
    await router.aclose()


@pytest.mark.asyncio
async def test_bot_with_three_ad_allies_elevates_mixed_ap_and_respects_true_damage_vayne() -> None:
    """Into 3 AD allies + enemy Malphite/Ornn tanks, MIXED/AP + true-damage Vayne crush Jhin/Caitlyn."""
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="BOTTOM")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    bot_meta = [
        ChampionMetaStats(champion_name="Jhin", role="BOTTOM", tier=1, win_rate=52.4, win_rate_rank=1, pick_rate=16.0),
        ChampionMetaStats(champion_name="Caitlyn", role="BOTTOM", tier=1, win_rate=52.2, win_rate_rank=2, pick_rate=14.0),
        ChampionMetaStats(champion_name="Kog'Maw", role="BOTTOM", tier=2, win_rate=51.5, win_rate_rank=3, pick_rate=3.0),
        ChampionMetaStats(champion_name="Vayne", role="BOTTOM", tier=2, win_rate=51.4, win_rate_rank=4, pick_rate=7.0),
        ChampionMetaStats(champion_name="Kai'Sa", role="BOTTOM", tier=1, win_rate=51.2, win_rate_rank=5, pick_rate=18.0),
        ChampionMetaStats(champion_name="Ziggs", role="BOTTOM", tier=2, win_rate=51.6, win_rate_rank=6, pick_rate=2.5),
    ]

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    draft = _make_draft(
        dd,
        my_role="BOTTOM",
        my_allies=[("TOP", "Aatrox"), ("JUNGLE", "Vi"), ("MIDDLE", "Zed"), ("UTILITY", "Lulu")],
        enemies=[("TOP", "Malphite"), ("JUNGLE", "Ornn")],
    )
    rec = await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    top3 = [r.champion_name for r in rec.recommendations[:3]]
    assert "Jhin" not in top3
    assert "Caitlyn" not in top3
    assert rec.recommendations[0].champion_name in {"Kog'Maw", "Vayne", "Kai'Sa", "Ziggs"}

    await opgg.aclose()
    await router.aclose()


@pytest.mark.asyncio
async def test_stage2_llm_prompt_synthesizes_per_candidate_signals_under_token_budget() -> None:
    """Stage 2 LLM prompt directly attaches vs+, vs-, syn+, syn-, fit, and sc onto candidates under 4800 chars."""
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="BOTTOM")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    # 15 Bot candidates so shortlisting must pick the sharpest 11
    bot_names = [
        ("Jinx", 52.1, 14.0), ("Sivir", 51.9, 7.0), ("Miss Fortune", 51.8, 10.0),
        ("Kai'Sa", 51.5, 18.0), ("Samira", 51.4, 6.5), ("Vayne", 51.3, 7.0),
        ("Kog'Maw", 51.2, 3.0), ("Xayah", 51.1, 7.0), ("Ezreal", 50.8, 16.0),
        ("Ashe", 51.0, 9.0), ("Lucian", 50.5, 8.0), ("Draven", 50.9, 4.5),
        ("Tristana", 50.7, 5.0), ("Jhin", 51.6, 15.0), ("Varus", 50.4, 6.0),
    ]
    bot_meta = [
        ChampionMetaStats(champion_name=n, role="BOTTOM", tier=1, win_rate=wr, win_rate_rank=i, pick_rate=pr)
        for i, (n, wr, pr) in enumerate(bot_names, start=1)
    ]

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": []}

    async def _mock_analysis(champ: str, role: str) -> ChampionMetaStats | None:
        if champ.lower() == "caitlyn":
            return ChampionMetaStats(
                champion_name="Caitlyn",
                role="BOTTOM",
                win_rate=51.5,
                weak_against=[
                    MatchupEdge(opponent="Sivir", win_rate=46.0, delta=-4.0),
                    MatchupEdge(opponent="Miss Fortune", win_rate=47.0, delta=-3.0),
                ],
                strong_against=[
                    MatchupEdge(opponent="Vayne", win_rate=54.5, delta=4.5),
                    MatchupEdge(opponent="Ezreal", win_rate=53.5, delta=3.5),
                ],
            )
        return None

    async def _mock_synergies(champ: str, role: str, partner_role: str) -> list[SynergyEdge]:
        if champ.lower() == "nautilus":
            return [
                SynergyEdge(ally="Samira", win_rate=54.0, synergy_delta=4.0),
                SynergyEdge(ally="Miss Fortune", win_rate=53.2, synergy_delta=3.2),
                SynergyEdge(ally="Ezreal", win_rate=47.5, synergy_delta=-2.5),
            ]
        return []

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    opgg.get_champion_analysis = _mock_analysis  # type: ignore[method-assign]
    opgg.get_champion_synergies = _mock_synergies  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    draft = _make_draft(
        dd,
        my_role="BOTTOM",
        my_allies=[("TOP", "Mordekaiser"), ("JUNGLE", "Lillia"), ("MIDDLE", "Ahri"), ("UTILITY", "Nautilus")],
        enemies=[("BOTTOM", "Caitlyn"), ("UTILITY", "Lux"), ("TOP", "Ornn")],
    )
    prep = await agent._prepare_context(draft, profile, enrich_live_matchups=True)
    user_prompt = agent._build_user_prompt(prep["context"], profile)
    prompt_obj = json.loads(user_prompt)

    cands = prompt_obj["cands"]
    assert len(cands) == 9
    assert all("sc" in c and "d" in c and "wr" in c for c in cands)

    by_c = {c["c"]: c for c in cands}
    assert "Miss Fortune" in by_c
    assert any("Caitlyn" in x for x in by_c["Miss Fortune"].get("vs+", []))
    assert any("Nautilus" in x for x in by_c["Miss Fortune"].get("syn+", []))
    assert "FIX_AD" in by_c["Miss Fortune"].get("fit", [])
    assert "BOT_DUO" in by_c["Miss Fortune"].get("fit", [])

    if "Vayne" in by_c:
        assert any("Caitlyn" in x for x in by_c["Vayne"].get("vs-", []))

    # Prompt + system + schema must stay lean and fast (< 4800 chars)
    total_chars = (
        len(DRAFT_SYSTEM_INSTRUCTION)
        + len(user_prompt)
        + len(json.dumps(compact_llm_json_schema(), separators=(",", ":")))
    )
    assert total_chars < 4800, f"Prompt exceeded 4800 char fast-token budget: {total_chars} chars"

    await opgg.aclose()
    await router.aclose()


class _ZeroDeltaMockLlm(LLMProvider):
    """Simulates a remote LLM that leaves matchup_delta=0.0 so _finalize_response must hydrate it honestly."""

    provider_id = "gemini_api"
    display_name = "Zero Delta Mock"

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "ready")

    async def generate_recommendations(
        self, system_instruction: str, user_prompt: str, context: dict[str, Any]
    ) -> LLMCallResult:
        return LLMCallResult(
            payload=DraftRecommendationPayload(
                turn_type="pick",
                strategic_summary="Balanced bot options.",
                team_comp_gap="Need AD carry.",
                recommendations=[
                    ChampionRecommendation(
                        rank=1, champion_name="Sivir", tag="Hard Counter", confidence_score=90,
                        meta_win_rate=51.8, matchup_delta=0.0, rationale="Counters Caitlyn.",
                        counter_notes=["Beats Caitlyn"], synergy_notes=["Team speed"], tradeoff="Short range.",
                    ),
                    ChampionRecommendation(
                        rank=2, champion_name="Vayne", tag="Blind-Safe Flex", confidence_score=80,
                        meta_win_rate=51.2, matchup_delta=0.0, rationale="Scales late.",
                        counter_notes=["Weak early vs Caitlyn"], synergy_notes=["Shreds tanks"], tradeoff="Short range.",
                    ),
                    ChampionRecommendation(
                        rank=3, champion_name="Miss Fortune", tag="Top Win Rate", confidence_score=86,
                        meta_win_rate=52.0, matchup_delta=0.0, rationale="Strong wombo.",
                        counter_notes=["Good lane"], synergy_notes=["Nautilus ult combo"], tradeoff="Immobile ult.",
                    ),
                ],
            ),
            provider_id=self.provider_id,
            model_used="mock",
            usage=TokenUsage(input_tokens=200, output_tokens=100, total_tokens=300),
        )


@pytest.mark.asyncio
async def test_finalize_response_hydrates_negative_matchup_delta_honestly() -> None:
    """_finalize_response hydrates BOTH positive (+4.0) and negative (-4.5) matchup deltas honestly."""
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="BOTTOM")
    cfg = AppConfig()
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    router = LLMRouter(cfg, SecretStore(), enable_response_cache=False)
    router.register_provider(_ZeroDeltaMockLlm())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    bot_meta = [
        ChampionMetaStats(champion_name="Sivir", role="BOTTOM", tier=1, win_rate=51.8, win_rate_rank=1, pick_rate=7.0),
        ChampionMetaStats(champion_name="Vayne", role="BOTTOM", tier=2, win_rate=51.2, win_rate_rank=2, pick_rate=7.0),
        ChampionMetaStats(champion_name="Miss Fortune", role="BOTTOM", tier=1, win_rate=52.0, win_rate_rank=3, pick_rate=10.0),
        ChampionMetaStats(champion_name="Caitlyn", role="BOTTOM", tier=1, win_rate=51.5, win_rate_rank=4, pick_rate=14.0),
    ]

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": []}

    async def _mock_analysis(champ: str, role: str) -> ChampionMetaStats | None:
        if champ.lower() == "caitlyn":
            return ChampionMetaStats(
                champion_name="Caitlyn",
                role="BOTTOM",
                win_rate=51.5,
                weak_against=[MatchupEdge(opponent="Sivir", win_rate=46.0, delta=-4.0)],
                strong_against=[MatchupEdge(opponent="Vayne", win_rate=54.5, delta=4.5)],
            )
        return None

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    opgg.get_champion_analysis = _mock_analysis  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    draft = _make_draft(
        dd,
        my_role="BOTTOM",
        my_allies=[("TOP", "Ornn"), ("JUNGLE", "Vi"), ("MIDDLE", "Ahri"), ("UTILITY", "Nautilus")],
        enemies=[("BOTTOM", "Caitlyn")],
    )
    resp = await agent.recommend_with_llm(draft, profile)
    by_name = {r.champion_name: r for r in resp.recommendations}

    assert by_name["Sivir"].matchup_delta == 4.0
    assert by_name["Vayne"].matchup_delta == -4.5

    await opgg.aclose()
    await router.aclose()
