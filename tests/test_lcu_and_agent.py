"""Tests for LCU session parsing, Draft Simulator turn transitions, and DraftAdvisorAgent."""

from __future__ import annotations

import pytest

from draftsage.agent.draft_agent import DraftAdvisorAgent
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.router import LLMRouter
from draftsage.services.ddragon import DataDragonService
from draftsage.services.draft_simulator import DraftSimulator
from draftsage.services.opgg_mcp import OpggMcpClient
from draftsage.services.riot_api import build_demo_player_profile


@pytest.mark.asyncio
async def test_simulator_and_agent_ban_and_pick_turns(tmp_path):
    ddragon = DataDragonService()
    sim = DraftSimulator(ddragon)
    profile = build_demo_player_profile(ddragon, preferred_role="MIDDLE")

    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    # Point OP.GG client at unreachable URL to test graceful offline snapshot fallback
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable")
    agent = DraftAdvisorAgent(ddragon, opgg, router)

    # Step 0: Mid Ban Phase -> Your Turn to Ban
    ban_state = sim.select_scenario("mid_ranked_draft", 0)
    assert ban_state.is_my_turn is True
    assert ban_state.turn_action_type == "ban"
    assert ban_state.anonymized is True
    assert all(slot.display_label in {"You", "Ally 1", "Ally 2", "Ally 3", "Ally 4"} for slot in ban_state.my_team)

    ban_rec = await agent.recommend(ban_state, profile, auto_pushed=True)
    assert ban_rec.turn_type == "ban"
    assert ban_rec.compliance_verified is True
    assert 3 <= len(ban_rec.recommendations) <= 5
    banned_names = {b.champion_name.lower() for b in (*ban_state.my_bans, *ban_state.their_bans)}
    for rec in ban_rec.recommendations:
        assert rec.champion_name.lower() not in banned_names
        assert rec.icon_url.startswith("https://ddragon.leagueoflegends.com/")

    # Step 1: Enemy drafting -> Not your turn
    wait_state = sim.next_step()
    assert wait_state.is_my_turn is False

    # Step 2: Enemy locked Sylas -> Your Turn to Pick
    pick_state = sim.next_step()
    assert pick_state.is_my_turn is True
    assert pick_state.turn_action_type == "pick"

    pick_rec = await agent.recommend(pick_state, profile, auto_pushed=True)
    assert pick_rec.turn_type == "pick"
    assert pick_rec.compliance_verified is True
    assert 3 <= len(pick_rec.recommendations) <= 5
    # Sylas is picked by enemy, so must NOT be recommended
    assert all(r.champion_name.lower() != "sylas" for r in pick_rec.recommendations)
    # Galio or Vex or Ahri should surface strongly vs Sylas
    top_names = {r.champion_name for r in pick_rec.recommendations}
    assert top_names.intersection({"Galio", "Ahri", "Vex", "Orianna"})


@pytest.mark.asyncio
async def test_opgg_prefers_win_rate_over_tier_and_keeps_all_champions():
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")
    mid_meta = await opgg.get_lane_meta("MIDDLE")

    # Verify list is strictly ordered by win_rate descending (for champions >= min_pick_rate)
    win_rates = [c.win_rate for c in mid_meta]
    assert win_rates == sorted(win_rates, reverse=True)
    # Tier-2/3 higher-WR champions must appear ahead of Tier-1 lower-WR champions
    galio_idx = next(i for i, c in enumerate(mid_meta) if c.champion_name == "Galio")
    syndra_idx = next(i for i, c in enumerate(mid_meta) if c.champion_name == "Syndra")
    zed_idx = next(i for i, c in enumerate(mid_meta) if c.champion_name == "Zed")
    assert galio_idx < syndra_idx < zed_idx
    assert mid_meta[0].win_rate_rank == 1

    # Verify live OP.GG parser does NOT truncate at 25 rows — row #35 with 54.8% WR Tier-4 becomes #1 WR
    synthetic_rows = [
        {"name": f"Tier1Champ{i}", "tier": 1, "win_rate": 49.5 + (i * 0.02), "pick_rate": 8.0, "ban_rate": 5.0}
        for i in range(34)
    ]
    synthetic_rows.append(
        {"name": "PocketHighWR", "tier": 4, "win_rate": 54.8, "pick_rate": 2.4, "ban_rate": 1.2}
    )
    merged = opgg._merge_live_lane_meta("MIDDLE", {"data": synthetic_rows})
    assert len(merged) == 35
    assert merged[0].champion_name == "PocketHighWR"
    assert merged[0].win_rate_rank == 1


@pytest.mark.asyncio
async def test_agent_considers_all_10_board_picks_and_enemy_comp_threats():
    ddragon = DataDragonService()
    sim = DraftSimulator(ddragon)
    profile = build_demo_player_profile(ddragon, preferred_role="TOP")

    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")
    agent = DraftAdvisorAgent(ddragon, opgg, router)

    # Top Lane scenario vs Jax + Viego + Yone + Kai'Sa + Rakan (Heavy AD + Heavy Dive)
    state = sim.select_scenario("top_heavy_ad", 1)
    assert "Heavy AD" in state.enemy_comp.threat_tags
    assert "Heavy Dive/Mobility" in state.enemy_comp.threat_tags

    rec = await agent.recommend(state, profile, auto_pushed=True)
    assert rec.opgg_ranking_priority == "win_rate"
    assert rec.evaluated_candidates_count >= 10
    assert len(rec.board_picks_considered["allies_locked"]) == 4
    assert len(rec.board_picks_considered["enemies_revealed"]) == 5
    assert len(rec.board_picks_considered["bans"]) == 10

    # Malphite (#1 WR + anti-AD + counters Jax/Viego/Yone + synergizes with Orianna/MF) should be #1
    assert rec.recommendations[0].champion_name == "Malphite"
    assert rec.recommendations[0].win_rate_rank == 1
    # Quality-bounded diversity: 50.0% baseline picks must NOT displace high-WR anti-AD/anti-dive picks
    assert all(r.meta_win_rate >= 51.5 for r in rec.recommendations)
    rec_names = {r.champion_name for r in rec.recommendations}
    assert len(rec_names.intersection({"Malphite", "Poppy", "Shen", "Ornn"})) >= 3

