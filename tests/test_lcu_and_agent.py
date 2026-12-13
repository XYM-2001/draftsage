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
