"""Regression tests for v0.4.8 sanity fixes and UX intelligence upgrades."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from draftsage.agent.draft_agent import DraftAdvisorAgent
from draftsage.api.app import AppStateContainer, create_app
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.base import LLMCallResult
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    ChampionRecommendation,
    DraftRecommendationPayload,
    DraftRecommendationResponse,
)
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import (
    BanEntry,
    DraftSlot,
    DraftState,
    TeamCompSummary,
)
from draftsage.services.opgg_mcp import OpggMcpClient
from draftsage.services.riot_api import PlayerProfile


def _make_agent(tmp_path) -> DraftAdvisorAgent:
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline-test"
    cache = SqliteCache(tmp_path / "v048_test.db")
    ddragon = DataDragonService(cache=cache)
    opgg = OpggMcpClient(
        mcp_url=cfg.opgg.mcp_url,
        cache=cache,
        ranking_priority="win_rate",
        min_pick_rate=1.0,
    )
    router = LLMRouter(cfg, SecretStore())
    return DraftAdvisorAgent(ddragon=ddragon, opgg=opgg, router=router)


def _make_3ap_bot_draft(local_hovered_champ: str = "", local_locked: bool = False) -> DraftState:
    my_team = [
        DraftSlot(cell_id=0, display_label="Ally 1", assigned_role="TOP", champion_name="Rumble", locked_in=True),
        DraftSlot(cell_id=1, display_label="Ally 2", assigned_role="JUNGLE", champion_name="Evelynn", locked_in=True),
        DraftSlot(cell_id=2, display_label="Ally 3", assigned_role="MIDDLE", champion_name="Ahri", locked_in=True),
        DraftSlot(
            cell_id=3,
            display_label="You",
            is_self=True,
            assigned_role="BOTTOM",
            champion_name=local_hovered_champ,
            locked_in=local_locked,
            is_acting_now=not local_locked,
            action_type="pick" if not local_locked else "",
        ),
        DraftSlot(cell_id=4, display_label="Ally 5", assigned_role="UTILITY", champion_name="Thresh", locked_in=True),
    ]
    their_team = [
        DraftSlot(cell_id=5, display_label="Enemy 1", assigned_role="TOP", champion_name="Sion", locked_in=True),
        DraftSlot(cell_id=6, display_label="Enemy 2", assigned_role="JUNGLE", champion_name="Sejuani", locked_in=True),
        DraftSlot(cell_id=7, display_label="Enemy 3", assigned_role="BOTTOM", champion_name="Caitlyn", locked_in=True),
        DraftSlot(cell_id=8, display_label="Enemy 4", assigned_role="UTILITY", champion_name="Lux", locked_in=True),
        DraftSlot(cell_id=9, display_label="Enemy 5", assigned_role="MIDDLE", champion_name="", locked_in=False),
    ]
    return DraftState(
        in_champ_select=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=3,
        local_role="BOTTOM",
        is_my_turn=True,
        turn_action_type="pick",
        turn_action_id=77,
        my_team=my_team,
        their_team=their_team,
        my_bans=[BanEntry(champion_name="Draven")],
        their_bans=[BanEntry(champion_name="Blitzcrank")],
        team_comp=TeamCompSummary(
            ap_count=3,
            ad_count=0,
            needed_damage_type="AD",
            damage_skew_severity="critical",
            gap_summary="CRITICAL: 3 AP locked — MUST pick AD!",
        ),
    )


@pytest.mark.asyncio
async def test_damage_type_and_signal_badges_hydrated_on_stage1_and_stage2(tmp_path):
    """Both Stage 1 instant and Stage 2 LLM recommendations must carry damage_type + 5-pillar signal_badges."""
    agent = _make_agent(tmp_path)
    draft = _make_3ap_bot_draft()
    profile = PlayerProfile(
        riot_id="TestPlayer#NA1",
        game_name="TestPlayer",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="test-puuid-v048",
        primary_role="BOTTOM",
    )

    # Stage 1: Instant non-LLM engine
    stage1 = await agent.recommend_non_llm(draft=draft, profile=profile, refining_with_ai=True)
    assert len(stage1.recommendations) >= 3
    assert stage1.team_comp_gap
    assert "AD" in stage1.team_comp_gap.upper()
    for rec in stage1.recommendations:
        assert rec.damage_type in {"AD", "AP", "MIXED", "UTILITY"}
    # Top pick on a 3-AP team must be AD and surface deterministic signal badges
    top_rec = stage1.recommendations[0]
    assert top_rec.damage_type == "AD"
    assert any("AD Balance" in b for b in top_rec.signal_badges)

    # Stage 2: Mock an LLM returning raw recommendations with empty damage_type & empty signal_badges
    raw_llm_payload = DraftRecommendationPayload(
        turn_type="pick",
        role="BOTTOM",
        strategic_summary="Pick an AD marksman to balance 3 AP allies and punish enemy tanks.",
        team_comp_gap="CRITICAL: Team already has 3 AP — AD marksman required.",
        recommendations=[
            ChampionRecommendation(
                rank=1,
                champion_name="Jinx",
                tag="Best Overall",
                meta_win_rate=52.1,
                confidence_score=92,
                rationale="High AD DPS scaling with Thresh peel.",
            ),
            ChampionRecommendation(
                rank=2,
                champion_name="Ashe",
                tag="Counter & Utility",
                meta_win_rate=51.4,
                confidence_score=86,
                rationale="AD poke and engage into Caitlyn/Lux.",
            ),
            ChampionRecommendation(
                rank=3,
                champion_name="Sivir",
                tag="Safe Waveclear",
                meta_win_rate=51.2,
                confidence_score=84,
                rationale="Spell Shield neutralizes Lux bind and Caitlyn traps.",
            ),
        ],
    )
    agent.router.route_recommendation = AsyncMock(  # type: ignore[method-assign]
        return_value=(
            LLMCallResult(
                payload=raw_llm_payload,
                provider_id="gemini_api",
                model_used="gemini-3-flash-preview",
            ),
            [],
        )
    )
    stage2 = await agent.recommend(draft=draft, profile=profile)
    assert stage2.provider_used == "gemini_api"
    for rec in stage2.recommendations:
        assert rec.damage_type == "AD"
        assert len(rec.signal_badges) >= 1
        assert "AD Balance" in rec.signal_badges


@pytest.mark.asyncio
async def test_mid_turn_simultaneous_pick_sanitizes_without_canceling_bg_llm(tmp_path):
    """When a teammate picks/bans our recommended champ mid-turn (auto_push=False), swap it immediately without killing bg LLM."""
    cfg = AppConfig()
    cfg.lcu.enabled = False
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline-test"
    state = AppStateContainer(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "v048_state.db",
    )
    state.ws_manager.broadcast = AsyncMock()  # type: ignore[method-assign]

    draft = _make_3ap_bot_draft()
    state.current_draft = draft
    profile = await state._ensure_profile()
    initial_rec = await state.agent.recommend_non_llm(draft=draft, profile=profile, refining_with_ai=True)
    state.latest_recommendation = initial_rec
    top_champ = initial_rec.recommendations[0].champion_name

    # Simulate an in-flight Stage 2 LLM task running concurrently
    never_done = asyncio.create_task(asyncio.sleep(30))
    state._bg_llm_task = never_done

    try:
        # Teammate simultaneously bans our #1 recommended champion while our turn is still active (auto_push=False)
        updated_draft = draft.model_copy(deep=True)
        updated_draft.my_bans.append(BanEntry(champion_name=top_champ))
        await state._handle_lcu_update(updated_draft, auto_push=False)

        assert not never_done.cancelled(), "Simultaneous ban must NOT cancel in-flight Stage 2 LLM!"
        assert state.latest_recommendation is not None
        new_names = [r.champion_name.lower() for r in state.latest_recommendation.recommendations]
        assert top_champ.lower() not in new_names
        assert len(new_names) >= 3
        assert [r.rank for r in state.latest_recommendation.recommendations] == list(range(1, len(new_names) + 1))
        # Verify WS broadcast pushed the sanitized recommendation
        push_calls = [
            c for c in state.ws_manager.broadcast.await_args_list if c.args and c.args[0] == "recommendation_pushed"
        ]
        assert len(push_calls) == 1

        # Trigger a second simultaneous ban — compliance note must not duplicate
        second_champ = state.latest_recommendation.recommendations[0].champion_name
        updated_draft_2 = updated_draft.model_copy(deep=True)
        updated_draft_2.their_bans.append(BanEntry(champion_name=second_champ))
        await state._handle_lcu_update(updated_draft_2, auto_push=False)
        notes = state.latest_recommendation.compliance_notes
        assert notes.count("Updated live after simultaneous ban/pick so all options remain 100% available.") == 1
    finally:
        never_done.cancel()
        try:
            await never_done
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_local_player_unlocked_hover_never_marked_unavailable(tmp_path):
    """Hovering a recommended champion before clicking Lock In must NOT strip it from recommendations."""
    agent = _make_agent(tmp_path)
    profile = PlayerProfile(
        riot_id="TestPlayer#NA1",
        game_name="TestPlayer",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="test-puuid-v048",
        primary_role="BOTTOM",
    )
    base_draft = _make_3ap_bot_draft()
    base_rec = await agent.recommend_non_llm(draft=base_draft, profile=profile)
    top_champ = base_rec.recommendations[0].champion_name

    # User clicks `top_champ` in the League Client during their active pick turn (locked_in=False)
    hovered_draft = _make_3ap_bot_draft(local_hovered_champ=top_champ, local_locked=False)
    sanitized = await agent.sanitize_live_unavailable(base_rec, hovered_draft, profile)
    assert sanitized.recommendations[0].champion_name == top_champ

    # Even a fresh recommendation while hovering must NOT treat own unlocked hover as unavailable
    fresh = await agent.recommend_non_llm(draft=hovered_draft, profile=profile)
    assert any(r.champion_name == top_champ for r in fresh.recommendations)

    # Contrast: if an ALLY locks that champion (is_self=False, locked_in=True), it MUST be stripped
    ally_stole_draft = _make_3ap_bot_draft()
    ally_stole_draft.my_team[0].champion_name = top_champ
    sanitized_stolen = await agent.sanitize_live_unavailable(base_rec, ally_stole_draft, profile)
    assert all(r.champion_name.lower() != top_champ.lower() for r in sanitized_stolen.recommendations)


@pytest.mark.asyncio
async def test_aram_keep_current_untouched_by_mid_turn_sanitization(tmp_path):
    """ARAM KEEP CURRENT recommendation must remain intact when _handle_lcu_update fires with auto_push=False."""
    cfg = AppConfig()
    cfg.lcu.enabled = False
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline-test"
    state = AppStateContainer(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "v048_aram.db",
    )
    state.ws_manager.broadcast = AsyncMock()  # type: ignore[method-assign]

    aram_draft = DraftState(
        in_champ_select=True,
        gameflow_phase="ChampSelect",
        game_mode="aram",
        phase="FINALIZATION",
        my_side="blue",
        local_cell_id=0,
        local_role="ARAM",
        is_my_turn=True,
        turn_action_type="pick",
        my_team=[
            DraftSlot(
                cell_id=0,
                display_label="You",
                is_self=True,
                assigned_role="ARAM",
                champion_name="Lux",
                locked_in=True,
                is_acting_now=True,
                action_type="pick",
            ),
            DraftSlot(cell_id=1, display_label="Ally 2", assigned_role="ARAM", champion_name="Sion", locked_in=True),
        ],
    )
    state.current_draft = aram_draft
    state.latest_recommendation = DraftRecommendationResponse(
        game_mode="aram",
        turn_type="pick",
        role="ARAM",
        strategic_summary="Keep Lux for poke and waveclear.",
        team_comp_gap="Squad has solid frontline with Sion; keep ranged AP poke.",
        recommendations=[
            ChampionRecommendation(
                rank=1,
                champion_name="Lux",
                tag="Keep Current",
                pool_status="current",
                meta_win_rate=53.5,
                confidence_score=90,
                rationale="Top ARAM poke mage.",
            ),
            ChampionRecommendation(
                rank=2,
                champion_name="Jinx",
                tag="Swap From Bench",
                pool_status="bench",
                meta_win_rate=54.1,
                confidence_score=86,
                rationale="High AD hypercarry DPS.",
            ),
            ChampionRecommendation(
                rank=3,
                champion_name="Seraphine",
                tag="Swap From Bench",
                pool_status="bench",
                meta_win_rate=53.0,
                confidence_score=83,
                rationale="Teamwide shields and waveclear.",
            ),
        ],
    )
    await state._handle_lcu_update(aram_draft, auto_push=False)
    assert state.latest_recommendation.recommendations[0].champion_name == "Lux"


def test_websocket_reconnect_snapshot_and_clean_disconnect(tmp_path):
    """WebSocket handshake sends draft_state + provider_status (+ active update_status) and cleans up on close."""
    cfg = AppConfig()
    cfg.lcu.enabled = False
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline-test"
    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "v048_ws.db",
        start_lcu=False,
    )
    container: AppStateContainer = app.state.container
    container.updater.status.state = "available"
    container.updater.status.latest_version = "9.9.9"

    with TestClient(app) as client:
        with client.websocket_connect("/ws/draft") as ws:
            msg1 = ws.receive_json()
            msg2 = ws.receive_json()
            msg3 = ws.receive_json()
            msg4 = ws.receive_json()
            msg5 = ws.receive_json()
            assert msg1["type"] == "draft_state"
            assert msg2["type"] == "provider_status"
            assert isinstance(msg2["payload"], list) and len(msg2["payload"]) >= 1
            assert msg3["type"] == "update_status"
            assert msg3["payload"]["state"] == "available"
            assert msg3["payload"]["latest_version"] == "9.9.9"
            assert msg4["type"] == "live_game_state"
            assert msg5["type"] == "recommendation_cleared"

            ws.send_text("ping")
            assert ws.receive_json() == {"type": "pong"}
            assert len(container.ws_manager._connections) == 1

        # After disconnect, connection must be removed cleanly (no leak)
        assert len(container.ws_manager._connections) == 0
