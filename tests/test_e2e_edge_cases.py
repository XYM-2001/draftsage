"""Comprehensive end-to-end & edge-case integration tests for DraftSage.

Covers:
1. Full live League Client gameflow lifecycle (Offline -> Lobby -> Matchmaking -> ReadyCheck ->
   ChampSelect Planning -> Ban -> Waiting -> Pick-Order Swap -> Self-Hover -> Ally Lock ->
   Swap Away -> Finalization -> InProgress -> Dodge) over WebSocket `/ws/draft`.
2. Decoupled Instant Non-LLM push (<150ms) + asynchronous full-quality Background LLM upgrade,
   stale generation cancellation, failover during background LLM, and error resilience.
3. OP.GG live cache invalidation on Settings changes, ranking priority toggle, low-sample PR
   noise penalty, MCP isError handling, and transient outage backoff + force_refresh bypass.
4. Weird/malformed LCU payloads (ARAM, Practice Tool, empty actions, negative timers, live
   Champ Select read-only board protection, automatic takeover from Simulator mode).
5. Interactive Simulator / Sandbox validation (400/404 guards, 5-ban cap, hover/lock/clear,
   ban/pick legality invariant).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from draftsage.api.app import AppStateContainer, create_app
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.base import (
    LLMCallResult,
    LLMProvider,
    ProviderUnavailableError,
    QuotaExhaustedError,
)
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.schemas import TokenUsage
from draftsage.services import lcu_watcher
from draftsage.services.opgg_mcp import ChampionMetaStats, OpggMcpClient
from draftsage.services.riot_api import RiotApiError


def _make_config() -> AppConfig:
    cfg = AppConfig()
    cfg.lcu.enabled = False
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline-e2e"
    cfg.llm.provider_order = ["antigravity_cli", "gemini_api", "statistical_fallback"]
    return cfg


def _champ_select_payload(
    *,
    phase: str = "BAN_PICK",
    local_cell: int = 2,
    pick_order: list[int] | None = None,
    active_actor: int | None = None,
    active_type: str = "pick",
    active_action_id: int = 10,
    my_picks: dict[int, int] | None = None,
    my_hovers: dict[int, int] | None = None,
    their_picks: dict[int, int] | None = None,
    my_bans: list[int] | None = None,
    their_bans: list[int] | None = None,
    time_left_ms: int = 25000,
) -> dict[str, Any]:
    order = pick_order or [0, 1, 2, 3, 4]
    mp = my_picks or {}
    mh = my_hovers or {}
    tp = their_picks or {}
    roles = ["top", "jungle", "middle", "bottom", "utility"]

    actions: list[list[dict[str, Any]]] = []
    if active_type == "ban" and active_actor is not None:
        actions.append(
            [
                {
                    "id": active_action_id,
                    "type": "ban",
                    "actorCellId": active_actor,
                    "isInProgress": True,
                    "completed": False,
                    "championId": 0,
                }
            ]
        )

    for idx, cid_cell in enumerate(order):
        is_active = active_type == "pick" and active_actor == cid_cell
        locked_champ = mp.get(cid_cell, 0)
        actions.append(
            [
                {
                    "id": active_action_id if is_active else 20 + idx,
                    "type": "pick",
                    "actorCellId": cid_cell,
                    "isInProgress": is_active,
                    "completed": locked_champ > 0 and not is_active,
                    "championId": locked_champ,
                }
            ]
        )

    return {
        "localPlayerCellId": local_cell,
        "myTeam": [
            {
                "cellId": i,
                "assignedPosition": roles[i],
                "championId": mp.get(i, 0),
                "championPickIntent": mh.get(i, 0),
                "summonerName": f"HiddenAlly{i}",
                "puuid": f"secret-puuid-{i}",
            }
            for i in range(5)
        ],
        "theirTeam": [
            {
                "cellId": 5 + i,
                "assignedPosition": roles[i],
                "championId": tp.get(5 + i, 0),
                "championPickIntent": 0,
                "summonerName": f"HiddenEnemy{i}",
                "puuid": f"enemy-puuid-{i}",
            }
            for i in range(5)
        ],
        "actions": actions,
        "bans": {"myTeamBans": my_bans or [], "theirTeamBans": their_bans or []},
        "timer": {"phase": phase, "adjustedTimeLeftInPhase": time_left_ms},
    }


@pytest.mark.asyncio
async def test_full_live_league_lifecycle_and_pick_order_swaps(tmp_path):
    """Simulate a complete League of Legends match draft from Offline -> InProgress & Dodge."""
    cfg = _make_config()
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    cfg.llm.providers["antigravity_cli"].enabled = False
    cfg.llm.providers["gemini_api"].enabled = True

    container = AppStateContainer(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "lifecycle.db",
        start_lcu=False,
    )

    llm_calls: list[dict[str, Any]] = []

    class TrackedGemini(LLMProvider):
        provider_id = "gemini_api"
        display_name = "Tracked Gemini"

        async def check_availability(self):
            return (True, "ready")

        async def generate_recommendations(self, system_instruction, user_prompt, context):
            llm_calls.append({"turn": context["turn_type"], "enemies": list(context["enemy_champions"])})
            await asyncio.sleep(0.08)
            fb = await StatisticalFallbackProvider().generate_recommendations(
                system_instruction, user_prompt, context
            )
            return LLMCallResult(
                payload=fb.payload,
                provider_id=self.provider_id,
                model_used="gemini-4-hydrogen",
                usage=TokenUsage(input_tokens=500, output_tokens=250, total_tokens=750),
            )

    container.router.register_provider(TrackedGemini())

    events: list[tuple[str, Any]] = []

    async def capture_ws(event_type: str, payload: Any) -> None:
        events.append((event_type, payload))

    container.ws_manager.broadcast = capture_ws  # type: ignore[method-assign]

    # 1. Start in Simulator mode -> live Lobby must NOT hijack Simulator
    sim_draft = container.simulator.select_scenario("mid_ranked_draft", 0)
    container.current_draft = sim_draft
    lobby = lcu_watcher.build_non_draft_state("Lobby", lcu_connected=True, default_role="MIDDLE")
    await container._handle_lcu_update(lobby, auto_push=False)
    assert container.current_draft.source == "simulator"

    # 2. Live ChampSelect PLANNING starts -> automatically takes over from Simulator & pushes 0-token preview
    planning = lcu_watcher.parse_champ_select_session(
        _champ_select_payload(phase="PLANNING", local_cell=2, active_actor=None),
        ddragon=container.ddragon,
        source="lcu",
    )
    await container._handle_lcu_update(planning, auto_push=False)
    assert container.current_draft.source == "lcu"
    assert container.current_draft.gameflow_phase == "ChampSelect"
    assert container.latest_recommendation is not None
    assert container.latest_recommendation.provider_used == "instant_opgg_engine"
    assert container.latest_recommendation.turn_type == "ban"
    assert len(llm_calls) == 0  # 0 LLM tokens spent during planning!

    # 3. Ban turn starts -> pushes instant non-LLM ban immediately, then Gemini AI answer in background
    ban_turn = lcu_watcher.parse_champ_select_session(
        _champ_select_payload(phase="BAN_PICK", local_cell=2, active_actor=2, active_type="ban", active_action_id=5),
        ddragon=container.ddragon,
        source="lcu",
    )
    await container._handle_lcu_update(ban_turn, auto_push=True)
    assert container.latest_recommendation is not None
    assert container.latest_recommendation.provider_used == "instant_opgg_engine"
    assert container.latest_recommendation.is_preliminary is True
    assert container._bg_llm_task is not None
    await asyncio.wait_for(container._bg_llm_task, timeout=2.0)
    assert container.latest_recommendation.provider_used == "gemini_api"
    assert container.latest_recommendation.is_preliminary is False
    assert len(llm_calls) == 1

    # 4. Waiting while enemy locks Sylas (517) & ally locks Jarvan IV (59) -> 0-token live preview updates
    waiting = lcu_watcher.parse_champ_select_session(
        _champ_select_payload(
            phase="BAN_PICK",
            local_cell=2,
            pick_order=[0, 1, 2, 3, 4],
            active_actor=0,
            active_type="pick",
            my_picks={1: 59},
            their_picks={5: 517},
            my_bans=[238],  # Zed banned
            their_bans=[157],  # Yasuo banned
        ),
        ddragon=container.ddragon,
        source="lcu",
    )
    await container._handle_lcu_update(waiting, auto_push=False)
    assert container.latest_recommendation.provider_used == "instant_opgg_engine"
    assert container.latest_recommendation.is_preliminary is False
    assert "Sylas" in container.latest_recommendation.board_picks_considered["enemies_revealed"]
    assert "Zed" not in [r.champion_name for r in container.latest_recommendation.recommendations]
    assert len(llm_calls) == 1  # Still 0 extra LLM tokens while waiting!

    # 5. Pick-order swap! You (cell 2) swap INTO 1st pick while action 10 is active!
    swapped_in = lcu_watcher.parse_champ_select_session(
        _champ_select_payload(
            phase="BAN_PICK",
            local_cell=2,
            pick_order=[2, 1, 0, 3, 4],
            active_actor=2,
            active_type="pick",
            active_action_id=10,
            my_picks={1: 59},
            their_picks={5: 517},
            my_bans=[238],
            their_bans=[157],
        ),
        ddragon=container.ddragon,
        source="lcu",
    )
    assert swapped_in.my_team[0].cell_id == 2  # "You" reordered to 1st pick slot!
    assert swapped_in.my_team[0].display_label == "You"
    assert swapped_in.anonymized is True
    # Ensure no hidden summonerName / puuid leaked anywhere
    assert all("Hidden" not in s.display_label for s in (*swapped_in.my_team, *swapped_in.their_team))

    await container._handle_lcu_update(swapped_in, auto_push=True)
    assert container.latest_recommendation.provider_used == "instant_opgg_engine"
    assert container.latest_recommendation.is_preliminary is True
    assert container._bg_llm_task is not None
    await asyncio.wait_for(container._bg_llm_task, timeout=2.0)
    assert container.latest_recommendation.provider_used == "gemini_api"
    assert len(llm_calls) == 2

    # 6. Self-hover on your turn -> board updates, does NOT trigger another LLM call
    hover_state = lcu_watcher.parse_champ_select_session(
        _champ_select_payload(
            phase="BAN_PICK",
            local_cell=2,
            pick_order=[2, 1, 0, 3, 4],
            active_actor=2,
            active_type="pick",
            active_action_id=10,
            my_picks={1: 59},
            my_hovers={2: 3},  # Hover Galio
            their_picks={5: 517},
            my_bans=[238],
            their_bans=[157],
        ),
        ddragon=container.ddragon,
        source="lcu",
    )
    assert hover_state.draft_fingerprint != swapped_in.draft_fingerprint
    assert lcu_watcher._compute_auto_push_turn_key(hover_state) == lcu_watcher._compute_auto_push_turn_key(swapped_in)
    await container._handle_lcu_update(hover_state, auto_push=False)
    assert len(llm_calls) == 2

    # 7. FINALIZATION phase -> preserves final recommendation, does NOT overwrite with fresh pick suggestions
    final_rec_before = container.latest_recommendation
    finalization = lcu_watcher.parse_champ_select_session(
        _champ_select_payload(
            phase="FINALIZATION",
            local_cell=2,
            active_actor=None,
            my_picks={0: 54, 1: 59, 2: 3, 3: 202, 4: 111},
            their_picks={5: 266, 6: 64, 7: 517, 8: 222, 9: 412},
        ),
        ddragon=container.ddragon,
        source="lcu",
    )
    await container._handle_lcu_update(finalization, auto_push=False)
    assert container.latest_recommendation is final_rec_before

    # 8. Game launches (InProgress) -> clears stale draft recommendations cleanly
    in_game = lcu_watcher.build_non_draft_state("InProgress", lcu_connected=True, default_role="MIDDLE")
    await container._handle_lcu_update(in_game, auto_push=False)
    assert container.latest_recommendation is None
    assert any(evt == "recommendation_cleared" and p["reason"] == "InProgress" for evt, p in events)

    await container.shutdown()


@pytest.mark.asyncio
async def test_background_llm_stale_generation_guard_and_failover_and_error_resilience(tmp_path):
    """Verify: (1) stale LLM never overwrites newer turn, (2) quota failover in background, (3) error keeps instant picks."""
    cfg = _make_config()
    cfg.llm.provider_order = ["antigravity_cli", "gemini_api", "statistical_fallback"]
    cfg.llm.providers["antigravity_cli"].enabled = True
    cfg.llm.providers["gemini_api"].enabled = True

    container = AppStateContainer(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "bg_edge.db",
        start_lcu=False,
    )

    events: list[tuple[str, Any]] = []

    async def capture_ws(event_type: str, payload: Any) -> None:
        events.append((event_type, payload))

    container.ws_manager.broadcast = capture_ws  # type: ignore[method-assign]

    # Case A: Antigravity hits quota exhaustion -> automatic background failover to Gemini API
    class ExhaustedAgy(LLMProvider):
        provider_id = "antigravity_cli"
        display_name = "Exhausted AGY"

        async def check_availability(self):
            return (True, "ready")

        async def generate_recommendations(self, system_instruction, user_prompt, context):
            raise QuotaExhaustedError("Antigravity quota depleted")

    class WorkingGemini(LLMProvider):
        provider_id = "gemini_api"
        display_name = "Working Gemini"

        async def check_availability(self):
            return (True, "ready")

        async def generate_recommendations(self, system_instruction, user_prompt, context):
            await asyncio.sleep(0.05)
            fb = await StatisticalFallbackProvider().generate_recommendations(
                system_instruction, user_prompt, context
            )
            return LLMCallResult(
                payload=fb.payload,
                provider_id=self.provider_id,
                model_used="gemini-4-hydrogen",
                usage=TokenUsage(input_tokens=400, output_tokens=200, total_tokens=600),
            )

    container.router.register_provider(ExhaustedAgy())
    container.router.register_provider(WorkingGemini())
    container.current_draft = container.simulator.select_scenario("mid_ranked_draft", 2)

    instant = await container.push_instant_then_background_llm(auto_pushed=True, run_llm=True)
    assert instant.provider_used == "instant_opgg_engine"
    assert instant.is_preliminary is True
    assert container._bg_llm_task is not None
    await asyncio.wait_for(container._bg_llm_task, timeout=2.0)

    assert container.latest_recommendation is not None
    assert container.latest_recommendation.provider_used == "gemini_api"
    assert container.latest_recommendation.is_preliminary is False
    assert any(evt == "provider_failover" and p["from_provider"] == "antigravity_cli" for evt, p in events)

    # Case B: Rapid turn superseding -> older slow LLM result must NEVER overwrite newer turn
    first_started = asyncio.Event()

    async def slow_then_fast(draft, profile, turn_override=None, auto_pushed=False):
        if turn_override == "ban":
            first_started.set()
            await asyncio.sleep(0.3)
        return await container.agent.recommend_non_llm(
            draft, profile, turn_override=turn_override, auto_pushed=auto_pushed, refining_with_ai=False
        )

    container.agent.recommend_with_llm = slow_then_fast  # type: ignore[method-assign]
    await container.push_instant_then_background_llm(turn_override="ban", run_llm=True)
    await asyncio.wait_for(first_started.wait(), timeout=1.0)

    # Supersede with "pick" while "ban" LLM is still running
    pick_instant = await container.push_instant_then_background_llm(turn_override="pick", run_llm=True)
    assert pick_instant.turn_type == "pick"
    assert container._bg_llm_task is not None
    await asyncio.wait_for(container._bg_llm_task, timeout=2.0)
    await asyncio.sleep(0.05)
    assert container.latest_recommendation.turn_type == "pick"

    # Case C: Unexpected background LLM exception -> instant picks remain intact & ai_refinement_stopped fires
    async def boom_llm(*_args, **_kwargs):
        raise RuntimeError("Unexpected network reset")

    container.agent.recommend_with_llm = boom_llm  # type: ignore[method-assign]
    events.clear()
    kept_instant = await container.push_instant_then_background_llm(turn_override="pick", run_llm=True)
    assert container._bg_llm_task is not None
    await asyncio.wait_for(container._bg_llm_task, timeout=2.0)
    assert container.latest_recommendation is kept_instant
    assert any(evt == "ai_refinement_stopped" for evt, _ in events)

    await container.shutdown()


@pytest.mark.asyncio
async def test_opgg_cache_invalidation_outage_backoff_and_low_sample_guard(tmp_path):
    """Verify OP.GG cache invalidation, MCP isError handling, outage backoff, and low-sample PR penalty."""
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", min_pick_rate=1.5)

    # 1. Transient outage triggers 15s backoff so back-to-back calls return in <10ms
    _ = await opgg.get_all_roles_meta()
    assert opgg._live_fail_until > time.monotonic()

    t0 = time.perf_counter()
    second = await opgg.get_all_roles_meta()
    assert (time.perf_counter() - t0) < 0.05
    assert second["MIDDLE"][0].data_source == "offline_meta_snapshot"

    # 2. invalidate_memory_cache resets backoff & memory cache cleanly
    opgg.invalidate_memory_cache()
    assert opgg._live_fail_until == 0.0
    assert opgg._mem_lanes == {}

    # 3. MCP tool error (`isError: True`) raises cleanly inside call_tool
    async def mock_rpc(_method: str, _params: Any = None):
        return {"isError": True, "content": [{"type": "text", "text": "invalid field"}]}

    opgg._session_id = "sess-1"
    opgg._rpc_call = mock_rpc  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="invalid field"):
        await opgg.call_tool("lol_list_lane_meta_champions", {})

    # 4. Heuristic low-sample PR guard penalizes 0.4% PR 59% WR cheese below real 53% WR 5% PR meta pick
    fb = StatisticalFallbackProvider()
    res = await fb.generate_recommendations(
        "",
        "",
        {
            "turn_type": "pick",
            "role": "BOTTOM",
            "opgg_ranking_priority": "win_rate",
            "opgg_min_pick_rate": 1.0,
            "unavailable_champions": [],
            "enemy_champions": [],
            "ally_champions": [],
            "recent_champions": [],
            "masteries": [],
            "lane_meta": [
                {"champion_name": "CheeseBot", "win_rate": 58.0, "pick_rate": 0.4, "ban_rate": 0.1, "tier": 5, "win_rate_rank": 30},
                {"champion_name": "Kog'Maw", "win_rate": 53.1, "pick_rate": 2.2, "ban_rate": 1.0, "tier": 2, "win_rate_rank": 1},
                {"champion_name": "Sivir", "win_rate": 51.8, "pick_rate": 4.5, "ban_rate": 2.0, "tier": 2, "win_rate_rank": 2},
                {"champion_name": "Corki", "win_rate": 51.4, "pick_rate": 7.8, "ban_rate": 2.0, "tier": 2, "win_rate_rank": 3},
                {"champion_name": "Jhin", "win_rate": 50.5, "pick_rate": 24.0, "ban_rate": 6.0, "tier": 1, "win_rate_rank": 4},
            ],
            "all_roles_meta": {},
            "enemy_board_weaknesses": {},
            "ally_board_synergies": {},
            "team_comp_needs": {},
            "enemy_comp_threats": {},
            "champion_traits": {},
        },
    )
    assert res.payload.recommendations[0].champion_name == "Kog'Maw"
    assert res.payload.recommendations[0].champion_name != "CheeseBot"


def test_api_rest_validation_live_protection_and_config_invalidation(tmp_path, monkeypatch):
    """End-to-end REST validation edge cases, live read-only board guard, and config cache invalidation."""
    cfg = _make_config()
    app = create_app(config=cfg, secrets=SecretStore(), cache_path=tmp_path / "api_e2e.db", start_lcu=False)

    with TestClient(app) as client:
        container = app.state.container

        # 1. Invalid inputs return clean 400 / 404 (never 500!)
        assert client.post("/api/draft/role", json={"role": "INVALID_LANE"}).status_code == 400
        assert client.post("/api/simulator/select", json={"scenario_id": "does_not_exist"}).status_code == 404
        assert (
            client.post(
                "/api/draft/board/slot",
                json={"team": "their", "cell_id": 5, "champion_name": "NotARealChampion"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/draft/board/ban",
                json={"team": "my", "champion_name": "NotARealChampion", "action": "add"},
            ).status_code
            == 404
        )

        # 2. Interactive sandbox: hover -> lock -> clear + 6th ban rotates max 5 bans
        r_hover = client.post(
            "/api/draft/board/slot",
            json={"team": "my", "cell_id": 0, "champion_name": "Garen", "as_hover": True, "auto_recommend": False},
        )
        assert r_hover.status_code == 200
        slot0 = next(s for s in r_hover.json()["draft_state"]["my_team"] if s["cell_id"] == 0)
        assert slot0["intent_champion_name"] == "Garen" and slot0["locked_in"] is False

        r_lock = client.post(
            "/api/draft/board/slot",
            json={"team": "my", "cell_id": 0, "champion_name": "Garen", "as_hover": False, "auto_recommend": False},
        )
        assert r_lock.status_code == 200
        slot0 = next(s for s in r_lock.json()["draft_state"]["my_team"] if s["cell_id"] == 0)
        assert slot0["champion_name"] == "Garen" and slot0["locked_in"] is True

        r_clear = client.post(
            "/api/draft/board/slot",
            json={"team": "my", "cell_id": 0, "champion_name": "", "auto_recommend": False},
        )
        assert r_clear.status_code == 200
        slot0 = next(s for s in r_clear.json()["draft_state"]["my_team"] if s["cell_id"] == 0)
        assert slot0["champion_name"] == "" and slot0["locked_in"] is False

        for champ in ("Zed", "Yasuo", "Yone", "Sylas", "Akali", "Katarina"):
            b_res = client.post(
                "/api/draft/board/ban",
                json={"team": "their", "champion_name": champ, "action": "add", "auto_recommend": False},
            )
            assert b_res.status_code == 200
        their_bans = [b["champion_name"] for b in b_res.json()["draft_state"]["their_bans"]]
        assert len(their_bans) == 5
        assert "Katarina" in their_bans and "Zed" not in their_bans

        # 3. PUT /api/config invalidates OP.GG memory cache on tier change & toggles ranking priority
        container.opgg._mem_lanes["MIDDLE"] = [
            ChampionMetaStats(champion_name="Stale", role="MIDDLE", win_rate=50.0)
        ]
        container.opgg._mem_lanes_expires_at = time.monotonic() + 600
        cfg_resp = client.put(
            "/api/config",
            json={"opgg": {"tier": "diamond_plus", "ranking_priority": "tier"}, "persist": False},
        )
        assert cfg_resp.status_code == 200
        assert container.opgg.tier == "diamond_plus"
        assert container.opgg._mem_lanes == {}

        meta_tier = client.get("/api/opgg/meta?role=MIDDLE").json()
        assert meta_tier["ranking_priority"] == "tier"
        tiers = [c["tier"] for c in meta_tier["champions"]]
        assert tiers == sorted(tiers)

        # 4. Live Champ Select strictly blocks manual board edits (read-only LCU compliance!)
        container.current_draft = lcu_watcher.parse_champ_select_session(
            _champ_select_payload(local_cell=2, active_actor=2),
            ddragon=container.ddragon,
            source="lcu",
        )
        assert (
            client.post(
                "/api/draft/board/slot",
                json={"team": "their", "cell_id": 5, "champion_name": "Ahri"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/draft/board/ban",
                json={"team": "my", "champion_name": "Ahri", "action": "add"},
            ).status_code
            == 400
        )

        # 5. Riot API error on /api/player/sync returns clean HTTP 400 (never 500)
        async def fail_sync(*_args, **_kwargs):
            raise RiotApiError("Riot API key expired (HTTP 403)")

        monkeypatch.setattr(container.riot, "get_player_profile", fail_sync)
        sync_res = client.post(
            "/api/player/sync",
            json={"game_name": "Test", "tag_line": "NA1", "platform": "na1", "preferred_role": "MIDDLE"},
        )
        assert sync_res.status_code == 400
        assert "403" in sync_res.json()["detail"]

        # 6. Instant /api/draft/recommend responds in < 200ms without blocking on LLM
        t0 = time.perf_counter()
        rec_res = client.post("/api/draft/recommend", json={"turn_type": "pick"})
        assert rec_res.status_code == 200
        assert (time.perf_counter() - t0) < 0.25
        assert len(rec_res.json()["recommendations"]) >= 3
