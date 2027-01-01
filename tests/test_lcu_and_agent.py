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


@pytest.mark.asyncio
async def test_agent_prioritizes_counters_and_win_rate_over_mastery():
    from draftsage.agent.draft_agent import DRAFT_SYSTEM_INSTRUCTION
    from draftsage.services.riot_api import (
        ChampionMasterySummary,
        PlayerProfile,
        RecentChampionPerf,
    )

    ddragon = DataDragonService()
    sim = DraftSimulator(ddragon)
    syndra_info = ddragon.get_by_name("Syndra")
    assert syndra_info is not None

    # Extreme OTP profile: 600k mastery + 65% recent WR on Syndra, 0 mastery on Galio & Vex
    otp_profile = PlayerProfile(
        riot_id="OneTrick#NA1",
        game_name="OneTrick",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="test-otp-puuid",
        primary_role="MIDDLE",
        total_recent_games=20,
        recent_win_rate=65.0,
        masteries=[
            ChampionMasterySummary(
                champion_id=syndra_info.champion_id,
                champion_name="Syndra",
                champion_key=syndra_info.key,
                icon_url=syndra_info.icon_url,
                mastery_level=45,
                mastery_points=600_000,
            )
        ],
        recent_champions=[
            RecentChampionPerf(
                champion_id=syndra_info.champion_id,
                champion_name="Syndra",
                champion_key=syndra_info.key,
                icon_url=syndra_info.icon_url,
                games=20,
                wins=13,
                losses=7,
                win_rate=65.0,
                avg_kills=8.2,
                avg_deaths=3.5,
                avg_assists=7.0,
                kda=4.34,
                avg_cs_per_min=8.4,
                primary_role="MIDDLE",
                recent_streak="W4",
            )
        ],
        comfort_pool=["Syndra"],
        data_source="riot_api",
    )

    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")
    agent = DraftAdvisorAgent(ddragon, opgg, router)

    # Enemy locked Sylas, Lee Sin, Aatrox, Jinx, Thresh -> 0-mastery counters Galio & Vex must beat 600k-mastery Syndra
    pick_state = sim.select_scenario("mid_ranked_draft", 2)
    pick_rec = await agent.recommend(pick_state, otp_profile, auto_pushed=True)

    top_two = [r.champion_name for r in pick_rec.recommendations[:2]]
    assert set(top_two) == {"Galio", "Vex"}
    assert all(r.mastery_points == 0 for r in pick_rec.recommendations[:2])
    assert pick_rec.recommendations[0].champion_name != "Syndra"
    assert "COUNTERS, WIN RATE & COMP FIT OVER MASTERY" in DRAFT_SYSTEM_INSTRUCTION


def test_opgg_compact_parser_and_exact_win_rate_precision():
    from draftsage.services.opgg_mcp import parse_opgg_compact_response

    compact_text = (
        "class LolListLaneMetaChampions: data\n"
        "class Data: positions\n"
        "class Positions: adc\n"
        "class Adc: champion,is_rip,play,win,win_rate,pick_rate,role_rate,ban_rate,kda,tier,rank\n\n"
        "LolListLaneMetaChampions(Data(Positions(["
        'Adc("Jhin",false,7126,3598,0.5,0.24,0.98,0.06,3.03,1,2),'
        'Adc("Sivir",false,1312,680,0.52,0.04,0.98,0.02,2.42,2,9),'
        'Adc("Kog\'Maw",false,484,257,0.53,0.02,0.72,0.01,2.13,3,12),'
        'Adc("Xerath",false,120,68,0.57,0.01,0.09,0.09,3.16,2,5)'
        "])))"
    )
    parsed = parse_opgg_compact_response(compact_text)
    assert isinstance(parsed, dict)

    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate", min_pick_rate=3.0)
    merged = opgg._merge_live_lane_meta("BOTTOM", parsed)
    by_name = {c.champion_name: c for c in merged}

    # Exact (win / play) * 100 precision instead of coarse 0.50 rounded bucket
    assert by_name["Jhin"].win_rate == 50.49
    assert by_name["Sivir"].win_rate == 51.83
    assert by_name["Kog'Maw"].win_rate == 53.1
    assert by_name["Jhin"].games == 7126
    assert by_name["Jhin"].data_source == "opgg_mcp"
    # Kog'Maw (53.10%, 10.7% PR) beats Sivir (51.83%) and Jhin (50.49%) even though Jhin is Tier 1
    assert merged[0].champion_name == "Kog'Maw"
    # Xerath (120 plays / 4521 matches = 2.65% PR < 3.0% min_pick_rate) is demoted below real meta picks
    assert merged[-1].champion_name == "Xerath"


def test_opgg_champion_analysis_compact_parser():
    from draftsage.services.opgg_mcp import parse_opgg_compact_response

    compact = (
        "class LolGetChampionAnalysis: data\n"
        "class Data: summary,strong_counters,weak_counters,synergies\n"
        "class Summary: average_stats\n"
        "class AverageStats: play,win_rate,pick_rate,ban_rate,kda,tier,rank\n"
        "class StrongCounter: champion_id,champion_name,play,win,my_win_rate,counter_win_rate,win_rate\n"
        "class Synergies: support\n"
        "class Support: champion_id,champion_name,position,synergy_champion_id,synergy_champion_name,synergy_position,score_rank,score,play,win,win_rate\n\n"
        "LolGetChampionAnalysis(Data("
        "Summary(AverageStats(7240,0.5,0.24,0.06,3.01,1,1)),"
        '[StrongCounter(42,"Corki",290,164,0.57,0.43,0.57)],'
        '[StrongCounter(22,"Ashe",215,95,0.44,0.56,0.56)],'
        'Synergies([Support(202,"Jhin","ADC",12,"Alistar","SUPPORT",5,0,3172,1704,0.54)])'
        "))"
    )
    parsed = parse_opgg_compact_response(compact)
    stats = OpggMcpClient._parse_champion_analysis("Jhin", "BOTTOM", parsed["data"], fallback=None)
    assert stats.data_source == "opgg_mcp"
    assert stats.strong_against[0].opponent == "Corki"
    assert stats.strong_against[0].win_rate == 56.6
    assert stats.weak_against[0].opponent == "Ashe"
    assert stats.weak_against[0].win_rate == 44.2
    assert stats.synergies[0].ally == "Alistar"
    assert stats.synergies[0].win_rate == 53.7


@pytest.mark.asyncio
async def test_lcu_pick_order_swap_fast_detection_and_cached_connection(monkeypatch):
    from draftsage.services import lcu_watcher

    ddragon = DataDragonService()

    def _session(local_cell: int, active_actor: int, pick_order: list[int], hover_id: int = 0) -> dict:
        return {
            "localPlayerCellId": local_cell,
            "myTeam": [
                {"cellId": 0, "assignedPosition": "top", "championId": 0, "championPickIntent": hover_id if local_cell == 0 else 0},
                {"cellId": 1, "assignedPosition": "bottom", "championId": 0, "championPickIntent": hover_id if local_cell == 1 else 0},
            ],
            "theirTeam": [
                {"cellId": 5, "assignedPosition": "top", "championId": 0},
                {"cellId": 6, "assignedPosition": "bottom", "championId": 0},
            ],
            "actions": [
                [{"id": 10, "type": "pick", "actorCellId": pick_order[0], "isInProgress": active_actor == pick_order[0], "completed": False, "championId": 0}],
                [{"id": 11, "type": "pick", "actorCellId": pick_order[1], "isInProgress": active_actor == pick_order[1], "completed": False, "championId": 0}],
            ],
            "bans": {"myTeamBans": [], "theirTeamBans": []},
            "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 25000},
        }

    # Step 1: Teammate (cell 0) is picking 1st, You (cell 1) are picking 2nd -> NOT your turn
    # Step 2: Pick-order swap! You (cell 1) swap INTO 1st pick while action 10 is active -> YOUR turn!
    # Step 3: You hover Jhin (202) on your turn -> UI updates, but NO duplicate LLM auto-push spam!
    # Step 4: You swap pick order AWAY back to Teammate -> turn resets so swapping back pushes again
    sessions = [
        _session(local_cell=1, active_actor=0, pick_order=[0, 1]),
        _session(local_cell=1, active_actor=1, pick_order=[1, 0]),
        _session(local_cell=1, active_actor=1, pick_order=[1, 0], hover_id=202),
        _session(local_cell=1, active_actor=0, pick_order=[0, 1]),
        _session(local_cell=1, active_actor=1, pick_order=[1, 0]),
    ]
    poll_idx = {"i": 0}
    discover_calls = {"count": 0}

    class FakeLcuClient:
        def __init__(self, lockfile):
            self.lockfile = lockfile

        async def get(self, path: str):
            if path == "/lol-gameflow/v1/gameflow-phase":
                return "ChampSelect"
            if path == "/lol-champ-select/v1/session":
                return sessions[poll_idx["i"]]
            return None

        async def aclose(self):
            pass

    def fake_discover(_custom: str = ""):
        discover_calls["count"] += 1
        return lcu_watcher.LockfileInfo("LeagueClient", 1234, 29999, "secret", "https")

    monkeypatch.setattr(lcu_watcher, "discover_lockfile", fake_discover)
    monkeypatch.setattr(lcu_watcher, "discover_lockfile_candidates", lambda _custom="": [fake_discover(_custom)])
    monkeypatch.setattr(lcu_watcher, "ReadOnlyLcuClient", FakeLcuClient)

    emitted: list[tuple[bool, bool, int]] = []

    async def on_update(state, should_push: bool):
        emitted.append((state.is_my_turn, should_push, state.my_team[0].cell_id))

    watcher = lcu_watcher.LcuWatcher(ddragon=ddragon, on_draft_update=on_update, poll_interval=1.5)

    for idx in range(len(sessions)):
        poll_idx["i"] = idx
        await watcher.poll_once(emit=True)

    # Cached client reused across all 5 polls -> discover called ONLY once!
    assert discover_calls["count"] == 1
    # Adaptive fast polling during Champ Select (350ms)
    assert watcher._next_poll_delay() == 0.35

    # Verify all 5 visual transitions emitted cleanly & pick order reordered immediately:
    # 0: not my turn, cell 0 first -> should_push=False
    # 1: swapped INTO 1st pick -> cell 1 moved to slot 0, should_push=True!
    # 2: hover changed -> UI updated, should_push=False (no LLM spam!)
    # 3: swapped AWAY -> cell 0 back at slot 0, should_push=False
    # 4: swapped BACK INTO 1st pick -> should_push=True again!
    assert emitted == [
        (False, False, 0),
        (True, True, 1),
        (True, False, 1),
        (False, False, 0),
        (True, True, 1),
    ]
    await watcher.stop()


@pytest.mark.asyncio
async def test_lcu_auto_push_is_non_blocking_for_subsequent_swaps(tmp_path):
    import asyncio
    import time
    from draftsage.api.app import AppStateContainer

    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    cfg.llm.providers["antigravity_cli"].enabled = False
    cfg.llm.providers["gemini_api"].enabled = True
    secrets = SecretStore()
    secrets.set_runtime("GEMINI_API_KEY", "test-key")
    container = AppStateContainer(config=cfg, secrets=secrets, cache_path=tmp_path / "c.db", start_lcu=False)

    started = asyncio.Event()
    cancelled = {"flag": False}

    async def slow_llm(*_args, **_kwargs):
        started.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            cancelled["flag"] = True
            raise

    container.agent.recommend_with_llm = slow_llm  # type: ignore[method-assign]

    sim = DraftSimulator(container.ddragon)
    turn_draft = sim.select_scenario("mid_ranked_draft", 2).model_copy(
        update={"source": "lcu", "gameflow_phase": "ChampSelect", "is_my_turn": True}
    )

    t0 = time.perf_counter()
    await container._handle_lcu_update(turn_draft, auto_push=True)
    elapsed = time.perf_counter() - t0

    # Instant non-LLM recommendation must already be pushed in < 0.25s without waiting for slow LLM!
    assert elapsed < 0.25
    assert container.latest_recommendation is not None
    assert container.latest_recommendation.provider_used == "instant_opgg_engine"
    assert container.latest_recommendation.is_preliminary is True
    await asyncio.wait_for(started.wait(), timeout=1.0)

    # Swapping turn away cancels the obsolete background LLM cleanly and pushes instant preview
    swapped_away = turn_draft.model_copy(update={"is_my_turn": False})
    await container._handle_lcu_update(swapped_away, auto_push=False)
    await asyncio.sleep(0.05)
    assert cancelled["flag"] is True
    await container.shutdown()


@pytest.mark.asyncio
async def test_instant_non_llm_first_then_background_ai_answer_pushes_when_ready(tmp_path):
    import asyncio
    import time
    from draftsage.api.app import AppStateContainer
    from draftsage.llm.providers.base import LLMCallResult, LLMProvider
    from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
    from draftsage.llm.schemas import TokenUsage

    class SlowMockRemoteLlm(LLMProvider):
        provider_id = "gemini_api"
        display_name = "Slow Mock Gemini"

        async def check_availability(self):
            return (True, "ready")

        async def generate_recommendations(self, system_instruction, user_prompt, context):
            await asyncio.sleep(0.2)
            fb = await StatisticalFallbackProvider().generate_recommendations(
                system_instruction, user_prompt, context
            )
            return LLMCallResult(
                payload=fb.payload,
                provider_id=self.provider_id,
                model_used="gemini-4-hydrogen",
                usage=TokenUsage(input_tokens=600, output_tokens=300, total_tokens=900),
            )

    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/unreachable"
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    cfg.llm.providers["antigravity_cli"].enabled = False
    cfg.llm.providers["gemini_api"].enabled = True
    container = AppStateContainer(config=cfg, secrets=SecretStore(), cache_path=tmp_path / "c2.db", start_lcu=False)
    container.router.register_provider(SlowMockRemoteLlm())

    broadcasts: list[tuple[str, dict]] = []

    async def capture_broadcast(event_type: str, payload):
        broadcasts.append((event_type, payload))

    container.ws_manager.broadcast = capture_broadcast  # type: ignore[method-assign]

    sim = DraftSimulator(container.ddragon)
    container.current_draft = sim.select_scenario("mid_ranked_draft", 2).model_copy(
        update={"source": "lcu", "gameflow_phase": "ChampSelect", "is_my_turn": True}
    )

    t0 = time.perf_counter()
    instant = await container.push_instant_then_background_llm(auto_pushed=True, run_llm=True)
    instant_elapsed = time.perf_counter() - t0

    # 1. Non-LLM recommendation based on ALL data returns & pushes immediately (< 150ms!)
    assert instant_elapsed < 0.15
    assert instant.provider_used == "instant_opgg_engine"
    assert instant.is_preliminary is True
    assert len(instant.recommendations) >= 3
    assert any(evt == "recommendation_pushed" and p["is_preliminary"] is True for evt, p in broadcasts)

    # 2. Wait for decoupled background LLM task to finish -> AI answer pushes automatically!
    assert container._bg_llm_task is not None
    await asyncio.wait_for(container._bg_llm_task, timeout=2.0)

    assert container.latest_recommendation is not None
    assert container.latest_recommendation.provider_used == "gemini_api"
    assert container.latest_recommendation.is_preliminary is False
    pushed_events = [p for evt, p in broadcasts if evt == "recommendation_pushed"]
    assert len(pushed_events) == 2
    assert pushed_events[0]["provider_used"] == "instant_opgg_engine"
    assert pushed_events[1]["provider_used"] == "gemini_api"
    assert pushed_events[1]["is_preliminary"] is False
    await container.shutdown()





