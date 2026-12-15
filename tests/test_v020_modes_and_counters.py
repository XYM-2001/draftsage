"""Comprehensive tests for DraftSage v0.2.0:
- Summoner's Rift enemy role inference & unrevealed lane opponent prediction
- Live OP.GG counter & Bot/Support duo synergy integration
- ARAM (queue 450) & ARAM: Mayhem (queue 2400/3270, KIWI) LCU parsing & auto-push
- Keep-vs-Bench recommendation scoring, Mayhem target augments, and Riot Compliance
- REST API endpoints for bench editing and ARAM/Mayhem OP.GG meta
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from draftsage.agent.draft_agent import DraftAdvisorAgent, _infer_team_role_assignments
from draftsage.api.app import create_app
from draftsage.compliance.policy import (
    RiotComplianceViolationError,
    anonymize_champ_select_session,
    assert_lcu_request_compliant,
    extract_gameflow_queue_metadata,
    validate_recommendation_bundle,
)
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.router import LLMRouter
from draftsage.services.ddragon import DataDragonService
from draftsage.services.draft_simulator import DraftSimulator
from draftsage.services.lcu_watcher import (
    _compute_auto_push_turn_key,
    normalize_game_mode,
    parse_champ_select_session,
)
from draftsage.services.opgg_mcp import (
    AramAugmentInfo,
    ChampionMetaStats,
    MatchupEdge,
    OpggMcpClient,
    SynergyEdge,
)
from draftsage.services.riot_api import PlayerProfile


def _make_test_client(tmp_path) -> TestClient:
    cfg = AppConfig()
    cfg.lcu.enabled = False
    cfg.llm.provider_order = ["statistical_fallback"]
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline-v020-test"
    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "v020_cache.db",
        start_lcu=False,
    )
    return TestClient(app)


def _blank_profile(role: str = "BOTTOM") -> PlayerProfile:
    return PlayerProfile(
        riot_id="DraftTester#NA1",
        game_name="DraftTester",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="test-v020-puuid",
        primary_role=role,
        total_recent_games=0,
        recent_win_rate=50.0,
        masteries=[],
        recent_champions=[],
        comfort_pool=[],
        data_source="test",
    )


def test_gameflow_session_compliance_and_aram_anonymization():
    # GET /lol-gameflow/v1/session is strictly read-only allowlisted; writes blocked
    assert_lcu_request_compliant("GET", "/lol-gameflow/v1/session")
    with pytest.raises(RiotComplianceViolationError):
        assert_lcu_request_compliant("POST", "/lol-gameflow/v1/session")

    # extract_gameflow_queue_metadata must keep ONLY queue/mode metadata and drop all identities
    raw_gameflow = {
        "phase": "ChampSelect",
        "gameData": {
            "queue": {
                "id": 2400,
                "gameMode": "KIWI",
                "name": "ARAM: Mayhem",
            },
            "map": {"id": 12},
            "teamOne": [
                {"summonerName": "SecretTeammate", "puuid": "secret-puuid-1", "riotId": "Leak#NA1"}
            ],
            "teamTwo": [
                {"summonerName": "SecretEnemy", "puuid": "secret-puuid-2", "riotId": "Enemy#NA1"}
            ],
        },
    }
    meta = extract_gameflow_queue_metadata(raw_gameflow)
    assert meta == {
        "queue_id": 2400,
        "raw_game_mode": "KIWI",
        "queue_name": "ARAM: Mayhem",
        "map_id": 12,
    }
    serialized = json.dumps(meta)
    assert "SecretTeammate" not in serialized
    assert "secret-puuid" not in serialized
    assert "Leak#NA1" not in serialized

    # anonymize_champ_select_session preserves ARAM bench integers while scrubbing all identities
    raw_aram_session = {
        "localPlayerCellId": 0,
        "benchEnabled": True,
        "benchChampions": [{"championId": 57}, {"championId": 37, "extraLeak": "bad"}],
        "rerollsRemaining": 2,
        "queueId": 450,
        "gameMode": "ARAM",
        "myTeam": [
            {
                "cellId": 0,
                "championId": 238,
                "assignedPosition": "",
                "summonerName": "Me#NA1",
                "puuid": "self-puuid",
            },
            {
                "cellId": 1,
                "championId": 99,
                "assignedPosition": "",
                "summonerName": "HiddenAlly",
                "riotId": "HiddenAlly#NA1",
                "puuid": "ally-puuid-999",
            },
        ],
        "theirTeam": [
            {
                "cellId": 5,
                "championId": 0,
                "assignedPosition": "",
                "summonerName": "HiddenEnemy",
                "puuid": "enemy-puuid-999",
            }
        ],
        "actions": [],
        "bans": {"myTeamBans": [], "theirTeamBans": []},
        "timer": {"phase": "FINALIZATION", "adjustedTimeLeftInPhase": 42000},
    }
    anon = anonymize_champ_select_session(raw_aram_session)
    assert anon["benchEnabled"] is True
    assert anon["benchChampions"] == [57, 37]
    assert anon["rerollsRemaining"] == 2
    assert anon["queueId"] == 450
    assert anon["gameMode"] == "ARAM"
    anon_json = json.dumps(anon)
    assert "HiddenAlly" not in anon_json
    assert "HiddenEnemy" not in anon_json
    assert "ally-puuid-999" not in anon_json
    assert "extraLeak" not in anon_json


def test_normalize_game_mode_and_lcu_aram_mayhem_parsing():
    assert normalize_game_mode(queue_id=420, raw_game_mode="CLASSIC") == "draft"
    assert normalize_game_mode(queue_id=450, raw_game_mode="ARAM") == "aram"
    assert normalize_game_mode(queue_id=930, raw_game_mode="ARAM") == "aram"
    assert normalize_game_mode(queue_id=2400, raw_game_mode="KIWI") == "aram_mayhem"
    assert normalize_game_mode(queue_id=3270, raw_game_mode="KIWI_JADE") == "aram_mayhem"
    assert normalize_game_mode(queue_id=0, raw_game_mode="CLASSIC", queue_name="ARAM: Mayhem") == "aram_mayhem"
    assert normalize_game_mode(queue_id=0, raw_game_mode="", bench_enabled=True) == "aram"

    ddragon = DataDragonService()
    zed_id = ddragon.get_by_name("Zed").champion_id
    amumu_id = ddragon.get_by_name("Amumu").champion_id
    jinx_id = ddragon.get_by_name("Jinx").champion_id
    sona_id = ddragon.get_by_name("Sona").champion_id
    lux_id = ddragon.get_by_name("Lux").champion_id

    raw_session = {
        "localPlayerCellId": 0,
        "benchEnabled": True,
        "benchChampions": [{"championId": amumu_id}, {"championId": jinx_id}],
        "rerollsRemaining": 1,
        "myTeam": [
            {"cellId": 0, "championId": zed_id, "assignedPosition": ""},
            {"cellId": 1, "championId": lux_id, "assignedPosition": ""},
        ],
        "theirTeam": [{"cellId": 5, "championId": 0, "assignedPosition": ""}],
        "actions": [],
        "bans": {"myTeamBans": [], "theirTeamBans": []},
        "timer": {"phase": "FINALIZATION", "adjustedTimeLeftInPhase": 48000},
    }

    state_mayhem = parse_champ_select_session(
        raw_session,
        ddragon,
        queue_id=2400,
        raw_game_mode="KIWI",
        queue_name="ARAM: Mayhem",
    )
    assert state_mayhem.game_mode == "aram_mayhem"
    assert state_mayhem.queue_id == 2400
    assert state_mayhem.local_role == "ARAM"
    assert state_mayhem.is_my_turn is True
    assert state_mayhem.turn_action_type == "pick"
    assert state_mayhem.bench_enabled is True
    assert [b.champion_name for b in state_mayhem.bench_champions] == ["Amumu", "Jinx"]

    # Adding a champion to the bench must produce a new auto-push turn key
    key_before = _compute_auto_push_turn_key(state_mayhem)
    raw_session["benchChampions"].append({"championId": sona_id})
    state_after = parse_champ_select_session(
        raw_session,
        ddragon,
        queue_id=2400,
        raw_game_mode="KIWI",
    )
    key_after = _compute_auto_push_turn_key(state_after)
    assert key_before is not None
    assert key_after is not None
    assert key_before != key_after


@pytest.mark.asyncio
async def test_enemy_role_inference_and_bot_opponent_prediction_with_live_synergy():
    ddragon = DataDragonService()
    sim = DraftSimulator(ddragon)
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())

    class MockCounterSynergyOpgg(OpggMcpClient):
        def __init__(self):
            super().__init__(mcp_url="http://127.0.0.1:1/mock", ranking_priority="win_rate")

        async def get_champion_synergies(
            self,
            champion_name: str,
            my_role: str,
            target_role: str,
        ) -> list[SynergyEdge]:
            cname = champion_name.lower()
            if cname == "nautilus" and target_role == "BOTTOM":
                # Enemy Nautilus commonly pairs with Samira and Kai'Sa
                return [
                    SynergyEdge(ally="Samira", win_rate=53.4, synergy_delta=2.8, games=4200),
                    SynergyEdge(ally="Kai'Sa", win_rate=52.1, synergy_delta=1.9, games=9100),
                    SynergyEdge(ally="Lucian", win_rate=51.5, synergy_delta=1.2, games=3400),
                ]
            if cname == "lulu" and target_role == "BOTTOM":
                # Our ally Lulu has massive duo synergy with Jinx & Kog'Maw
                return [
                    SynergyEdge(ally="Jinx", win_rate=54.6, synergy_delta=3.5, games=8500),
                    SynergyEdge(ally="Kog'Maw", win_rate=55.1, synergy_delta=3.9, games=3200),
                ]
            return []

        async def get_champion_analysis(
            self,
            champion_name: str,
            role: str,
        ) -> ChampionMetaStats | None:
            cname = champion_name.lower()
            if cname == "samira":
                # Enemy predicted Samira is weak into Jinx & Miss Fortune
                return ChampionMetaStats(
                    champion_name="Samira",
                    role=role,
                    win_rate=50.5,
                    weak_against=[
                        MatchupEdge(opponent="Jinx", win_rate=46.5, delta=-3.5, games=2100),
                        MatchupEdge(opponent="Miss Fortune", win_rate=47.2, delta=-2.8, games=1800),
                    ],
                )
            if cname == "nautilus":
                return ChampionMetaStats(
                    champion_name="Nautilus",
                    role=role,
                    win_rate=50.2,
                    weak_against=[
                        MatchupEdge(opponent="Jinx", win_rate=47.8, delta=-2.2, games=1900),
                    ],
                )
            return None

    opgg = MockCounterSynergyOpgg()
    agent = DraftAdvisorAgent(ddragon, opgg, router)

    # Scenario: You are BOT with Ally Support Lulu; Enemy locked Aatrox, Lee Sin, Nautilus (blank roles, NO BOT yet)
    state = sim.select_scenario("bot_guess_enemy_adc", 0)
    assert all(s.assigned_role == "" for s in state.their_team if s.champion_name)

    # Verify standalone role inference maps Aatrox->TOP, Lee Sin->JUNGLE, Nautilus->UTILITY
    all_roles_meta = {}
    for role_name in ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"):
        all_roles_meta[role_name] = await opgg.get_lane_meta(role_name)
    inferred = _infer_team_role_assignments(state.their_team, all_roles_meta, ddragon)
    assert inferred["TOP"]["champion"] == "Aatrox"
    assert inferred["JUNGLE"]["champion"] == "Lee Sin"
    assert inferred["UTILITY"]["champion"] == "Nautilus"
    assert "BOTTOM" not in inferred

    rec = await agent.recommend(state, _blank_profile("BOTTOM"), auto_pushed=True)
    assert rec.game_mode == "draft"
    assert rec.compliance_verified is True
    assert len(rec.recommendations) >= 3

    lane = rec.lane_matchup_read
    assert lane["my_role"] == "BOTTOM"
    assert lane["ally_lane_partner"] == "Lulu"
    assert lane["enemy_lane_partner"] == "Nautilus"
    assert lane["enemy_lane_status"] == "predicted"
    predicted_names = [p["champion"] for p in lane["predicted_lane_opponents"]]
    assert "Samira" in predicted_names
    assert len(predicted_names) >= 2

    # Jinx should rank #1 thanks to Lulu duo synergy (+3.5%) + countering guessed Samira (+3.5%) & Nautilus (+2.2%)
    assert rec.recommendations[0].champion_name == "Jinx"
    assert rec.recommendations[0].matchup_delta > 0
    assert any("Lulu" in note for note in rec.recommendations[0].synergy_notes)
    assert any("Samira" in note or "Nautilus" in note for note in rec.recommendations[0].counter_notes)


@pytest.mark.asyncio
async def test_draft_direct_inferred_enemy_lane_opponent_with_blank_lcu_roles():
    ddragon = DataDragonService()
    sim = DraftSimulator(ddragon)
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", ranking_priority="win_rate")
    agent = DraftAdvisorAgent(ddragon, opgg, router)

    # Clear all enemy assigned_role fields (simulating live LCU ranked draft where enemy roles are blank)
    state = sim.select_scenario("bot_synergy_adc", 0)
    for slot in state.their_team:
        slot.assigned_role = ""

    rec = await agent.recommend(state, _blank_profile("BOTTOM"), auto_pushed=True)
    lane = rec.lane_matchup_read
    assert lane["enemy_lane_status"] == "revealed_inferred"
    assert lane["enemy_lane_opponent"] == "Kai'Sa"
    assert lane["enemy_lane_partner"] == "Nautilus"
    assert lane["ally_lane_partner"] == "Lulu"


@pytest.mark.asyncio
async def test_aram_bench_swap_and_mayhem_augments_strict_compliance():
    ddragon = DataDragonService()
    sim = DraftSimulator(ddragon)
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", ranking_priority="win_rate")
    agent = DraftAdvisorAgent(ddragon, opgg, router)

    # 1. Classic ARAM: 4 AP/squishy allies + current Zed vs bench (Amumu, Ornn, Seraphine, Ashe, Brand, Malphite)
    aram_state = sim.select_scenario("aram_bench_swap", 0)
    assert aram_state.game_mode == "aram"
    allowed_pool = {
        *(s.champion_name for s in aram_state.my_team if s.is_self and s.champion_name),
        *(b.champion_name for b in aram_state.bench_champions if b.champion_name),
    }
    ally_locked = {
        s.champion_name for s in aram_state.my_team if not s.is_self and s.champion_name
    }

    aram_rec = await agent.recommend(aram_state, _blank_profile("ARAM"), auto_pushed=True)
    assert aram_rec.game_mode == "aram"
    assert aram_rec.compliance_verified is True
    assert len(aram_rec.recommendations) >= 3
    for item in aram_rec.recommendations:
        assert item.champion_name in allowed_pool
        assert item.champion_name not in ally_locked
        assert item.pool_status in {"current", "bench"}
        assert item.recommended_augments == []  # Classic ARAM has no Mayhem augments

    # Bench swap should be strongly favored over keeping low-WR melee assassin Zed into zero-frontline AP squad
    assert aram_rec.recommendations[0].pool_status == "bench"

    # 2. ARAM: Mayhem: must include Riot-compliant augments (grade/name/description, ZERO win rates!)
    mayhem_state = sim.select_scenario("aram_mayhem_augments", 0)
    assert mayhem_state.game_mode == "aram_mayhem"
    mayhem_rec = await agent.recommend(mayhem_state, _blank_profile("ARAM"), auto_pushed=True)
    assert mayhem_rec.game_mode == "aram_mayhem"
    assert mayhem_rec.compliance_verified is True
    assert len(mayhem_rec.recommendations) >= 3
    for item in mayhem_rec.recommendations:
        assert len(item.recommended_augments) >= 1
        for aug in item.recommended_augments:
            assert aug.name
            assert aug.grade in {"S+", "S", "A", "B", "C"}
            assert "<" not in aug.description  # Riot HTML stripped
            assert "win rate" not in aug.description.lower()

    # Run compliance check directly on serialized Mayhem payload
    full_json = mayhem_rec.model_dump_json()
    assert "augment win rate" not in full_json.lower()
    mayhem_allies = {
        s.champion_name for s in mayhem_state.my_team if not s.is_self and s.champion_name
    }
    violations = validate_recommendation_bundle(
        [r.model_dump() for r in mayhem_rec.recommendations],
        unavailable_champion_names=mayhem_allies,
        narrative_text=full_json,
    )
    assert violations == []

    # Verify AramAugmentInfo.grade property tiers (true OP.GG scale: 0=S+, 1=S, 2=A, 3=B, 4=C, 5=D)
    assert AramAugmentInfo(id=1, name="Jeweled Gauntlet", tier=0, performance=88.0).grade == "S+"
    assert AramAugmentInfo(id=2, name="Infernal Conduit", tier=1, performance=80.0).grade == "S"
    assert AramAugmentInfo(id=3, name="Executioner", tier=2, performance=72.0).grade == "A"
    assert AramAugmentInfo(id=4, name="Tickle Monster", tier=3, performance=64.0).grade == "B"
    assert AramAugmentInfo(id=5, name="Bread And Jam", tier=4, performance=55.0).grade == "C"
    assert AramAugmentInfo(id=6, name="Pat On The Back", tier=5, performance=45.0).grade == "D"


def test_api_bench_editing_and_aram_mayhem_opgg_meta(tmp_path):
    with _make_test_client(tmp_path) as client:
        # 1. Live LCU ChampSelect must block manual bench edits with 400 (read-only protection)
        app_state = client.app.state.container
        app_state.current_draft.source = "lcu"
        app_state.current_draft.gameflow_phase = "ChampSelect"
        blocked = client.post(
            "/api/draft/board/bench",
            json={"action": "add", "champion_name": "Amumu"},
        )
        assert blocked.status_code == 400

        # 2. Select ARAM: Mayhem simulator scenario
        sel = client.post(
            "/api/simulator/select",
            json={"scenario_id": "aram_mayhem_augments", "step_index": 0, "auto_recommend": True},
        )
        assert sel.status_code == 200
        payload = sel.json()
        assert payload["draft_state"]["game_mode"] == "aram_mayhem"
        rec = payload["latest_recommendation"]
        assert rec["game_mode"] == "aram_mayhem"
        assert len(rec["recommendations"]) >= 3
        assert len(rec["recommendations"][0]["recommended_augments"]) >= 1

        # 3. Add a champion to the shared bench
        add_resp = client.post(
            "/api/draft/board/bench",
            json={"action": "add", "champion_name": "Ashe", "auto_recommend": True},
        )
        assert add_resp.status_code == 200
        bench_names = [b["champion_name"] for b in add_resp.json()["draft_state"]["bench_champions"]]
        assert "Ashe" in bench_names

        # 4. Swap self with a bench champion (Ezreal <-> Ashe)
        swap_resp = client.post(
            "/api/draft/board/bench",
            json={"action": "swap_self", "champion_name": "Ashe", "auto_recommend": True},
        )
        assert swap_resp.status_code == 200
        my_self = next(s for s in swap_resp.json()["draft_state"]["my_team"] if s["is_self"])
        assert my_self["champion_name"] == "Ashe"
        bench_after_swap = [b["champion_name"] for b in swap_resp.json()["draft_state"]["bench_champions"]]
        assert "Ezreal" in bench_after_swap
        assert "Ashe" not in bench_after_swap

        # 5. Remove a champion from the bench
        rem_resp = client.post(
            "/api/draft/board/bench",
            json={"action": "remove", "champion_name": "Ezreal", "auto_recommend": False},
        )
        assert rem_resp.status_code == 200
        bench_after_rem = [b["champion_name"] for b in rem_resp.json()["draft_state"]["bench_champions"]]
        assert "Ezreal" not in bench_after_rem

        # 6. Invalid bench action rejected by Pydantic validation (422)
        bad_action = client.post(
            "/api/draft/board/bench",
            json={"action": "hack", "champion_name": "Jinx"},
        )
        assert bad_action.status_code == 422

        # 7. OP.GG Meta endpoint supports ARAM and ARAM: Mayhem
        aram_meta = client.get("/api/opgg/meta?game_mode=aram")
        assert aram_meta.status_code == 200
        am_body = aram_meta.json()
        assert am_body["game_mode"] == "aram"
        assert am_body["role"] == "ARAM"
        wrs = [c["win_rate"] for c in am_body["champions"]]
        assert wrs == sorted(wrs, reverse=True)

        mayhem_meta = client.get("/api/opgg/meta?game_mode=aram_mayhem")
        assert mayhem_meta.status_code == 200
        mm_body = mayhem_meta.json()
        assert mm_body["game_mode"] == "aram_mayhem"
        assert len(mm_body["champions"]) >= 10
        assert any(len(c.get("top_augments", [])) >= 1 for c in mm_body["champions"])
