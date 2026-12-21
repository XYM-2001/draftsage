"""v0.5.8 regression tests for backend service and API edge-case fixes."""

from __future__ import annotations

import json
import math

import pytest
from fastapi.testclient import TestClient

from draftsage.api.app import AppStateContainer, create_app
from draftsage.config import AppConfig, SecretStore
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import DraftSlot, build_non_draft_state
from draftsage.services.live_game import (
    LiveGameState,
    count_enemy_comp_traits,
    parse_live_client_payload,
)
from draftsage.services.riot_api import PlayerProfile, RiotApiClient, RiotApiError, _safe_int


def _make_offline_app(tmp_path):
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["statistical_fallback"]
    return create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "cache.db",
        start_lcu=False,
    )


def test_parse_live_client_payload_non_finite_and_empty_guards():
    ddragon = DataDragonService()

    # Empty payloads must stay offline (in_game=False)
    for empty_payload in (
        {"activePlayer": {}, "gameData": {}},
        {"activePlayer": {}, "allPlayers": [], "gameData": {}},
        {"activePlayer": {}, "allPlayers": ["invalid"], "gameData": {}},
    ):
        empty_state = parse_live_client_payload(empty_payload, ddragon=ddragon)
        assert empty_state.in_game is False
        assert empty_state.source == "offline"

    # Non-finite stats/time/level/mapNumber are dropped or coerced cleanly
    payload = {
        "activePlayer": {
            "level": float("nan"),
            "riotId": "Local#NA1",
            "championStats": {
                "attackDamage": float("nan"),
                "abilityPower": float("inf"),
                "armor": float("-inf"),
                "maxHealth": 1500.256,
                "critChance": True,  # bool must be ignored
            },
        },
        "allPlayers": [
            {
                "championName": "Jinx",
                "rawChampionName": "game_character_displayname_Jinx",
                "riotId": "Local#NA1",
                "team": "ORDER",
                "isDead": False,
            }
        ],
        "gameData": {
            "gameMode": "KIWI",
            "gameTime": float("nan"),
            "mapNumber": float("inf"),
        },
    }
    state = parse_live_client_payload(payload, ddragon=ddragon)
    assert state.in_game is True
    assert state.level == 1
    assert state.game_time_seconds == 0.0
    assert state.map_number == 0
    assert state.my_stats == {"maxHealth": 1500.26}
    # Strict RFC JSON serialization with allow_nan=False must succeed
    json.dumps(state.model_dump(mode="json"), allow_nan=False)

    # _live_game_signature handles non-finite values without raising and stays stable
    bad_live_a = LiveGameState(
        in_game=True,
        source="live_client_api",
        champion_name="Jinx",
        level=7,
        game_time_seconds=float("nan"),
        my_stats={"attackDamage": float("nan"), "abilityPower": float("inf"), "armor": 50.0},
    )
    bad_live_b = LiveGameState(
        in_game=True,
        source="live_client_api",
        champion_name="Jinx",
        level=7,
        game_time_seconds=float("inf"),
        my_stats={"attackDamage": float("-inf"), "armor": 50.004},
    )
    sig_a = AppStateContainer._live_game_signature(bad_live_a)
    sig_b = AppStateContainer._live_game_signature(bad_live_b)
    assert sig_a == sig_b
    assert sig_a[-1] == 0
    assert sig_a[-2] == (("armor", 50.0),)


@pytest.mark.asyncio
async def test_stale_last_locked_cleared_and_mayhem_hints_never_override_sr(tmp_path):
    ddragon = DataDragonService()

    # Explicit SR / non-Mayhem modes and mapNumber=11 must reject Mayhem and ARAM hints
    for mode, map_num in (("CLASSIC", 11), ("CLASSIC", 0), ("SWIFTPLAY", 11), ("", 11), ("URF", 11)):
        sr = parse_live_client_payload(
            {
                "activePlayer": {"level": 5, "riotId": "Hero#NA1"},
                "allPlayers": [{"championName": "Ahri", "riotId": "Hero#NA1", "team": "ORDER"}],
                "gameData": {"gameMode": mode, "gameTime": 120.0, "mapNumber": map_num},
            },
            ddragon=ddragon,
            hint_mode="aram_mayhem",
            hint_queue_id=2400,
            hint_queue_name="ARAM: Mayhem",
        )
        assert sr.is_mayhem is False
        assert sr.normalized_mode != "aram_mayhem"
        if mode in {"CLASSIC", "SWIFTPLAY"} or map_num == 11:
            assert sr.normalized_mode == "summoners_rift"

    # Empty mode with mapNumber=0 or generic ARAM with mapNumber=12 still accept Mayhem hints
    empty_hint = parse_live_client_payload(
        {
            "activePlayer": {"level": 3, "riotId": "Hero#NA1"},
            "allPlayers": [{"championName": "Jinx", "riotId": "Hero#NA1", "team": "ORDER"}],
            "gameData": {"gameMode": "", "gameTime": 10.0, "mapNumber": 0},
        },
        ddragon=ddragon,
        hint_mode="aram_mayhem",
    )
    assert empty_hint.is_mayhem is True
    assert empty_hint.normalized_mode == "aram_mayhem"

    # Lifecycle check: ChampSelect -> GameStart -> InProgress retains carryover; Lobby clears it
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    state = AppStateContainer(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "lock.db",
        start_lcu=False,
    )
    try:
        champ_select = build_non_draft_state(gameflow_phase="ChampSelect", lcu_connected=True)
        champ_select.game_mode = "aram_mayhem"
        champ_select.queue_id = 2400
        champ_select.my_team = [DraftSlot(cell_id=0, display_label="You", champion_name="Jinx", is_self=True, locked_in=True)]

        await state._handle_lcu_update(champ_select, auto_push=False)
        state.last_locked_queue_name = "ARAM: Mayhem"
        assert state.last_locked_champion == "Jinx"
        assert state.last_locked_mode == "aram_mayhem"
        assert state.last_locked_queue_id == 2400
        assert state.last_locked_queue_name == "ARAM: Mayhem"

        game_start = build_non_draft_state(gameflow_phase="GameStart", lcu_connected=True)
        await state._handle_lcu_update(game_start, auto_push=False)
        assert state.last_locked_champion == "Jinx"
        assert state.last_locked_mode == "aram_mayhem"
        assert state.last_locked_queue_name == "ARAM: Mayhem"

        # Carryover during loading screen (port 2999 offline) still works in InProgress
        in_prog = build_non_draft_state(gameflow_phase="InProgress", lcu_connected=True)
        await state._handle_lcu_update(in_prog, auto_push=False)

        async def offline_fetch(**_kwargs):
            return LiveGameState()

        state.live_game.fetch_live_game = offline_fetch  # type: ignore[method-assign]
        carry = await state.sync_live_game(broadcast=False)
        assert carry.in_game is True
        assert carry.source == "champ_select_carryover"
        assert carry.champion_name == "Jinx"
        assert carry.is_mayhem is True

        # Leaving InProgress -> Lobby clears all last_locked_* context
        lobby = build_non_draft_state(gameflow_phase="Lobby", lcu_connected=True)
        await state._handle_lcu_update(lobby, auto_push=False)
        assert state.last_locked_champion == ""
        assert state.last_locked_mode == ""
        assert state.last_locked_queue_id == 0
        assert state.last_locked_queue_name == ""

        # Dodge (ChampSelect -> Lobby) also clears all last_locked_* context
        await state._handle_lcu_update(champ_select, auto_push=False)
        state.last_locked_queue_name = "ARAM: Mayhem"
        assert state.last_locked_mode == "aram_mayhem"
        await state._handle_lcu_update(lobby, auto_push=False)
        assert state.last_locked_champion == ""
        assert state.last_locked_mode == ""
        assert state.last_locked_queue_id == 0
        assert state.last_locked_queue_name == ""
    finally:
        await state.shutdown()

    # Returning to live Lobby via POST /api/draft/live also clears stale last_locked_*
    app = _make_offline_app(tmp_path)
    container = app.state.container
    container.last_locked_champion = "Jinx"
    container.last_locked_mode = "aram_mayhem"
    container.last_locked_queue_id = 2400
    container.last_locked_queue_name = "ARAM: Mayhem"

    async def fake_poll_once(emit=False):
        return build_non_draft_state(gameflow_phase="Lobby", lcu_connected=True)

    container.lcu_watcher.poll_once = fake_poll_once  # type: ignore[method-assign]
    with TestClient(app) as client:
        resp = client.post("/api/draft/live")
        assert resp.status_code == 200
        assert container.last_locked_champion == ""
        assert container.last_locked_mode == ""
        assert container.last_locked_queue_id == 0
        assert container.last_locked_queue_name == ""


def test_shared_enemy_comp_trait_counting_matches_between_live_game_and_evaluate(tmp_path, monkeypatch):
    import draftsage.api.app as app_module

    app = _make_offline_app(tmp_path)
    ddragon = app.state.container.ddragon

    enemies = ["Ornn", "Aatrox", "Lux", "Zed", "Ornn"]  # duplicate Ornn must be deduped
    helper_counts = count_enemy_comp_traits(enemies, ddragon)
    assert helper_counts["tank"] >= 1
    assert helper_counts["healer"] >= 1  # Aatrox via _HEALER_CHAMPIONS
    assert helper_counts["ranged"] >= 1  # Lux mage
    assert helper_counts["assassin_dive"] >= 1  # Zed

    live_payload = {
        "activePlayer": {"level": 7, "riotId": "Local#NA1"},
        "allPlayers": [
            {"championName": "Jinx", "riotId": "Local#NA1", "team": "ORDER"},
            *[{"championName": name, "riotId": f"E{i}#NA1", "team": "CHAOS"} for i, name in enumerate(enemies)],
        ],
        "gameData": {"gameMode": "KIWI", "gameTime": 200.0, "mapNumber": 12},
    }
    live = parse_live_client_payload(live_payload, ddragon=ddragon)
    assert live.enemy_tank_count == helper_counts["tank"]
    assert live.enemy_ranged_count == helper_counts["ranged"]
    assert live.enemy_assassin_dive_count == helper_counts["assassin_dive"]
    assert live.enemy_healer_count == helper_counts["healer"]

    captured: dict[str, int] = {}
    orig_eval = app_module.evaluate_augment_offer

    def spy_eval(**kwargs):
        captured["tank"] = kwargs["enemy_tank_count"]
        captured["ranged"] = kwargs["enemy_ranged_count"]
        captured["assassin_dive"] = kwargs["enemy_assassin_dive_count"]
        captured["healer"] = kwargs["enemy_healer_count"]
        return orig_eval(**kwargs)

    monkeypatch.setattr(app_module, "evaluate_augment_offer", spy_eval)
    with TestClient(app) as client:
        resp = client.post(
            "/api/mayhem/evaluate",
            json={
                "champion_name": "Jinx",
                "offered": ["Scopier Weapons", "Bread And Jam", "Shrink Ray"],
                "enemy_champions": enemies,
            },
        )
        assert resp.status_code == 200
        assert captured == helper_counts


@pytest.mark.asyncio
async def test_riot_api_safe_int_corrupt_cache_malformed_payload_and_aram_role(tmp_path, monkeypatch):
    # _safe_int edge cases
    assert _safe_int(None, 7) == 7
    assert _safe_int(True, 7) == 7
    assert _safe_int(False, 7) == 7
    assert _safe_int("2026-01-01", 0) == 0
    assert _safe_int(float("nan"), 0) == 0
    assert _safe_int(float("inf"), 0) == 0
    assert _safe_int(float("-inf"), 0) == 0
    assert _safe_int({"bad": 1}, 3) == 3
    assert _safe_int("42", 0) == 42

    ddragon = DataDragonService()
    cache = SqliteCache(tmp_path / "riot_edges.db")
    secrets = SecretStore()
    secrets.set_runtime("RIOT_API_KEY", "RGAPI-test-key")
    client = RiotApiClient(secrets=secrets, ddragon=ddragon, cache=cache)

    try:
        corrupt_key = "riot:profile:na1:foo#na1"
        sibling_key = "riot:profile:na1:foo#na12"
        cache.set(corrupt_key, {"riot_id": "foo#na1", "bad_missing_fields": True}, ttl_seconds=900)
        cache.set(sibling_key, {"marker": "keep"}, ttl_seconds=900)

        ahri = ddragon.get_by_name("Ahri")
        garen = ddragon.get_by_name("Garen")
        assert ahri is not None and garen is not None

        async def fake_get(_host: str, path: str, params=None):
            if "/accounts/by-riot-id/" in path:
                return {"puuid": "puuid-1", "gameName": "Foo", "tagLine": "NA1"}
            if "/champion-masteries/by-puuid/" in path:
                return [
                    {"championId": "not-an-id", "championLevel": 5},
                    {
                        "championId": ahri.champion_id,
                        "championLevel": None,
                        "championPoints": "12345",
                        "lastPlayTime": "2026-01-01",
                    },
                ]
            if path.endswith("/ids"):
                return [{"bad": 1}, None, "", "NA1_ARAM1", "NA1_ARAM2", "NA1_SR1"]
            if path.endswith("/NA1_ARAM1") or path.endswith("/NA1_ARAM2"):
                return {
                    "info": {
                        "queueId": 450,
                        "gameDuration": "invalid",
                        "participants": [
                            {
                                "puuid": "puuid-1",
                                "championId": ahri.champion_id,
                                "win": True,
                                "teamPosition": "",
                                "kills": None,
                                "deaths": "x",
                                "assists": float("nan"),
                                "totalMinionsKilled": True,
                                "neutralMinionsKilled": None,
                            }
                        ],
                    }
                }
            if path.endswith("/NA1_SR1"):
                return {
                    "info": {
                        "queueId": 420,
                        "gameDuration": 1800,
                        "participants": [
                            {
                                "puuid": "puuid-1",
                                "championId": garen.champion_id,
                                "win": False,
                                "teamPosition": "TOP",
                                "kills": 4,
                                "deaths": 3,
                                "assists": 2,
                                "totalMinionsKilled": 180,
                                "neutralMinionsKilled": 0,
                            }
                        ],
                    }
                }
            raise AssertionError(f"Unexpected path: {path}")

        monkeypatch.setattr(client, "_get", fake_get)
        profile = await client.get_player_profile(
            game_name="Foo",
            tag_line="NA1",
            platform="na1",
            preferred_role="MIDDLE",
            force_refresh=False,
        )
        assert isinstance(profile, PlayerProfile)
        assert profile.data_source == "riot_api"
        # Corrupt entry replaced; sibling key sharing prefix untouched
        assert cache.get(sibling_key) == {"marker": "keep"}
        # Malformed mastery skipped; valid mastery coerced safely
        assert len(profile.masteries) == 1
        assert profile.masteries[0].champion_id == ahri.champion_id
        assert profile.masteries[0].mastery_level == 0
        assert profile.masteries[0].mastery_points == 12345
        assert profile.masteries[0].last_play_time == 0
        # ARAM matches excluded from role_counts so SR TOP wins over preferred_role MIDDLE
        assert profile.total_recent_games == 3
        assert profile.primary_role == "TOP"
        by_name = {c.champion_name: c for c in profile.recent_champions}
        assert by_name[ahri.name].primary_role == "ARAM"
        assert by_name[ahri.name].avg_kills == 0.0
        assert by_name[ahri.name].avg_deaths == 0.0
        assert by_name[ahri.name].avg_assists == 0.0
        assert math.isfinite(by_name[ahri.name].avg_cs_per_min)
        assert by_name[garen.name].primary_role == "TOP"
    finally:
        await client.aclose()
        cache.close()


def test_api_config_validation_sync_rollback_and_refreshes_length(tmp_path, monkeypatch):
    app = _make_offline_app(tmp_path)
    container = app.state.container

    with TestClient(app) as client:
        # 1. Invalid PUT /api/config returns HTTP 422 (never 500) and keeps config intact
        orig_pick_rate = container.config.opgg.min_pick_rate
        bad_cfg = client.put(
            "/api/config",
            json={"opgg": {"min_pick_rate": 999}, "persist": False},
        )
        assert bad_cfg.status_code == 422
        assert container.config.opgg.min_pick_rate == orig_pick_rate

        # 2. Failed POST /api/player/sync leaves state.config.riot untouched
        container.config.riot.game_name = "ValidPlayer"
        container.config.riot.tag_line = "NA1"
        container.config.riot.platform = "na1"
        container.config.riot.region = "americas"
        container.config.riot.preferred_role = "MIDDLE"

        async def fail_sync(*_args, **_kwargs):
            raise RiotApiError("Player not found")

        monkeypatch.setattr(container.riot, "get_player_profile", fail_sync)
        bad_sync = client.post(
            "/api/player/sync",
            json={
                "game_name": "InvalidName",
                "tag_line": "BAD",
                "platform": "kr",
                "preferred_role": "TOP",
            },
        )
        assert bad_sync.status_code == 400
        assert container.config.riot.game_name == "ValidPlayer"
        assert container.config.riot.tag_line == "NA1"
        assert container.config.riot.platform == "na1"
        assert container.config.riot.region == "americas"
        assert container.config.riot.preferred_role == "MIDDLE"

        # 3. Successful POST /api/player/sync commits state.config.riot
        fake_profile = PlayerProfile(
            riot_id="NewPlayer#KR1",
            game_name="NewPlayer",
            tag_line="KR1",
            platform="kr",
            region="asia",
            puuid="p-new",
            primary_role="TOP",
            data_source="riot_api",
        )

        async def ok_sync(*_args, **_kwargs):
            return fake_profile

        monkeypatch.setattr(container.riot, "get_player_profile", ok_sync)
        good_sync = client.post(
            "/api/player/sync",
            json={
                "game_name": "NewPlayer",
                "tag_line": "KR1",
                "platform": "KR",
                "preferred_role": "TOP",
            },
        )
        assert good_sync.status_code == 200
        assert container.config.riot.game_name == "NewPlayer"
        assert container.config.riot.tag_line == "KR1"
        assert container.config.riot.platform == "kr"
        assert container.config.riot.region == "asia"
        assert container.config.riot.preferred_role == "TOP"

        # 4. refreshes_available with len != 3 returns HTTP 422 on both endpoints
        for bad_refreshes in ([True, False], [True, True, True, False], []):
            res_overlay = client.post(
                "/api/overlay/action",
                json={"action": "set_slots", "refreshes_available": bad_refreshes},
            )
            assert res_overlay.status_code == 422
            res_refresh_slot = client.post(
                "/api/overlay/action",
                json={"action": "refresh_slot", "slot_index": 1, "refreshes_available": bad_refreshes},
            )
            assert res_refresh_slot.status_code == 422
            res_eval = client.post(
                "/api/mayhem/evaluate",
                json={"champion_name": "Jinx", "offered": ["Deft"], "refreshes_available": bad_refreshes},
            )
            assert res_eval.status_code == 422

        # Omitting refreshes_available on refresh_slot still toggles that single slot off
        ok_slot = client.post(
            "/api/overlay/action",
            json={"action": "set_slots", "offered": ["Scopier Weapons", "Deft", "Shrink Ray"], "refreshes_available": [True, True, True]},
        )
        assert ok_slot.status_code == 200
        toggled = client.post(
            "/api/overlay/action",
            json={"action": "refresh_slot", "slot_index": 1},
        )
        assert toggled.status_code == 200
        assert toggled.json()["refreshes_available"] == [True, False, True]
