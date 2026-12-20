"""v0.5.7 tests for Live Stats signature diffing and sanitized live-game payload."""

from __future__ import annotations

from fastapi.testclient import TestClient

from draftsage.api.app import AppStateContainer, create_app
from draftsage.config import AppConfig, SecretStore
from draftsage.services.live_game import LiveGameState, parse_live_client_payload


def _make_base_live(**overrides) -> LiveGameState:
    base = dict(
        in_game=True,
        source="live_client_api",
        game_mode="KIWI",
        normalized_mode="aram_mayhem",
        is_mayhem=True,
        map_number=12,
        champion_name="Jinx",
        champion_key="Jinx",
        champion_id=222,
        level=7,
        game_time_seconds=61.2,
        is_dead=False,
        items=["Infinity Edge"],
        unlocked_augment_slots=2,
        current_augment_milestone=7,
        next_augment_level=11,
        can_select_augment_now=False,
        build_archetype="ad_crit",
        my_stats={
            "attackDamage": 185.5,
            "attackSpeed": 1.32,
            "critChance": 0.25,
            "maxHealth": 1420.0,
        },
    )
    base.update(overrides)
    return LiveGameState(**base)


def test_live_game_signature_tracks_stats_items_dead_archetype_and_clock_bucket():
    sig_fn = AppStateContainer._live_game_signature
    base = _make_base_live()
    base_sig = sig_fn(base)

    # Sub-second jitter and movement within the same 5s bucket keep signature identical.
    assert sig_fn(_make_base_live(game_time_seconds=60.0)) == base_sig
    assert sig_fn(_make_base_live(game_time_seconds=64.9)) == base_sig

    # Stat dict insertion order and sub-cent rounding noise keep signature identical.
    reordered_stats = {
        "maxHealth": 1420.004,
        "critChance": 0.251,
        "attackSpeed": 1.322,
        "attackDamage": 185.499,
    }
    assert sig_fn(_make_base_live(my_stats=reordered_stats)) == base_sig

    # Crossing a 5s clock boundary updates signature.
    assert sig_fn(_make_base_live(game_time_seconds=65.0)) != base_sig
    assert sig_fn(_make_base_live(game_time_seconds=59.9)) != base_sig

    # Changes to my_stats, items, is_dead, or build_archetype each update signature.
    updated_stats = dict(base.my_stats)
    updated_stats["attackDamage"] = 210.0
    assert sig_fn(_make_base_live(my_stats=updated_stats)) != base_sig
    assert sig_fn(_make_base_live(my_stats={**base.my_stats, "abilityPower": 40.0})) != base_sig

    assert sig_fn(_make_base_live(items=["Infinity Edge", "Runaan's Hurricane"])) != base_sig
    assert sig_fn(_make_base_live(items=["Kraken Slayer"])) != base_sig

    assert sig_fn(_make_base_live(is_dead=True)) != base_sig
    assert sig_fn(_make_base_live(build_archetype="ad_onhit")) != base_sig


def test_live_game_endpoint_returns_sanitized_stats_items_archetype_and_comp_counts(tmp_path):
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["statistical_fallback"]
    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "cache.db",
        start_lcu=False,
    )

    raw_payload = {
        "activePlayer": {
            "level": 7,
            "riotId": "LocalHero#NA1",
            "summonerName": "LocalHero",
            "championStats": {
                "abilityPower": 0.0,
                "attackDamage": 212.456,
                "attackSpeed": 1.48,
                "critChance": 0.5,
                "maxHealth": 1650.0,
                "armor": 58.2,
                "magicResist": 41.0,
                "abilityHaste": 15.0,
                "moveSpeed": 395.0,  # unrequested stat excluded
            },
        },
        "allPlayers": [
            {
                "championName": "Jinx",
                "rawChampionName": "game_character_displayname_Jinx",
                "riotId": "LocalHero#NA1",
                "summonerName": "LocalHero",
                "team": "ORDER",
                "isDead": False,
                "level": 7,
                "respawnTimer": 0.0,
                "items": [
                    {"displayName": "Infinity Edge"},
                    {"displayName": "Phantom Dancer"},
                ],
            },
            {
                "championName": "Ornn",
                "rawChampionName": "game_character_displayname_Ornn",
                "riotId": "SecretEnemyOne#EUW",
                "summonerName": "EnemyTankPlayer",
                "team": "CHAOS",
                "isDead": True,
                "respawnTimer": 27.4,
                "items": [{"displayName": "Heartsteel"}],
            },
            {
                "championName": "Soraka",
                "rawChampionName": "game_character_displayname_Soraka",
                "riotId": "SecretEnemyTwo#EUW",
                "summonerName": "EnemyHealerPlayer",
                "team": "CHAOS",
                "isDead": False,
                "respawnTimer": 0.0,
                "items": [{"displayName": "Moonstone Renewer"}],
            },
            {
                "championName": "Zed",
                "rawChampionName": "game_character_displayname_Zed",
                "riotId": "SecretEnemyThree#EUW",
                "summonerName": "EnemyAssassinPlayer",
                "team": "CHAOS",
                "isDead": True,
                "respawnTimer": 19.2,
                "items": [{"displayName": "Youmuu's Ghostblade"}],
            },
        ],
        "gameData": {"gameMode": "KIWI", "gameTime": 182.3, "mapNumber": 12},
    }

    async def fake_fetch_live_game(**_kwargs) -> LiveGameState:
        return parse_live_client_payload(raw_payload, ddragon=app.state.container.ddragon)

    app.state.container.live_game.fetch_live_game = fake_fetch_live_game  # type: ignore[method-assign]

    with TestClient(app) as client:
        resp = client.get("/api/mayhem/live-game")
        assert resp.status_code == 200
        body = resp.json()
        live = body["live_game"]

        assert live["in_game"] is True
        assert live["champion_name"] == "Jinx"
        assert live["items"] == ["Infinity Edge", "Phantom Dancer"]
        assert live["build_archetype"] == "ad_crit"
        assert live["my_stats"] == {
            "abilityPower": 0.0,
            "attackDamage": 212.46,
            "attackSpeed": 1.48,
            "critChance": 0.5,
            "maxHealth": 1650.0,
            "armor": 58.2,
            "magicResist": 41.0,
            "abilityHaste": 15.0,
        }
        assert "moveSpeed" not in live["my_stats"]
        assert live["enemy_tank_count"] >= 1
        assert live["enemy_ranged_count"] >= 1
        assert live["enemy_assassin_dive_count"] >= 1
        assert live["enemy_healer_count"] >= 1

        # Strictly no enemy player identities, enemy items, or timers exposed.
        serialized = resp.text
        for forbidden in (
            "SecretEnemyOne",
            "SecretEnemyTwo",
            "SecretEnemyThree",
            "EnemyTankPlayer",
            "EnemyHealerPlayer",
            "EnemyAssassinPlayer",
            "Heartsteel",
            "Moonstone Renewer",
            "Youmuu's Ghostblade",
            "respawnTimer",
            "27.4",
            "19.2",
        ):
            assert forbidden not in serialized
