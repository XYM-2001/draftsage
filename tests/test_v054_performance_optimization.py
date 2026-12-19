"""Tests for v0.5.4 CPU, memory, caching, LCU fast-path, OCR, and ASGI performance optimizations."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from draftsage import desktop
from draftsage.api.app import ConnectionManager, create_app
from draftsage.compliance.audit import _iter_source_files, run_compliance_audit
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.services.augment_screen_scanner import (
    _CATALOG_EXACT_CACHE,
    _CATALOG_INDEX_CACHE,
    OcrLine,
    _best_catalog_match,
    _get_catalog_lookup,
    extract_offered_augments_from_ocr_lines,
)
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import LcuWatcher, _raw_champ_select_signature
from draftsage.services.mayhem_advisor import (
    _COMBO_PAIR_MAP,
    _classify_augment_tags,
    _classify_augment_tags_cached,
    evaluate_augment_offer,
)
from draftsage.services.opgg_mcp import (
    AramAugmentInfo,
    ChampionMetaStats,
    OpggMcpClient,
    _build_offline_mayhem_catalog,
    _build_offline_mayhem_catalog_cached,
    parse_opgg_compact_response,
)
from draftsage.services.riot_api import RiotApiClient
from fastapi.testclient import TestClient


@pytest.mark.asyncio
async def test_single_pass_draft_scoring_for_pick_and_ban(tmp_path: Path):
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["statistical_fallback"]

    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "single_pass.db",
        start_lcu=False,
    )
    state = app.state.container
    state.opgg._live_fail_until = 9999999999.0

    orig_pick = StatisticalFallbackProvider.score_pick_candidates.__func__
    orig_ban = StatisticalFallbackProvider.score_ban_candidates.__func__
    counts = {"pick": 0, "ban": 0}

    def spy_pick(cls: Any, ctx: dict[str, Any]) -> list[dict[str, Any]]:
        counts["pick"] += 1
        return orig_pick(cls, ctx)

    def spy_ban(cls: Any, ctx: dict[str, Any]) -> list[dict[str, Any]]:
        counts["ban"] += 1
        return orig_ban(cls, ctx)

    pick_draft = state.simulator.select_scenario("mid_ranked_draft", 0)
    pick_draft.turn_action_type = "pick"
    pick_draft.is_my_turn = True

    ban_draft = state.simulator.select_scenario("mid_ranked_draft", 0)
    ban_draft.turn_action_type = "ban"
    ban_draft.is_my_turn = True

    from draftsage.services.riot_api import build_demo_player_profile

    profile = build_demo_player_profile(state.ddragon, "Tester", "NA1", "na1", "MIDDLE")

    with (
        patch.object(StatisticalFallbackProvider, "score_pick_candidates", classmethod(spy_pick)),
        patch.object(StatisticalFallbackProvider, "score_ban_candidates", classmethod(spy_ban)),
    ):
        pick_rec = await state.agent.recommend_non_llm(pick_draft, profile)
        ban_rec = await state.agent.recommend_non_llm(ban_draft, profile)

    assert len(pick_rec.recommendations) >= 3
    assert len(ban_rec.recommendations) >= 3
    assert counts["pick"] == 1
    assert counts["ban"] == 1


def test_preindexed_pick_and_ban_scoring_consistency():
    context_pick = {
        "game_mode": "draft",
        "turn_type": "pick",
        "role": "BOTTOM",
        "opgg_ranking_priority": "win_rate",
        "opgg_min_pick_rate": 1.0,
        "unavailable_champions": ["Draven"],
        "ally_champions": ["Lulu", "Orianna"],
        "enemy_champions": ["Caitlyn", "Nautilus", "Zed"],
        "recent_champions": [{"champion_name": "Jinx", "win_rate": 58.0, "games": 10}],
        "masteries": [{"champion_name": "Jinx", "mastery_points": 120000}],
        "lane_matchup_read": {
            "enemy_lane_opponent": "Caitlyn",
            "ally_lane_partner": "Lulu",
            "enemy_lane_partner": "Nautilus",
            "is_bot_duo": True,
            "predicted_lane_opponents": [{"champion": "Ashe", "probability": 0.4}],
        },
        "team_comp_needs": {
            "picked_count": 2,
            "ad_count": 0,
            "pure_ad_count": 0,
            "ap_count": 1,
            "pure_ap_count": 1,
            "tank_count": 0,
            "needed_damage_type": "AD",
            "damage_skew_severity": "moderate",
        },
        "enemy_comp_threats": {"tank_count": 1, "threat_tags": ["Assassin Threat"]},
        "champion_traits": {
            "jinx": {"damage_type": "AD", "traits": ["marksman", "hypercarry", "immobile"], "roles": ["BOTTOM"]},
            "ezreal": {"damage_type": "AD", "traits": ["marksman", "mobility", "poke", "blind_safe"], "roles": ["BOTTOM"]},
            "sivir": {"damage_type": "AD", "traits": ["marksman", "waveclear", "scaling"], "roles": ["BOTTOM"]},
        },
        "enemy_board_weaknesses": {
            "Caitlyn": [{"opponent": "Sivir", "win_rate": 46.5, "delta": -3.5}],
        },
        "enemy_board_strengths": {
            "Caitlyn": [{"opponent": "Jinx", "win_rate": 53.0, "delta": 3.0}],
        },
        "ally_board_synergies": {
            "Lulu": [
                {"ally": "Jinx", "win_rate": 54.0, "synergy_delta": 3.2},
                {"ally": "Ezreal", "win_rate": 46.0, "synergy_delta": -2.8},
            ]
        },
        "lane_meta": [
            {
                "champion_name": "Jinx",
                "win_rate": 52.5,
                "pick_rate": 14.0,
                "ban_rate": 4.0,
                "tier": 1,
                "win_rate_rank": 1,
                "strong_against": [{"opponent": "Nautilus", "win_rate": 52.0, "delta": 2.0}],
                "weak_against": [],
                "synergies": [],
            },
            {
                "champion_name": "Ezreal",
                "win_rate": 49.8,
                "pick_rate": 18.0,
                "ban_rate": 3.0,
                "tier": 2,
                "win_rate_rank": 8,
                "strong_against": [],
                "weak_against": [],
                "synergies": [],
            },
            {
                "champion_name": "Sivir",
                "win_rate": 51.6,
                "pick_rate": 6.0,
                "ban_rate": 1.0,
                "tier": 2,
                "win_rate_rank": 3,
                "strong_against": [],
                "weak_against": [],
                "synergies": [],
            },
        ],
    }
    scored_pick = StatisticalFallbackProvider.score_pick_candidates(context_pick)
    by_name = {s["name"]: s for s in scored_pick}
    assert "BOT_DUO" in by_name["Jinx"]["fit_tags"]
    assert "WEAK_DUO" in by_name["Ezreal"]["fit_tags"]
    assert any("Caitlyn" in n for n in by_name["Sivir"]["counter_notes"])

    context_ban = {
        "role": "MIDDLE",
        "opgg_ranking_priority": "win_rate",
        "opgg_min_pick_rate": 1.0,
        "unavailable_champions": [],
        "ally_champions": ["Orianna"],
        "self_intent_champion": "Ahri",
        "self_intent_weaknesses": [{"opponent": "Zed", "win_rate": 45.0, "delta": -4.0}],
        "enemy_champions": ["Yasuo"],
        "team_comp_needs": {"ad_count": 0, "pure_ad_count": 0, "ap_count": 2, "pure_ap_count": 2},
        "champion_traits": {
            "ahri": {"damage_type": "AP", "traits": ["mage"], "roles": ["MIDDLE"]},
            "zed": {"damage_type": "AD", "traits": ["assassin"], "roles": ["MIDDLE", "JUNGLE"]},
            "diana": {"damage_type": "AP", "traits": ["diver"], "roles": ["JUNGLE", "MIDDLE"]},
        },
        "lane_meta": [
            {"champion_name": "Zed", "win_rate": 52.8, "pick_rate": 9.0, "ban_rate": 24.0, "tier": 1, "strong_against": [], "weak_against": [], "synergies": []},
        ],
        "all_roles_meta": {
            "JUNGLE": [
                {
                    "champion_name": "Diana",
                    "win_rate": 52.0,
                    "pick_rate": 6.0,
                    "ban_rate": 5.0,
                    "tier": 1,
                    "strong_against": [{"opponent": "Orianna", "win_rate": 53.5, "delta": 3.5}],
                    "synergies": [{"ally": "Yasuo", "win_rate": 54.0, "synergy_delta": 3.2}],
                }
            ]
        },
    }
    scored_ban = StatisticalFallbackProvider.score_ban_candidates(context_ban)
    ban_by_name = {b["stat"]["champion_name"]: b for b in scored_ban}
    assert "HOVER_CTR" in ban_by_name["Zed"]["fit_tags"]
    assert "ALLY_SHIELD" in ban_by_name["Diana"]["fit_tags"]
    assert "COMBO_DENY" in ban_by_name["Diana"]["fit_tags"]


def test_sqlite_set_many_opgg_dict_cache_and_mayhem_memoization(tmp_path: Path):
    db_path = tmp_path / "batch.db"
    cache = SqliteCache(db_path)
    cache.set_many(
        [
            ("k1", {"a": 1}, 60),
            ("k2", {"b": 2}, 60),
            ("k3", [1, 2, 3], 60),
        ]
    )
    assert cache.get("k1") == {"a": 1}
    assert cache.get("k2") == {"b": 2}
    assert cache.get("k3") == [1, 2, 3]
    cache.close()

    conn = sqlite3.connect(str(db_path))
    row_count = conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0]
    conn.close()
    assert row_count == 3

    client = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline")
    stats = [
        ChampionMetaStats(champion_name="Ahri", role="MIDDLE", tier=1, win_rate=52.5, pick_rate=9.0, ban_rate=4.0),
    ]
    client._mem_lanes = {"MIDDLE": stats}
    client._mem_lanes_expires_at = time.monotonic() + 60.0
    d1 = client.get_lane_meta_dicts("MIDDLE", stats)
    cached_ref = client._mem_lanes_dicts["MIDDLE"]
    d2 = client.get_lane_meta_dicts("MIDDLE", stats)
    assert d1 == d2
    assert d1 is not cached_ref
    assert client._mem_lanes_dicts["MIDDLE"] is cached_ref

    client.invalidate_memory_cache()
    assert client._mem_lanes_dicts == {}

    # Offline Mayhem catalog memoization
    _build_offline_mayhem_catalog_cached.cache_clear()
    c1 = _build_offline_mayhem_catalog("Ahri", traits=["mage", "burst"], damage_type="AP")
    info_after_first = _build_offline_mayhem_catalog_cached.cache_info()
    c2 = _build_offline_mayhem_catalog("ahri", traits=["burst", "mage"], damage_type="ap")
    info_after_second = _build_offline_mayhem_catalog_cached.cache_info()
    assert c1 == c2
    assert info_after_first.misses == 1
    assert info_after_second.hits == 1

    # Compact string parser slice fast-path with escaped quotes & plain strings
    parsed = parse_opgg_compact_response(
        'class Item: name,note\nItem("Kai\'Sa","hello \\"world\\"")'
    )
    assert parsed == {"name": "Kai'Sa", "note": 'hello "world"'}


def test_mayhem_advisor_tag_cache_combo_map_and_speed():
    _classify_augment_tags_cached.cache_clear()
    assert _classify_augment_tags("Jeweled Gauntlet", "Abilities can critically strike") == set(
        _classify_augment_tags_cached("jeweled gauntlet", "abilities can critically strike")
    )
    assert _COMBO_PAIR_MAP[frozenset({"jeweled gauntlet", "vulnerability"})][0] == 8.5

    catalog = _build_offline_mayhem_catalog("Ahri", traits=["mage", "burst"], damage_type="AP")
    assert len(catalog) >= 30
    # Warm tag cache once, then assert fast execution across repeated calls
    evaluate_augment_offer(
        champion_name="Ahri",
        catalog=catalog,
        offered=[catalog[0].name, catalog[1].name, catalog[2].name],
        picked_augments=["Eureka"],
        player_level=11,
        build_archetype="ap_caster",
        enemy_tank_count=2,
    )
    t0 = time.perf_counter()
    for _ in range(25):
        res = evaluate_augment_offer(
            champion_name="Ahri",
            catalog=catalog,
            offered=[catalog[0].name, catalog[1].name, catalog[2].name],
            picked_augments=["Eureka"],
            player_level=11,
            build_archetype="ap_caster",
            enemy_tank_count=2,
        )
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / 25.0
    assert res.ranked_options
    assert elapsed_ms < 5.0


def test_compliance_audit_prunes_skipped_dirs_and_passes(tmp_path: Path):
    # Ensure _iter_source_files never descends into node_modules or .git
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "bad.js").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "hook.py").write_text("x = 3\n", encoding="utf-8")

    found = [p.relative_to(tmp_path).as_posix() for p in _iter_source_files(tmp_path)]
    assert found == ["src/ok.py"]

    t0 = time.perf_counter()
    report = run_compliance_audit()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert report.passed is True
    assert report.passed_count == report.total_count == 12
    assert elapsed_ms < 250.0


@pytest.mark.asyncio
async def test_lcu_watcher_champ_select_fast_path_and_emit_guard():
    dd = DataDragonService()
    updates: list[tuple[str, bool]] = []

    async def on_update(state: Any, auto_push: bool) -> None:
        updates.append((state.draft_fingerprint, auto_push))

    watcher = LcuWatcher(ddragon=dd, on_draft_update=on_update, default_role="MIDDLE")
    raw_session: dict[str, Any] = {
        "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 25000},
        "localPlayerCellId": 2,
        "myTeam": [{"cellId": 2, "championId": 0, "championPickIntent": 103, "assignedPosition": "middle", "team": 1}],
        "theirTeam": [{"cellId": 5, "championId": 238, "championPickIntent": 0, "assignedPosition": "middle", "team": 2}],
        "actions": [[{"id": 1, "actorCellId": 2, "type": "pick", "championId": 0, "completed": False, "isInProgress": True}]],
        "bans": {"myTeamBans": [], "theirTeamBans": []},
    }
    fake_client = MagicMock()

    async def fake_get(endpoint: str) -> Any:
        if endpoint == "/lol-gameflow/v1/gameflow-phase":
            return "ChampSelect"
        if endpoint == "/lol-gameflow/v1/session":
            return {"gameData": {"queue": {"id": 420, "gameMode": "CLASSIC", "name": "Ranked Solo/Duo"}}}
        return raw_session

    fake_client.get = AsyncMock(side_effect=fake_get)
    fake_client.aclose = AsyncMock()
    watcher._active_client = fake_client

    with patch("draftsage.services.lcu_watcher.parse_champ_select_session", wraps=__import__("draftsage.services.lcu_watcher", fromlist=["parse_champ_select_session"]).parse_champ_select_session) as parse_spy:
        # Startup emit=False must NOT block the first emit=True push
        s0 = await watcher.poll_once(emit=False)
        assert s0.is_my_turn is True
        assert watcher._last_raw_cs_sig is None
        assert parse_spy.call_count == 1

        s1 = await watcher.poll_once(emit=True)
        assert parse_spy.call_count == 2
        assert len(updates) == 1 and updates[0][1] is True

        # Pure timer tick -> fast-path skips parse_champ_select_session and updates time_left_ms in place
        raw_session["timer"]["adjustedTimeLeftInPhase"] = 19000
        s2 = await watcher.poll_once(emit=True)
        assert parse_spy.call_count == 2
        assert s2 is s1
        assert s2.time_left_ms == 19000

        # Manual role change invalidates signature -> triggers full re-parse
        watcher.set_manual_role_override("TOP")
        s3 = await watcher.poll_once(emit=True)
        assert parse_spy.call_count == 3
        assert s3.local_role == "TOP"

    assert _raw_champ_select_signature(raw_session, {}, "") != _raw_champ_select_signature(raw_session, {}, "TOP")


def test_augment_scanner_o1_exact_match_fast_path():
    catalog = [
        AramAugmentInfo(id=1, name="Eureka", key="Eureka", rarity="prismatic", tier=0, strength_score=93.0),
        AramAugmentInfo(id=2, name="Dual Wield", key="DualWield", rarity="prismatic", tier=0, strength_score=91.0),
    ]
    _CATALOG_INDEX_CACHE.clear()
    _CATALOG_EXACT_CACHE.clear()
    entries, exact_norm, exact_comp = _get_catalog_lookup(catalog)
    assert "eureka" in exact_norm
    assert "dualwield" in exact_comp

    # Exact match succeeds via O(1) dict lookup without SequenceMatcher
    with patch("draftsage.services.augment_screen_scanner.SequenceMatcher") as sm_spy:
        item, conf = _best_catalog_match(
            "Dual Wield",
            entries,
            cy=0.30,
            exact_by_norm=exact_norm,
            exact_by_compact=exact_comp,
        )
        assert item is not None and item.name == "Dual Wield"
        assert conf >= 1.0
        sm_spy.assert_not_called()

    detected, slots, _, _, _, _ = extract_offered_augments_from_ocr_lines(
        [
            OcrLine("SELECT AN AUGMENT", cx=0.5, cy=0.14),
            OcrLine("Eureka", cx=0.22, cy=0.31),
            OcrLine("Dual Wield", cx=0.50, cy=0.31),
        ],
        catalog,
    )
    assert detected is True
    assert slots[:2] == ["Eureka", "Dual Wield"]


def test_champions_etag_304_serialize_all_and_static_cache_middleware(tmp_path: Path):
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["statistical_fallback"]

    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "etag.db",
        start_lcu=False,
    )
    state = app.state.container
    first_ser = state.ddragon.serialize_all()
    ref_list = state.ddragon._serialized_all
    second_ser = state.ddragon.serialize_all()
    assert first_ser == second_ser
    assert first_ser is not ref_list
    assert state.ddragon._serialized_all is ref_list

    with TestClient(app) as client:
        r1 = client.get("/api/champions")
        assert r1.status_code == 200
        etag = r1.headers.get("etag")
        assert etag
        assert "max-age=300" in r1.headers.get("cache-control", "")

        r2 = client.get("/api/champions", headers={"If-None-Match": etag})
        assert r2.status_code == 304
        assert r2.headers.get("etag") == etag

        r_root = client.get("/")
        if r_root.status_code == 200:
            assert r_root.headers.get("cache-control") == "no-cache"


@pytest.mark.asyncio
async def test_connection_manager_broadcast_model_skips_dump_when_unsubscribed():
    mgr = ConnectionManager()
    dummy = MagicMock()
    dummy.model_dump.return_value = {"ok": True}

    await mgr.broadcast_model("draft_state", dummy)
    dummy.model_dump.assert_not_called()

    # Overlay-only subscriber still skips non-overlay draft_state serialization
    fake_ws = AsyncMock()
    await mgr.connect(fake_ws, channel="overlay")
    assert mgr.has_subscribers("draft_state") is False
    assert mgr.has_subscribers("mayhem_overlay_state") is True
    await mgr.broadcast_model("draft_state", dummy)
    dummy.model_dump.assert_not_called()

    await mgr.broadcast_model("mayhem_overlay_state", dummy)
    dummy.model_dump.assert_called_once()
    fake_ws.send_text.assert_awaited_once_with(json.dumps({"type": "mayhem_overlay_state", "payload": {"ok": True}}, separators=(",", ":")))

    # Overriding instance .broadcast still receives calls when unsubscribed (test spy compatibility)
    mgr2 = ConnectionManager()
    spy = AsyncMock()
    mgr2.broadcast = spy  # type: ignore[method-assign]
    await mgr2.broadcast_model("live_game_state", dummy)
    spy.assert_awaited_once()


def test_desktop_webview2_low_resource_env_flags(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.delenv("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", raising=False)
    desktop._configure_webview_low_resource_env()
    assert os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] == desktop.DEFAULT_WEBVIEW2_BROWSER_ARGS

    monkeypatch.setenv("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "--custom-flag")
    desktop._configure_webview_low_resource_env()
    assert os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] == "--custom-flag"


@pytest.mark.asyncio
async def test_riot_api_concurrent_match_fetch_and_error_tolerance(tmp_path: Path):
    cache = SqliteCache(tmp_path / "riot_conc.db")
    dd = DataDragonService()
    secrets = SecretStore()
    secrets.set_runtime("RIOT_API_KEY", "RGAPI-test-only")
    client = RiotApiClient(secrets=secrets, ddragon=dd, cache=cache)

    in_flight = 0
    max_in_flight = 0

    async def fake_get(host: str, path: str, params: dict[str, Any] | None = None) -> Any:
        nonlocal in_flight, max_in_flight
        if "by-riot-id" in path:
            return {"puuid": "p-me", "gameName": "Fast", "tagLine": "NA1"}
        if "champion-masteries" in path:
            return []
        if "/ids" in path:
            return [f"NA1_{i}" for i in range(6)]
        if "/matches/NA1_2" in path:
            raise RuntimeError("transient 503")
        if "/matches/NA1_" in path:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.02)
            in_flight -= 1
            return {
                "info": {
                    "queueId": 420,
                    "gameDuration": 1800,
                    "participants": [
                        {
                            "puuid": "p-me",
                            "championId": 103,
                            "win": True,
                            "teamPosition": "MIDDLE",
                            "totalMinionsKilled": 170,
                            "neutralMinionsKilled": 10,
                            "kills": 6,
                            "deaths": 2,
                            "assists": 8,
                            "perks": {"huge": "drop"},
                        }
                    ],
                }
            }
        return {}

    with patch.object(client, "_get", side_effect=fake_get):
        profile = await client.get_player_profile("Fast", "NA1", platform="na1", preferred_role="MIDDLE")

    assert profile.total_recent_games == 5
    assert max_in_flight >= 2
    assert max_in_flight <= 4
    cached_m0 = cache.get("riot:match:NA1_0")
    assert cached_m0 is not None
    assert "perks" not in cached_m0["info"]["participants"][0]
    cache.close()
