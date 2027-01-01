"""Tests for system resource optimizations (lazy overlay, OCR, caches, WS filtering, idle reclaim)."""

from __future__ import annotations

import asyncio
import functools
import json
import sqlite3
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from draftsage.api.app import create_app
from draftsage.config import AppConfig, ProviderConfig, SecretStore
from draftsage.desktop import OverlayWindowController
from draftsage.llm.providers.antigravity_cli import AntigravityCliProvider
from draftsage.services.augment_screen_scanner import (
    _CATALOG_INDEX_CACHE,
    _WINDOWS_OCR_PS_SCRIPT,
    AugmentScreenScanner,
    OcrLine,
    _get_catalog_index,
    extract_offered_augments_from_ocr_lines,
)
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.opgg_mcp import AramAugmentInfo, ChampionMetaStats, OpggMcpClient, SynergyEdge
from draftsage.services.riot_api import RiotApiClient


class _EventHook:
    def __init__(self) -> None:
        self.handlers: list[Any] = []

    def __iadd__(self, fn: Any) -> "_EventHook":
        self.handlers.append(fn)
        return self


class _FakeWindow:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.events = type("Events", (), {"closing": _EventHook(), "closed": _EventHook()})()
        self.shown = 0
        self.hidden = 0
        self.resized: list[tuple[int, int]] = []
        self.moved: list[tuple[int, int]] = []
        self.destroyed = 0
        self.on_top = False

    def show(self) -> None:
        self.shown += 1

    def hide(self) -> None:
        self.hidden += 1

    def resize(self, w: int, h: int) -> None:
        self.resized.append((w, h))

    def move(self, x: int, y: int) -> None:
        self.moved.append((x, y))

    def destroy(self) -> None:
        self.destroyed += 1


class _FakeWebview:
    screens = [type("S", (), {"width": 1920, "height": 1080})()]

    def __init__(self) -> None:
        self.created: list[_FakeWindow] = []

    def create_window(
        self,
        title: str,
        url: str,
        width: int,
        height: int,
        x: int,
        y: int,
        frameless: bool,
        on_top: bool,
        hidden: bool,
        resizable: bool,
        easy_drag: bool,
        background_color: str,
    ) -> _FakeWindow:
        win = _FakeWindow(title=title, url=url, width=width, height=height, x=x, y=y)
        self.created.append(win)
        return win


def test_overlay_window_controller_lazy_create_and_release_idle():
    wv = _FakeWebview()
    main_win = _FakeWindow()
    ctrl = OverlayWindowController(wv, "http://127.0.0.1:8765/?mode=overlay", main_window=main_win)

    # Zero overlay renderer spawned at startup!
    assert ctrl.is_native_supported is True
    assert ctrl.is_visible is False
    assert len(wv.created) == 0

    # configure() and hide() before first show() stay zero-cost no-ops
    ctrl.configure(position="top_right", compact=True)
    assert ctrl.hide() is True
    assert len(wv.created) == 0

    # show() lazily creates window once and applies stored config
    assert ctrl.show() is True
    assert len(wv.created) == 1
    assert ctrl.is_visible is True
    first_win = wv.created[0]
    assert first_win.shown == 1

    # Duplicate configure with unchanged geometry does not invoke resize/move
    ctrl.configure(position="top_right", compact=True)
    assert first_win.resized == []
    assert first_win.moved == []

    # Changing geometry resizes/moves once
    ctrl.configure(position="bottom", compact=False)
    assert len(first_win.resized) == 1
    assert len(first_win.moved) == 1

    # release_idle() refuses while visible
    assert ctrl.release_idle() is False
    assert first_win.destroyed == 0

    # After hide(), release_idle() destroys hidden renderer to reclaim RAM
    assert ctrl.hide() is True
    assert ctrl.release_idle() is True
    assert first_win.destroyed == 1
    assert ctrl.release_idle() is False

    # Next show() recreates cleanly
    assert ctrl.show() is True
    assert len(wv.created) == 2
    assert wv.created[1].shown == 1

    ctrl.destroy()
    assert wv.created[1].destroyed == 1
    assert ctrl.is_native_supported is False


def test_websocket_overlay_channel_filtering_and_bootstrap_patch(tmp_path: Path):
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["statistical_fallback"]

    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "ws_filter.db",
        start_lcu=False,
    )
    state = app.state.container

    with TestClient(app) as client:
        boot = client.get("/api/bootstrap").json()
        assert boot["ddragon_patch"] == state.ddragon.patch

        with client.websocket_connect("/ws/draft?channel=overlay") as overlay_ws:
            assert overlay_ws.receive_json()["type"] == "live_game_state"
            initial = overlay_ws.receive_json()
            assert initial["type"] == "mayhem_overlay_state"

            # Ping/pong stays responsive
            overlay_ws.send_text("ping")
            assert overlay_ws.receive_json() == {"type": "pong"}

            # Broadcast non-overlay draft events; overlay WS must NOT receive them
            with client.websocket_connect("/ws/draft") as main_ws:
                main_init = main_ws.receive_json()
                assert main_init["type"] == "draft_state"
                assert main_ws.receive_json()["type"] == "provider_status"
                assert main_ws.receive_json()["type"] == "live_game_state"
                assert main_ws.receive_json()["type"] == "recommendation_cleared"

                client.portal.call(state.ws_manager.broadcast, "draft_state", {"phase": "BAN_PICK"})
                client.portal.call(state.ws_manager.broadcast, "recommendation_pushed", {"role": "MIDDLE"})
                client.portal.call(state.ws_manager.broadcast, "mayhem_overlay_state", {"visible": True})

                # Main socket receives all 3
                assert main_ws.receive_json()["type"] == "draft_state"
                assert main_ws.receive_json()["type"] == "recommendation_pushed"
                assert main_ws.receive_json()["type"] == "mayhem_overlay_state"

                # Overlay socket skipped draft_state & recommendation_pushed and got mayhem_overlay_state directly!
                next_ov = overlay_ws.receive_json()
                assert next_ov["type"] == "mayhem_overlay_state"
                assert next_ov["payload"] == {"visible": True}

        # Confirm _reclaim_idle_resources executes cleanly with fake overlay controller
        fake_ctrl = MagicMock()
        fake_ctrl.release_idle.return_value = True
        state.overlay_controller = fake_ctrl
        client.portal.call(
            functools.partial(
                state._reclaim_idle_resources,
                release_overlay=True,
                close_scanner=True,
                close_live_http=True,
            )
        )
        fake_ctrl.release_idle.assert_called_once()


def test_augment_scanner_ps_optimizations_index_cache_and_reset():
    # Verify optimized Windows OCR worker directives are present
    assert "PriorityClass = 'BelowNormal'" in _WINDOWS_OCR_PS_SCRIPT
    assert "ImageFormat]::Bmp" in _WINDOWS_OCR_PS_SCRIPT
    assert "$softBmp.Dispose()" in _WINDOWS_OCR_PS_SCRIPT
    assert "SCAN_FORCE" in _WINDOWS_OCR_PS_SCRIPT
    assert "unchanged" in _WINDOWS_OCR_PS_SCRIPT

    catalog = [
        AramAugmentInfo(id=1, name="Eureka", key="Eureka", rarity="prismatic", tier=0, strength_score=93.0),
        AramAugmentInfo(id=2, name="Dual Wield", key="DualWield", rarity="prismatic", tier=0, strength_score=91.0),
        AramAugmentInfo(id=3, name="Giant Slayer", key="GiantSlayer", rarity="gold", tier=2, strength_score=73.0),
    ]
    _CATALOG_INDEX_CACHE.clear()
    idx1 = _get_catalog_index(catalog)
    idx2 = _get_catalog_index(catalog)
    assert idx1 is idx2
    assert isinstance(idx1[0][4], frozenset)

    detected, slots, _, _, _, _ = extract_offered_augments_from_ocr_lines(
        [
            OcrLine("SELECT AN AUGMENT", cx=0.5, cy=0.14),
            OcrLine("Eureka", cx=0.22, cy=0.31),
            OcrLine("Dual Wield", cx=0.50, cy=0.31),
            OcrLine("Giant Slayer", cx=0.78, cy=0.31),
        ],
        catalog,
    )
    assert detected is True
    assert slots == ["Eureka", "Dual Wield", "Giant Slayer"]

    scanner = AugmentScreenScanner()
    fake_worker = MagicMock()
    scanner._worker = fake_worker
    scanner.reset_frame_cache()
    fake_worker.reset_frame_cache.assert_called_once()


@pytest.mark.asyncio
async def test_ddragon_slim_cache_and_sorted_all_caching(tmp_path: Path):
    cache = SqliteCache(tmp_path / "dd.db")
    dd = DataDragonService(cache=cache)

    fake_champ_json = {
        "data": {
            "Ahri": {
                "key": "103",
                "name": "Ahri",
                "tags": ["Mage", "Assassin"],
                "info": {"attack": 3, "defense": 4, "magic": 8, "difficulty": 5},
                "blurb": "Huge unused lore string " * 50,
                "stats": {"hp": 590, "mp": 418},
            }
        }
    }

    mock_ver = MagicMock()
    mock_ver.raise_for_status.return_value = None
    mock_ver.json.return_value = ["16.21.1"]

    mock_champ = MagicMock()
    mock_champ.raise_for_status.return_value = None
    mock_champ.json.return_value = fake_champ_json

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = False
    mock_client.get.side_effect = [mock_ver, mock_champ]

    with patch("draftsage.services.ddragon.httpx.AsyncClient", return_value=mock_client):
        patch_ver = await dd.refresh()

    assert patch_ver == "16.21.1"
    cached = cache.get("ddragon:catalog")
    assert cached is not None
    ahri_cached = cached["data"]["Ahri"]
    assert set(ahri_cached.keys()) == {"key", "name", "tags", "info"}
    assert set(ahri_cached["info"].keys()) == {"attack", "magic"}

    first_list = dd.list_all()
    assert dd._sorted_all is not None
    sorted_ref = dd._sorted_all
    second_list = dd.list_all()
    assert dd._sorted_all is sorted_ref
    assert first_list == second_list
    assert first_list is not second_list
    cache.close()


@pytest.mark.asyncio
async def test_riot_api_compacts_match_cache_payload(tmp_path: Path):
    cache = SqliteCache(tmp_path / "riot.db")
    dd = DataDragonService()
    secrets = SecretStore()
    secrets.set_runtime("RIOT_API_KEY", "RGAPI-test-only")
    client = RiotApiClient(secrets=secrets, ddragon=dd, cache=cache)

    full_match = {
        "metadata": {"matchId": "NA1_999", "participants": ["p1"]},
        "info": {
            "queueId": 420,
            "gameDuration": 1800,
            "gameCreation": 123456789,
            "teams": [{"bans": [1, 2, 3]}],
            "participants": [
                {
                    "puuid": "my-puuid",
                    "championId": 103,
                    "win": True,
                    "teamPosition": "MIDDLE",
                    "individualPosition": "MIDDLE",
                    "totalMinionsKilled": 180,
                    "neutralMinionsKilled": 12,
                    "kills": 8,
                    "deaths": 2,
                    "assists": 10,
                    "perks": {"styles": ["huge"] * 20},
                    "challenges": {"kda": 9.0, "blob": "x" * 2000},
                }
            ],
        },
    }

    async def fake_get(host: str, path: str, params: dict[str, Any] | None = None) -> Any:
        if "by-riot-id" in path:
            return {"puuid": "my-puuid", "gameName": "Test", "tagLine": "NA1"}
        if "champion-masteries" in path:
            return []
        if "/ids" in path:
            return ["NA1_999"]
        if "/matches/NA1_999" in path:
            return full_match
        return {}

    with patch.object(client, "_get", side_effect=fake_get):
        profile = await client.get_player_profile("Test", "NA1", platform="na1", preferred_role="MIDDLE")

    assert profile.total_recent_games == 1
    assert profile.recent_champions[0].champion_name == "Ahri"
    cached_match = cache.get("riot:match:NA1_999")
    assert set(cached_match.keys()) == {"info"}
    assert set(cached_match["info"].keys()) == {"queueId", "gameDuration", "participants"}
    p0 = cached_match["info"]["participants"][0]
    assert "perks" not in p0
    assert "challenges" not in p0
    assert p0["championId"] == 103
    cache.close()


def test_opgg_bounded_caches_and_trim_expired(tmp_path: Path):
    cache = SqliteCache(tmp_path / "opgg.db")
    client = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", cache=cache)

    # Read-through caches must stay bounded at <= 96 entries
    for i in range(110):
        cname = f"Champ{i}"
        cache.set(
            f"opgg:champ:v4:{cname.lower()}:MIDDLE:{client.tier}",
            ChampionMetaStats(champion_name=cname, role="MIDDLE", tier=1, win_rate=52.0, pick_rate=5.0, ban_rate=2.0).model_dump(mode="json"),
            ttl_seconds=60,
        )
        assert client.get_cached_champion_analysis(cname, "MIDDLE") is not None
        cache.set(
            f"opgg:syn:v2:{cname.lower()}:JUNGLE:MIDDLE",
            [SynergyEdge(ally="Ahri", win_rate=53.0, synergy_delta=2.1).model_dump(mode="json")],
            ttl_seconds=60,
        )
        assert client.get_cached_champion_synergies(cname, "JUNGLE", "MIDDLE") is not None

    assert len(client._mem_champ_analysis) <= 96
    assert len(client._mem_synergies) <= 96

    # _mem_mayhem_catalog max_entries=16 via _cache_put
    for i in range(25):
        client._cache_put(
            client._mem_mayhem_catalog,
            f"champ-{i}",
            (time.monotonic() + 60.0, ([], "opgg_live")),
            max_entries=16,
        )
    assert len(client._mem_mayhem_catalog) <= 16

    # trim_expired_caches removes expired entries while preserving fresh ones
    past = time.monotonic() - 1.0
    client._mem_champ_analysis["expired:MIDDLE:emerald_plus"] = (
        past,
        ChampionMetaStats(champion_name="Old", role="MIDDLE", tier=3, win_rate=50.0, pick_rate=1.0, ban_rate=0.0),
    )
    client._mem_lanes = {"MIDDLE": []}
    client._mem_lanes_expires_at = past
    removed = client.trim_expired_caches()
    assert removed >= 2
    assert "expired:MIDDLE:emerald_plus" not in client._mem_champ_analysis
    assert client._mem_lanes == {}
    cache.close()


def test_sqlite_cache_prune_expired_and_wal_checkpoint_on_close(tmp_path: Path):
    db_path = tmp_path / "prune.db"
    cache = SqliteCache(db_path)
    cache.set("expired_key", {"old": True}, ttl_seconds=-10)
    cache.set("fresh_key", {"ok": True}, ttl_seconds=60)
    deleted = cache.prune_expired()
    assert deleted == 1
    assert cache.get("expired_key") is None
    assert cache.get("fresh_key") == {"ok": True}

    cache.close()
    # After TRUNCATE checkpoint + close, DB file opens cleanly and WAL is empty/absent
    wal_path = Path(f"{db_path}-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0
    conn = sqlite3.connect(str(db_path))
    row = conn.execute("SELECT value_json FROM cache_entries WHERE cache_key = 'fresh_key'").fetchone()
    conn.close()
    assert json.loads(row[0]) == {"ok": True}


@pytest.mark.asyncio
async def test_antigravity_cli_idle_reaper_stops_orphaned_worker():
    cfg = ProviderConfig(enabled=True, model="gemini-helium-low")
    provider = AntigravityCliProvider(cfg)

    fake_proc = MagicMock()
    fake_proc.returncode = None
    fake_proc.stdin = MagicMock()
    fake_proc.pid = 99999
    fake_proc.wait = AsyncMock(return_value=0)
    fake_proc.kill = MagicMock()

    provider._stream_proc = fake_proc
    provider._stream_last_used = time.monotonic() - 200.0  # already past idle TTL

    with patch("draftsage.llm.providers.antigravity_cli._STREAM_IDLE_TTL", 0.05):
        provider._schedule_idle_reaper()
        assert provider._idle_reap_task is not None
        await asyncio.sleep(0.12)

    assert provider._stream_proc is None
    assert provider._idle_reap_task is None


@pytest.mark.asyncio
async def test_simulator_non_turn_clears_stale_recommendation(tmp_path: Path):
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["statistical_fallback"]

    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "sim_clear.db",
        start_lcu=False,
    )
    state = app.state.container
    state.opgg._live_fail_until = 9999999999.0

    step0 = state.simulator.select_scenario("mid_ranked_draft", 0)
    await state._handle_draft_update(step0, auto_push=True)
    assert state.latest_recommendation is not None

    step1 = state.simulator.select_scenario("mid_ranked_draft", 1)
    assert step1.is_my_turn is False
    await state._handle_draft_update(step1, auto_push=False)
    assert state.latest_recommendation is None


def test_mayhem_low_sample_not_duplicated_in_factor_tags():
    from draftsage.services.mayhem_advisor import evaluate_augment_offer

    catalog = [
        AramAugmentInfo(
            id=1,
            name="Rare Augment",
            key="RareAugment",
            rarity="prismatic",
            tier=2,
            grade="A",
            strength_score=74.0,
            popular=0.5,
        ),
        AramAugmentInfo(
            id=2,
            name="Solid Augment",
            key="SolidAugment",
            rarity="prismatic",
            tier=1,
            grade="S",
            strength_score=86.0,
            popular=5.0,
        ),
        AramAugmentInfo(
            id=3,
            name="Weak Augment",
            key="WeakAugment",
            rarity="prismatic",
            tier=4,
            grade="C",
            strength_score=44.0,
            popular=4.2,
        ),
    ]
    res = evaluate_augment_offer(
        champion_name="Ahri",
        catalog=catalog,
        offered=["Rare Augment", "Solid Augment", "Weak Augment"],
        picked_augments=["Eureka"],
        player_level=11,
    )
    rare = next(o for o in res.ranked_options if o.name == "Rare Augment")
    assert rare.sample_confidence == "low"
    assert "Low Sample" not in rare.factor_tags

