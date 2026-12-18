"""Tests for v0.5.2 Embedded In-Game Augment HUD, OCR Scanner, and Multi-Factor Advisor."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from draftsage.api.app import create_app
from draftsage.config import AppConfig, SecretStore
from draftsage.desktop import compute_overlay_geometry
from draftsage.services.augment_screen_scanner import (
    OcrLine,
    ScreenScanResult,
    extract_offered_augments_from_ocr_lines,
)
from draftsage.services.ddragon import DataDragonService
from draftsage.services.live_game import parse_live_client_payload
from draftsage.services.mayhem_advisor import evaluate_augment_offer
from draftsage.services.opgg_mcp import AramAugmentInfo


def _sample_catalog() -> list[AramAugmentInfo]:
    return [
        AramAugmentInfo(
            id=1,
            name="Eureka",
            key="Eureka",
            description="Gain Ability Haste scaling with Ability Power.",
            rarity="prismatic",
            tier=0,
            performance=78.0,
            popular=8.2,
            strength_score=93.0,
            percentile=96.0,
        ),
        AramAugmentInfo(
            id=2,
            name="Recursion",
            key="Recursion",
            description="Gain 60 Ability Haste for faster spell casts.",
            rarity="gold",
            tier=1,
            performance=64.0,
            popular=5.1,
            strength_score=84.0,
            percentile=86.0,
        ),
        AramAugmentInfo(
            id=3,
            name="Dual Wield",
            key="DualWield",
            description="Your basic attacks fire an extra bolt with on-hit and Attack Speed.",
            rarity="prismatic",
            tier=0,
            performance=76.0,
            popular=6.4,
            strength_score=91.0,
            percentile=94.0,
        ),
        AramAugmentInfo(
            id=4,
            name="Typhoon",
            key="Typhoon",
            description="Basic attacks fire extra bolts with Attack Speed and Critical Strike.",
            rarity="gold",
            tier=2,
            performance=52.0,
            popular=3.8,
            strength_score=74.0,
            percentile=70.0,
        ),
        AramAugmentInfo(
            id=5,
            name="Giant Slayer",
            key="GiantSlayer",
            description="Deal massive bonus armor penetration damage vs max health tanks.",
            rarity="gold",
            tier=2,
            performance=54.0,
            popular=3.4,
            strength_score=73.0,
            percentile=68.0,
        ),
        AramAugmentInfo(
            id=6,
            name="Phenomenal Evil",
            key="PhenomenalEvil",
            description="Hitting champions infinitely stacks permanent Ability Power over the match.",
            rarity="gold",
            tier=2,
            performance=50.0,
            popular=4.1,
            strength_score=72.0,
            percentile=66.0,
        ),
        AramAugmentInfo(
            id=7,
            name="Slow and Steady",
            key="SlowAndSteady",
            description="Convert excess Attack Speed into Attack Damage and sustain.",
            rarity="gold",
            tier=3,
            performance=38.0,
            popular=1.2,
            strength_score=58.0,
            percentile=48.0,
        ),
        AramAugmentInfo(
            id=8,
            name="Executioner",
            key="Executioner",
            description="Deal bonus damage to low health enemies and reset basic abilities on takedowns.",
            rarity="gold",
            tier=2,
            performance=55.0,
            popular=0.35,  # intentionally low sample
            strength_score=75.0,
            percentile=72.0,
        ),
        AramAugmentInfo(
            id=9,
            name="Jeweled Gauntlet",
            key="JeweledGauntlet",
            description="Your abilities can critically strike based on Critical Strike Chance and AP.",
            rarity="prismatic",
            tier=0,
            performance=80.0,
            popular=7.9,
            strength_score=95.0,
            percentile=98.0,
        ),
        AramAugmentInfo(
            id=10,
            name="Tank Engine",
            key="TankEngine",
            description="Gain scaling Maximum Health, Armor, and Magic Resist per stack.",
            rarity="gold",
            tier=2,
            performance=51.0,
            popular=2.9,
            strength_score=71.0,
            percentile=64.0,
        ),
        AramAugmentInfo(
            id=11,
            name="Goliath",
            key="Goliath",
            description="Gain 35% Maximum Health and Adaptive Force.",
            rarity="prismatic",
            tier=1,
            performance=70.0,
            popular=4.2,
            strength_score=86.0,
            percentile=88.0,
        ),
    ]


def test_multifactor_augment_engine_context_synergy_build_matchup_and_timing():
    catalog = _sample_catalog()

    # Baseline with no match context must preserve exact base scores and 0.0 deltas
    base = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["Typhoon", "Executioner", "Slow and Steady"],
        data_source="offline_meta_snapshot",
        rarity="gold",
    )
    assert base.uses_llm is False
    assert base.context_summary == []
    assert all(opt.context_delta == 0.0 for opt in base.ranked_options)
    for opt in base.ranked_options:
        assert opt.effective_strength_score == opt.base_strength_score == opt.strength_score
        if opt.name == "Executioner":
            assert opt.sample_confidence == "low"

    # Rich match context: Dual Wield already picked, crit items, 3 enemy tanks, Level 3 early
    rich = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["Typhoon", "Giant Slayer", "Phenomenal Evil"],
        data_source="offline_meta_snapshot",
        rarity="gold",
        picked_augments=["Dual Wield"],
        player_level=3,
        game_time_seconds=60.0,
        items=["Infinity Edge", "Runaan's Hurricane", "Lord Dominik's Regards"],
        build_archetype="ad_crit",
        enemy_tank_count=3,
        enemy_healer_count=2,
    )
    assert rich.uses_llm is False
    assert rich.compliance_verified is True
    assert len(rich.context_summary) >= 3

    by_name = {o.name: o for o in rich.ranked_options}
    assert by_name["Typhoon"].synergy_delta > 0.0
    assert by_name["Typhoon"].build_delta > 0.0
    assert by_name["Giant Slayer"].matchup_delta > 0.0
    assert by_name["Phenomenal Evil"].timing_delta > 0.0
    assert len(by_name["Typhoon"].factor_tags) >= 1
    assert len(rich.refresh_factors) >= 1

    # Picked augment must be excluded from pool_remaining and top_chase_targets
    rich_without_picked = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["Typhoon", "Giant Slayer", "Phenomenal Evil"],
        rarity="gold",
    )
    # Recursion is gold rarity so test excluding it from gold pool + chase targets
    with_gold_pick = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["Typhoon", "Giant Slayer", "Slow and Steady"],
        rarity="gold",
        picked_augments=["Recursion"],
    )
    assert with_gold_pick.pool_remaining == rich_without_picked.pool_remaining - 1
    assert all(t.name != "Recursion" for t in with_gold_pick.top_chase_targets)


def test_live_client_data_anonymized_build_and_comp_inference():
    ddragon = DataDragonService()
    payload = {
        "activePlayer": {
            "championName": "Jinx",
            "summonerName": "SecretPlayer#NA1",
            "riotId": "SecretPlayer#NA1",
            "level": 7,
            "championStats": {
                "attackDamage": 225.0,
                "abilityPower": 0.0,
                "attackSpeed": 1.65,
                "critChance": 0.75,
                "abilityHaste": 15.0,
                "armor": 55.0,
                "magicResist": 42.0,
                "maxHealth": 1450.0,
            },
        },
        "gameData": {
            "gameMode": "KIWI",
            "mapNumber": 12,
            "gameTime": 410.0,
        },
        "allPlayers": [
            {
                "championName": "Jinx",
                "summonerName": "SecretPlayer#NA1",
                "riotId": "SecretPlayer#NA1",
                "team": "ORDER",
                "level": 7,
                "isDead": True,
                "items": [{"displayName": "Infinity Edge"}, {"displayName": "Runaan's Hurricane"}],
            },
            {
                "championName": "Lux",
                "summonerName": "AllyNoLeak#NA1",
                "riotId": "AllyNoLeak#NA1",
                "team": "ORDER",
            },
            {
                "championName": "Ornn",
                "summonerName": "EnemyTop#EUW",
                "riotId": "EnemyTop#EUW",
                "team": "CHAOS",
            },
            {
                "championName": "Leona",
                "summonerName": "EnemySup#EUW",
                "riotId": "EnemySup#EUW",
                "team": "CHAOS",
            },
            {
                "championName": "Soraka",
                "summonerName": "EnemyHealer#EUW",
                "riotId": "EnemyHealer#EUW",
                "team": "CHAOS",
            },
        ],
    }

    live = parse_live_client_payload(payload, ddragon)
    assert live.in_game is True
    assert live.is_mayhem is True
    assert live.augment_round == 2
    assert live.can_select_augment_now is True
    assert live.build_archetype == "ad_crit"
    assert live.ally_champions == ["Lux"]
    assert live.enemy_champions == ["Ornn", "Leona", "Soraka"]
    assert live.enemy_tank_count >= 2
    assert live.enemy_healer_count >= 1

    # Strict Riot privacy guarantee: no player identifiers anywhere in serialized state
    dumped = live.model_dump_json()
    for secret_str in ("SecretPlayer", "AllyNoLeak", "EnemyTop", "EnemySup", "EnemyHealer"):
        assert secret_str not in dumped


def test_augment_screen_scanner_columns_fuzzy_wrapped_and_false_positive_gate():
    catalog = _sample_catalog()

    # Valid 3-column screen with header cue and OCR noise / wrapped title
    lines = [
        OcrLine("SELECT AN AUGMENT", cx=0.50, cy=0.14),
        OcrLine("Eurek@", cx=0.22, cy=0.31),
        OcrLine("Slow and", cx=0.50, cy=0.30),
        OcrLine("Steady", cx=0.50, cy=0.34),
        OcrLine("Jeweled Gauntlet", cx=0.78, cy=0.31),
        OcrLine("Reroll", cx=0.22, cy=0.74),
        OcrLine("Reroll", cx=0.50, cy=0.74),
    ]
    detected, slots, rarity, conf, matched_n, ui_marker = extract_offered_augments_from_ocr_lines(
        lines, catalog
    )
    assert detected is True
    assert ui_marker is True
    assert matched_n == 3
    assert slots == ["Eureka", "Slow and Steady", "Jeweled Gauntlet"]
    assert rarity == "prismatic"  # 2 of 3 matched catalog entries are prismatic
    assert conf > 0.75

    # Normal HUD / teamfight chat noise (including 1 incidental word) MUST NOT trigger overlay
    noise_lines = [
        OcrLine("SHUTDOWN!", cx=0.50, cy=0.22),
        OcrLine("Double Kill", cx=0.30, cy=0.28),
        OcrLine("typhoon coming bot lane", cx=0.15, cy=0.65),
        OcrLine("Victory awaits", cx=0.80, cy=0.42),
    ]
    detected_n, slots_n, _, conf_n, matched_n_noise, _ = extract_offered_augments_from_ocr_lines(
        noise_lines, catalog
    )
    assert detected_n is False
    assert matched_n_noise == 0
    assert slots_n == ["", "", ""]
    assert conf_n == 0.0


def test_compute_overlay_geometry():
    x, y, w, h = compute_overlay_geometry("top", compact=False, screen_width=1920, screen_height=1080)
    assert y == 14
    assert w == 840
    assert h == 286
    assert x == (1920 - 840) // 2

    x2, y2, w2, h2 = compute_overlay_geometry("top_right", compact=True, screen_width=2560, screen_height=1440)
    assert x2 == 2560 - w2 - 18
    assert y2 == 14
    assert h2 == 156

    x3, y3, w3, h3 = compute_overlay_geometry("bottom", compact=False, screen_width=1920, screen_height=1080)
    assert y3 == 1080 - h3 - 24


@pytest.mark.asyncio
async def test_overlay_api_debounce_reroll_autohide_config_and_geometry(tmp_path):
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["statistical_fallback"]

    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "overlay_test.db",
        start_lcu=False,
    )
    state = app.state.container

    # Mock OS OCR scanner on Linux test VM cleanly without touching OS APIs
    class _FakeScanner:
        backend_name = "windows_winrt_ocr"
        is_available = True

        def __init__(self) -> None:
            self.next_result = ScreenScanResult(
                ok=True,
                backend="windows_winrt_ocr",
                screen_detected=False,
            )

        async def scan_once(self, catalog) -> ScreenScanResult:
            return self.next_result

        async def aclose(self) -> None:
            pass

    fake_scanner = _FakeScanner()
    state.augment_scanner = fake_scanner

    with TestClient(app) as client:
        boot = client.get("/api/bootstrap").json()
        assert "overlay_state" in boot
        assert boot["overlay_state"]["visible"] is False

        # Config update persists & updates overlay_state
        upd = client.put(
            "/api/config",
            json={
                "persist": False,
                "overlay": {
                    "position": "top_right",
                    "compact_mode": True,
                    "opacity": 0.85,
                    "auto_show_on_augment": True,
                    "auto_hide_after_pick": True,
                },
            },
        )
        assert upd.status_code == 200
        ov_cfg = client.get("/api/overlay/state").json()
        assert ov_cfg["position"] == "top_right"
        assert ov_cfg["compact_mode"] is True
        assert ov_cfg["opacity"] == pytest.approx(0.85)

        # HTTP show / hide / toggle / action / scan / evaluate routes
        show_res = client.post("/api/overlay/show").json()
        assert show_res["visible"] is True
        hide_res = client.post("/api/overlay/hide").json()
        assert hide_res["visible"] is False
        tog_res = client.post("/api/overlay/toggle").json()
        assert tog_res["visible"] is True
        assert client.post("/api/overlay/toggle").json()["visible"] is False

        fake_scanner.next_result = ScreenScanResult(
            ok=True,
            backend="windows_winrt_ocr",
            screen_detected=True,
            slots=["Scopier Weapons", "Bread And Jam", "Shrink Ray"],
            detected_rarity="gold",
            confidence=0.93,
            matched_count=3,
            ui_marker_detected=True,
        )
        scan_res = client.post("/api/overlay/scan").json()
        assert scan_res["visible"] is True
        assert scan_res["offered"] == ["Scopier Weapons", "Bread And Jam", "Shrink Ray"]

        pick_res = client.post(
            "/api/overlay/action",
            json={"action": "pick_slot", "slot_index": 0, "augment_name": "Scopier Weapons"},
        ).json()
        assert pick_res["visible"] is False
        assert pick_res["picked_augments"] == ["Scopier Weapons"]

        reset_res = client.post("/api/overlay/action", json={"action": "reset_match"}).json()
        assert reset_res["picked_augments"] == []
        assert reset_res["offered"] == ["", "", ""]

        # Verify /api/mayhem/evaluate merges active live game context automatically
        state.current_live_game.in_game = True
        state.current_live_game.is_mayhem = True
        state.current_live_game.champion_name = "Jinx"
        state.current_live_game.level = 3
        state.current_live_game.game_time_seconds = 60.0
        state.current_live_game.build_archetype = "ad_crit"
        state.current_live_game.items = ["Infinity Edge"]
        state.current_live_game.enemy_tank_count = 3
        ev_res = client.post(
            "/api/mayhem/evaluate",
            json={
                "champion_name": "Jinx",
                "offered": ["Scopier Weapons", "Bread And Jam", "Shrink Ray"],
                "rarity": "gold",
            },
        ).json()
        assert ev_res["uses_llm"] is False
        assert len(ev_res["context_summary"]) >= 2

    # Reset cleanly and test passive OCR 2-frame debounce + auto-reroll + auto-hide
    state.current_live_game.in_game = False
    await state.reset_overlay_for_new_match()
    fake_scanner.next_result = ScreenScanResult(
        ok=True,
        backend="windows_winrt_ocr",
        screen_detected=True,
        slots=["Scopier Weapons", "Bread And Jam", "Shrink Ray"],
        detected_rarity="gold",
        confidence=0.92,
        matched_count=3,
        ui_marker_detected=True,
    )

    # 1st passive scan: buffered by 2-frame debounce (still hidden)
    await state.scan_mayhem_screen_once(manual_trigger=False)
    assert state.overlay_state.visible is False

    # 2nd passive scan: confirms offer and auto-shows overlay HUD with 0-LLM evaluation
    await state.scan_mayhem_screen_once(manual_trigger=False)
    assert state.overlay_state.visible is True
    assert state.overlay_state.source == "auto_ocr"
    assert state.overlay_state.offered == ["Scopier Weapons", "Bread And Jam", "Shrink Ray"]
    assert state.overlay_state.evaluation is not None
    assert state.overlay_state.evaluation.uses_llm is False

    # Single-slot auto-reroll detection: slot 2 changes ("Shrink Ray" -> "Recursion")
    fake_scanner.next_result = ScreenScanResult(
        ok=True,
        backend="windows_winrt_ocr",
        screen_detected=True,
        slots=["Scopier Weapons", "Bread And Jam", "Recursion"],
        detected_rarity="gold",
        confidence=0.91,
        matched_count=3,
        ui_marker_detected=True,
    )
    await state.scan_mayhem_screen_once(manual_trigger=False)
    await state.scan_mayhem_screen_once(manual_trigger=False)
    assert state.overlay_state.refreshes_available == [True, True, False]
    assert "Shrink Ray" in state.overlay_state.already_seen

    from draftsage.api.app import MayhemOverlayActionRequest

    await state.apply_overlay_action(
        MayhemOverlayActionRequest(action="pick_slot", slot_index=0, augment_name="Scopier Weapons")
    )
    assert state.overlay_state.visible is False
    assert state.overlay_state.picked_augments == ["Scopier Weapons"]
    assert state.overlay_state.source == "picked"

    # Passive scans during fade-out of the exact dismissed round must NOT re-pop
    await state.scan_mayhem_screen_once(manual_trigger=False)
    await state.scan_mayhem_screen_once(manual_trigger=False)
    assert state.overlay_state.visible is False

    # Manual scan succeeds & shows; then 2 consecutive misses auto-hide
    fake_scanner.next_result = ScreenScanResult(
        ok=True,
        backend="windows_winrt_ocr",
        screen_detected=True,
        slots=["Eureka", "Jeweled Gauntlet", "Dual Wield"],
        detected_rarity="prismatic",
        confidence=0.95,
        matched_count=3,
    )
    await state.scan_mayhem_screen_once(manual_trigger=True)
    assert state.overlay_state.visible is True

    fake_scanner.next_result = ScreenScanResult(
        ok=True,
        backend="windows_winrt_ocr",
        screen_detected=False,
    )
    await state.scan_mayhem_screen_once(manual_trigger=False)
    assert state.overlay_state.visible is True  # 1st miss tolerated
    await state.scan_mayhem_screen_once(manual_trigger=False)
    assert state.overlay_state.visible is False  # 2nd miss auto-hides
