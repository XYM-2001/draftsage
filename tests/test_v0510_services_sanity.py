"""v0.5.10 regression tests for backend service & API fixes (#51 #2/#6/#8/#11, #50 #2)."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from draftsage.api.app import MayhemOverlayActionRequest, create_app
from draftsage.config import AppConfig, SecretStore
from draftsage.services.augment_screen_scanner import ScreenScanResult, _MacOsVisionOcrWorker
from draftsage.services.ddragon import ChampionInfo, DataDragonService
from draftsage.services.live_game import count_enemy_comp_traits, parse_live_client_payload
from draftsage.services.mayhem_advisor import evaluate_augment_offer
from draftsage.services.opgg_mcp import AramAugmentInfo


def _make_offline_app(tmp_path: Path):
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["statistical_fallback"]
    return create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "cache.db",
        start_lcu=False,
    )


@pytest.mark.asyncio
async def test_macos_ocr_worker_recovers_after_aclose_and_external_cleanup(monkeypatch):
    compile_calls = 0

    class _FakeProc:
        def __init__(self, stdout_bytes: bytes = b"", returncode: int = 0) -> None:
            self._stdout = stdout_bytes
            self.returncode = returncode

        async def wait(self) -> int:
            return self.returncode

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._stdout, b""

    async def fake_exec(*args, **_kwargs):
        nonlocal compile_calls
        exe = str(args[0])
        if exe == "/usr/sbin/screencapture":
            img_path = Path(args[2])
            assert img_path.parent.is_dir(), "temp workspace directory must exist before screencapture"
            img_path.write_bytes(b"PNG")
            return _FakeProc()
        if exe == "/usr/bin/swiftc":
            compile_calls += 1
            src_path = Path(args[2])
            out_bin = Path(args[4])
            assert src_path.is_file(), "vision_ocr.swift must exist before swiftc"
            out_bin.write_bytes(b"FAKEBIN")
            return _FakeProc()
        # Executed either compiled binary or swift fallback
        payload = {
            "ok": True,
            "lines": [
                {"text": "Scopier Weapons", "cx": 0.25, "cy": 0.5, "w": 0.2, "h": 0.04},
            ],
        }
        return _FakeProc(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/swiftc" if name == "swiftc" else None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    worker = _MacOsVisionOcrWorker("/usr/sbin/screencapture", "/usr/bin/swift")
    try:
        first_dir = worker._tmp_dir
        assert first_dir is not None and first_dir.is_dir()
        assert worker._swift_script is not None and worker._swift_script.is_file()

        lines1, col1 = await worker.capture_and_ocr()
        assert col1 is None
        assert len(lines1) == 1 and lines1[0].text == "Scopier Weapons"
        assert worker._compile_attempted is True
        assert worker._compiled_bin is not None and worker._compiled_bin.is_file()
        assert compile_calls == 1

        # Simulate Lobby / non-Mayhem transition closing the OCR worker
        await worker.aclose()
        assert not first_dir.exists()
        assert worker._tmp_dir is None
        assert worker._swift_script is None
        assert worker._compiled_bin is None
        assert worker._compile_attempted is False

        # Second aclose() is cleanly idempotent
        await worker.aclose()

        # Transitioning into a brand-new ARAM: Mayhem match recovers cleanly
        lines2, col2 = await worker.capture_and_ocr()
        assert col2 is None
        assert len(lines2) == 1 and lines2[0].text == "Scopier Weapons"
        assert worker._tmp_dir is not None and worker._tmp_dir.is_dir()
        assert worker._tmp_dir != first_dir
        assert worker._swift_script is not None and worker._swift_script.is_file()
        assert compile_calls == 2

        # External OS tmp cleanup without aclose() also self-heals
        second_dir = worker._tmp_dir
        shutil.rmtree(second_dir)
        assert not second_dir.exists()
        lines3, _ = await worker.capture_and_ocr()
        assert len(lines3) == 1 and lines3[0].text == "Scopier Weapons"
        assert worker._tmp_dir is not None and worker._tmp_dir.is_dir()
        assert compile_calls == 3
    finally:
        await worker.aclose()


def test_ranged_mages_counted_without_false_positive_melee_ap():
    ddragon = DataDragonService()

    # Core ranged control/burst mages must all count as ranged enemies
    five_mages = ["Orianna", "Syndra", "Viktor", "Brand", "Veigar"]
    mage_counts = count_enemy_comp_traits(five_mages, ddragon)
    assert mage_counts["ranged"] == 5

    more_ranged_mages = ["Ahri", "Anivia", "Azir", "Taliyah", "Malzahar"]
    assert count_enemy_comp_traits(more_ranged_mages, ddragon)["ranged"] == 5

    # Melee AP assassins/skirmishers/bruisers must NOT be falsely counted as ranged
    melee_ap_a = ["Sylas", "Fizz", "Diana", "Kassadin", "Ekko"]
    melee_ap_b = ["Katarina", "Akali", "Gwen", "Mordekaiser", "Rumble"]
    assert count_enemy_comp_traits(melee_ap_a, ddragon)["ranged"] == 0
    assert count_enemy_comp_traits(melee_ap_b, ddragon)["ranged"] == 0

    # Live-refreshed non-core Data Dragon entries: pure "mage" counts, melee ("assassin"/"fighter"+"mage") does not
    ddragon._register(
        ChampionInfo(
            champion_id=9901,
            key="PureMageLive",
            name="Pure Mage Live",
            roles=(),
            damage_type="AP",
            traits=("mage",),
            icon_url="",
        )
    )
    ddragon._register(
        ChampionInfo(
            champion_id=9902,
            key="MeleeApFighterLive",
            name="Melee AP Fighter Live",
            roles=(),
            damage_type="AP",
            traits=("fighter", "mage"),
            icon_url="",
        )
    )
    ddragon._register(
        ChampionInfo(
            champion_id=9903,
            key="MeleeApAssassinLive",
            name="Melee AP Assassin Live",
            roles=(),
            damage_type="AP",
            traits=("assassin", "mage"),
            icon_url="",
        )
    )
    assert count_enemy_comp_traits(["Pure Mage Live"], ddragon)["ranged"] == 1
    assert count_enemy_comp_traits(["Melee AP Fighter Live", "Melee AP Assassin Live"], ddragon)["ranged"] == 0

    # Live Client Data parser + evaluate_augment_offer reflect 5 ranged mages
    live_payload = {
        "activePlayer": {"level": 7, "riotId": "Hero#NA1"},
        "allPlayers": [
            {"championName": "Jinx", "riotId": "Hero#NA1", "team": "ORDER"},
            *[{"championName": nm, "riotId": f"E{i}#NA1", "team": "CHAOS"} for i, nm in enumerate(five_mages)],
        ],
        "gameData": {"gameMode": "KIWI", "gameTime": 210.0, "mapNumber": 12},
    }
    live = parse_live_client_payload(live_payload, ddragon=ddragon)
    assert live.enemy_ranged_count == 5

    cat = [
        AramAugmentInfo(
            id=1,
            name="Scopier Weapons",
            description="Gain 100 bonus Attack Range.",
            rarity="gold",
            tier=1,
            strength_score=84.0,
            popular=4.0,
        ),
        AramAugmentInfo(
            id=2,
            name="Bread And Jam",
            description="W gains 200 Ability Haste.",
            rarity="gold",
            tier=3,
            strength_score=55.0,
            popular=2.0,
        ),
    ]
    ev = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=cat,
        offered=["Scopier Weapons", "Bread And Jam"],
        rarity="gold",
        enemy_champions=five_mages,
    )
    assert "vs 5 Ranged/Poke" in ev.context_summary
    sw = next(o for o in ev.ranked_options if o.name == "Scopier Weapons")
    assert sw.matchup_delta >= 4.0


@pytest.mark.asyncio
async def test_overlay_rarity_reset_and_manual_source_prevents_ocr_echo(tmp_path):
    app = _make_offline_app(tmp_path)
    state = app.state.container

    catalog = [
        AramAugmentInfo(id=1, name="Deft", description="Gain Attack Speed.", rarity="silver", tier=1, strength_score=84.0, popular=4.0),
        AramAugmentInfo(id=2, name="Shrink Ray", description="Attacks reduce enemy damage.", rarity="silver", tier=2, strength_score=70.0, popular=2.5),
        AramAugmentInfo(id=3, name="Light Warden", description="Small shield.", rarity="silver", tier=3, strength_score=55.0, popular=1.5),
        AramAugmentInfo(id=4, name="Scopier Weapons", description="Gain 100 Attack Range.", rarity="gold", tier=0, strength_score=94.0, popular=5.0),
        AramAugmentInfo(id=5, name="Recursion", description="Gain 60 Ability Haste.", rarity="gold", tier=1, strength_score=82.0, popular=3.5),
        AramAugmentInfo(id=6, name="Bread And Jam", description="W gains Ability Haste.", rarity="gold", tier=3, strength_score=56.0, popular=2.0),
    ]

    async def fake_augments(**_kwargs):
        return list(catalog), "opgg_live"

    state.opgg.get_champion_mayhem_augments = fake_augments  # type: ignore[method-assign]
    state.overlay_state.champion_name = "Jinx"

    async def trigger_silver_ocr():
        scan = ScreenScanResult(
            ok=True,
            backend="windows_winrt_ocr",
            screen_detected=True,
            slots=["Deft", "Shrink Ray", "Light Warden"],
            detected_rarity="silver",
            confidence=0.94,
            matched_count=3,
            ui_marker_detected=True,
        )
        await state._process_ocr_scan_result(scan, manual_trigger=True)
        assert state.overlay_state.source == "auto_ocr"
        assert state.overlay_state.rarity == "silver"

    # 1. pick_slot resets stale rarity to "auto" so next round's Gold cards aren't evaluated as Silver
    await trigger_silver_ocr()
    await state.apply_overlay_action(
        MayhemOverlayActionRequest(action="pick_slot", slot_index=0, augment_name="Deft")
    )
    assert state.overlay_state.source == "picked"
    assert state.overlay_state.rarity == "auto"
    await state.apply_overlay_action(
        MayhemOverlayActionRequest(
            action="set_slots",
            offered=["Scopier Weapons", "Recursion", "Bread And Jam"],
        )
    )
    assert state.overlay_state.source == "manual"
    assert state.overlay_state.evaluation is not None
    assert state.overlay_state.evaluation.active_rarity == "gold"

    # 2. refresh_slot switches source from "auto_ocr" -> "manual"
    await trigger_silver_ocr()
    await state.apply_overlay_action(MayhemOverlayActionRequest(action="refresh_slot", slot_index=1))
    assert state.overlay_state.source == "manual"
    assert state.overlay_state.refreshes_available == [True, False, True]

    # 3. set_slots switches source from "auto_ocr" -> "manual"
    await trigger_silver_ocr()
    await state.apply_overlay_action(
        MayhemOverlayActionRequest(action="set_slots", offered=["Deft", "", "Light Warden"])
    )
    assert state.overlay_state.source == "manual"

    # 4. set_picked switches source from "auto_ocr" -> "manual"
    await trigger_silver_ocr()
    await state.apply_overlay_action(
        MayhemOverlayActionRequest(action="set_picked", picked_augments=["Deft"])
    )
    assert state.overlay_state.source == "manual"

    # 5. clear_offer resets rarity to "auto" AND sets source to "manual"
    await trigger_silver_ocr()
    await state.apply_overlay_action(MayhemOverlayActionRequest(action="clear_offer"))
    assert state.overlay_state.rarity == "auto"
    assert state.overlay_state.source == "manual"
    assert state.overlay_state.offered == ["", "", ""]

    # 6. Manual POST /api/mayhem/evaluate switches source from "auto_ocr" -> "manual"
    with TestClient(app) as client:
        await trigger_silver_ocr()
        resp = client.post(
            "/api/mayhem/evaluate",
            json={
                "champion_name": "Jinx",
                "offered": ["Scopier Weapons", "Recursion", "Bread And Jam"],
                "rarity": "gold",
            },
        )
        assert resp.status_code == 200
        assert state.overlay_state.source == "manual"


def test_champion_traits_forwarded_and_explicit_zero_enemy_counts_preserved(tmp_path, monkeypatch):
    import draftsage.api.app as app_module

    cat = [
        AramAugmentInfo(
            id=1,
            name="Giant Slayer",
            description="Deal bonus armor penetration damage vs max health tanks.",
            rarity="gold",
            tier=2,
            strength_score=72.0,
            popular=3.0,
        ),
        AramAugmentInfo(
            id=2,
            name="Morello Curse",
            description="Attacks and spells inflict Grievous Wounds to reduce healing received.",
            rarity="gold",
            tier=2,
            strength_score=72.0,
            popular=2.5,
        ),
        AramAugmentInfo(
            id=3,
            name="Draw Your Sword",
            description="Become Melee, gain bonus AD, Health, Move Speed, and Attack Speed.",
            rarity="prismatic",
            tier=2,
            strength_score=70.0,
            popular=2.0,
        ),
    ]

    # Direct evaluate_augment_offer: omitted counts still derive from enemy_champions
    derived = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=cat,
        offered=["Giant Slayer", "Morello Curse"],
        enemy_champions=["Ornn", "Leona", "Cho'Gath"],
    )
    assert "vs 3 Tanks" in derived.context_summary
    gs_derived = next(o for o in derived.ranked_options if o.name == "Giant Slayer")
    assert gs_derived.matchup_delta >= 6.0

    # Explicit enemy_tank_count=0 MUST NOT be overwritten back to 3, while omitted counts still derive!
    explicit_zero_partial = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=cat,
        offered=["Giant Slayer", "Morello Curse"],
        enemy_champions=["Ornn", "Leona", "Sion", "Soraka", "Sona"],
        enemy_tank_count=0,
    )
    assert all("Tanks" not in chip for chip in explicit_zero_partial.context_summary)
    assert "vs 2 Healers" in explicit_zero_partial.context_summary
    gs_zero = next(o for o in explicit_zero_partial.ranked_options if o.name == "Giant Slayer")
    mc_derived = next(o for o in explicit_zero_partial.ranked_options if o.name == "Morello Curse")
    assert gs_zero.matchup_delta == 0.0
    assert mc_derived.matchup_delta >= 4.0

    # All 4 counts explicitly set to 0 MUST stay 0 even with tank/healer/ranged enemies
    explicit_all_zero = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=cat,
        offered=["Giant Slayer", "Morello Curse"],
        enemy_champions=["Ornn", "Leona", "Soraka", "Sona", "Lux"],
        enemy_tank_count=0,
        enemy_ranged_count=0,
        enemy_assassin_dive_count=0,
        enemy_healer_count=0,
    )
    assert all("Tanks" not in chip and "Healers" not in chip for chip in explicit_all_zero.context_summary)
    assert all(o.matchup_delta == 0.0 for o in explicit_all_zero.ranked_options)

    # API & overlay paths forward state.ddragon traits for live-refreshed non-core champions
    # AND preserve explicit enemy_tank_count=0 on POST /api/mayhem/evaluate
    app = _make_offline_app(tmp_path)
    state = app.state.container
    state.ddragon._register(
        ChampionInfo(
            champion_id=9999,
            key="ArcaneTester",
            name="Arcane Tester",
            roles=(),
            damage_type="AP",
            traits=("mage", "immobile"),
            icon_url="",
        )
    )

    async def fake_augments(**_kwargs):
        return list(cat), "opgg_live"

    state.opgg.get_champion_mayhem_augments = fake_augments  # type: ignore[method-assign]

    seen_traits: list[list[str] | None] = []
    orig_eval = app_module.evaluate_augment_offer

    def spy_eval(**kwargs):
        seen_traits.append(kwargs.get("champion_traits"))
        return orig_eval(**kwargs)

    monkeypatch.setattr(app_module, "evaluate_augment_offer", spy_eval)

    with TestClient(app) as client:
        # 1. POST /api/mayhem/evaluate forwards champion_traits & preserves explicit enemy_tank_count=0
        resp = client.post(
            "/api/mayhem/evaluate",
            json={
                "champion_name": "Arcane Tester",
                "offered": ["Draw Your Sword", "Giant Slayer"],
                "player_level": 3,
                "enemy_champions": ["Ornn", "Leona", "Cho'Gath"],
                "enemy_tank_count": 0,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert seen_traits[-1] == ["mage", "immobile"]
        assert any("AP Build Profile" in chip for chip in body["context_summary"])
        assert all("Tanks" not in chip for chip in body["context_summary"])
        by_name = {o["name"]: o for o in body["ranked_options"]}
        assert by_name["Draw Your Sword"]["build_delta"] <= -6.0
        assert "-Melee Lockout" in by_name["Draw Your Sword"]["factor_tags"]
        assert by_name["Giant Slayer"]["matchup_delta"] == 0.0

        # 2. Overlay recompute path (/api/overlay/action set_slots) also forwards champion_traits
        ov_resp = client.post(
            "/api/overlay/action",
            json={
                "action": "set_slots",
                "champion_name": "Arcane Tester",
                "offered": ["Draw Your Sword", "Giant Slayer"],
            },
        )
        assert ov_resp.status_code == 200
        assert seen_traits[-1] == ["mage", "immobile"]
