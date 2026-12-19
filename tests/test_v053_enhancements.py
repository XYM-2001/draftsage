"""Tests for v0.5.3 What-If Draft Builder, Mayhem context overrides, and offline enchanter augments."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from draftsage.api.app import create_app
from draftsage.config import AppConfig, SecretStore


def _make_offline_app(tmp_path: Path):
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["statistical_fallback"]
    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "v053.db",
        start_lcu=False,
    )
    app.state.container.opgg._live_fail_until = 9999999999.0
    return app


def test_custom_blank_draft_and_board_editing(tmp_path: Path):
    app = _make_offline_app(tmp_path)
    with TestClient(app) as client:
        scenarios = client.get("/api/simulator/scenarios").json()["scenarios"]
        ids = {s["scenario_id"] for s in scenarios}
        assert "custom_blank_draft" in ids

        sel = client.post(
            "/api/simulator/select",
            json={"scenario_id": "custom_blank_draft", "step_index": 0, "auto_recommend": False},
        )
        assert sel.status_code == 200
        draft = sel.json()["draft_state"]
        assert draft["source"] == "simulator"
        assert all(not s["champion_name"] for s in draft["my_team"])
        assert all(not s["champion_name"] for s in draft["their_team"])

        # Edit an enemy slot & verify auto-recompute produces recommendations
        slot_res = client.post(
            "/api/draft/board/slot",
            json={"team": "their", "cell_id": 7, "champion_name": "Sylas", "auto_recommend": True},
        )
        assert slot_res.status_code == 200
        assert slot_res.json()["draft_state"]["their_team"][2]["champion_name"] == "Sylas"
        assert slot_res.json()["latest_recommendation"] is not None

        # Add and remove a ban
        ban_add = client.post(
            "/api/draft/board/ban",
            json={"team": "my", "champion_name": "Zed", "action": "add", "auto_recommend": True},
        )
        assert ban_add.status_code == 200
        assert any(b["champion_name"] == "Zed" for b in ban_add.json()["draft_state"]["my_bans"])

        ban_rm = client.post(
            "/api/draft/board/ban",
            json={"team": "my", "champion_name": "Zed", "action": "remove", "auto_recommend": True},
        )
        assert ban_rm.status_code == 200
        assert not any(b["champion_name"] == "Zed" for b in ban_rm.json()["draft_state"]["my_bans"])

        # Switch to ARAM: Mayhem and exercise bench add / swap_self / remove
        aram = client.post(
            "/api/simulator/select",
            json={"scenario_id": "aram_mayhem_augments", "step_index": 0, "auto_recommend": False},
        )
        assert aram.status_code == 200

        add_res = client.post(
            "/api/draft/board/bench",
            json={"champion_name": "Soraka", "action": "add", "auto_recommend": True},
        )
        assert add_res.status_code == 200
        assert any(b["champion_name"] == "Soraka" for b in add_res.json()["draft_state"]["bench_champions"])

        swap_res = client.post(
            "/api/draft/board/bench",
            json={"champion_name": "Soraka", "action": "swap_self", "auto_recommend": True},
        )
        assert swap_res.status_code == 200
        self_slot = next(s for s in swap_res.json()["draft_state"]["my_team"] if s["is_self"])
        assert self_slot["champion_name"] == "Soraka"

        rm_res = client.post(
            "/api/draft/board/bench",
            json={"champion_name": "Ezreal", "action": "remove", "auto_recommend": True},
        )
        assert rm_res.status_code == 200
        assert not any(b["champion_name"] == "Ezreal" for b in rm_res.json()["draft_state"]["bench_champions"])


def test_mayhem_evaluate_explicit_threat_overrides(tmp_path: Path):
    app = _make_offline_app(tmp_path)
    with TestClient(app) as client:
        res = client.post(
            "/api/mayhem/evaluate",
            json={
                "champion_name": "Ahri",
                "offered": ["Eureka", "Jeweled Gauntlet", "Recursion"],
                "player_level": 15,
                "build_archetype": "ap_caster",
                "enemy_tank_count": 2,
                "enemy_ranged_count": 3,
                "enemy_assassin_dive_count": 2,
                "enemy_healer_count": 2,
            },
        )
        assert res.status_code == 200
        body = res.json()
        ctx = body["context_summary"]
        assert "Lvl 15 (Late)" in ctx
        assert "AP Build" in ctx
        assert "vs 2 Tanks" in ctx
        assert "vs 3 Ranged/Poke" in ctx
        assert "vs 2 Dive" in ctx
        assert "vs 2 Healers" in ctx


def test_offline_opgg_mayhem_sona_uses_enchanter_augments(tmp_path: Path):
    app = _make_offline_app(tmp_path)
    with TestClient(app) as client:
        res = client.get("/api/opgg/meta?game_mode=aram_mayhem&role=ARAM")
        assert res.status_code == 200
        rows = res.json()["champions"]
        sona = next(r for r in rows if r["champion_name"] == "Sona")
        aug_names = {a["name"] for a in sona["top_augments"]}
        assert aug_names & {"Eureka", "Recursion", "First-Aid Kit"}
        assert "Dashing" not in aug_names
        assert "Goliath" not in aug_names
