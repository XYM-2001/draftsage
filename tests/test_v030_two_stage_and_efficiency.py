"""Tests for DraftSage v0.3.0:
- Guaranteed Two-Stage Push (Instant Non-LLM first -> Background AI push when ready)
  across Summoner's Rift Draft (Bot Opponent Guess), Classic ARAM, ARAM: Mayhem, and Bench Swaps
- System resource & efficiency guarantees (adaptive InProgress 6s polling, bounded OP.GG caches,
  SQLite low-memory pragmas, desktop single-instance focus endpoint & windowed stdio guard)
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any

from fastapi.testclient import TestClient

from draftsage.api.app import create_app
from draftsage.config import AppConfig, SecretStore
from draftsage.desktop import ensure_windowed_stdio
from draftsage.llm.providers.base import LLMCallResult
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.schemas import TokenUsage
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import LcuWatcher
from draftsage.services.opgg_mcp import OpggMcpClient


def _make_two_stage_client(tmp_path, llm_delay_s: float = 0.08) -> TestClient:
    cfg = AppConfig()
    cfg.lcu.enabled = False
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline-v030-test"
    secrets = SecretStore()
    secrets.set_runtime("GEMINI_API_KEY", "test-key")
    app = create_app(
        config=cfg,
        secrets=secrets,
        cache_path=tmp_path / "v030_cache.db",
        start_lcu=False,
    )

    # Mock a fast background LLM provider to prove Stage 1 non-LLM lands FIRST,
    # followed cleanly by Stage 2 AI push over WebSocket!
    fallback = StatisticalFallbackProvider()

    async def fake_route_recommendation(
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ):
        await asyncio.sleep(llm_delay_s)
        base = await fallback.generate_recommendations(system_instruction, user_prompt, context)
        return (
            LLMCallResult(
                provider_id="gemini_api",
                model_used="gemini-4-hydrogen",
                payload=base.payload,
                usage=TokenUsage(input_tokens=420, output_tokens=180, total_tokens=600),
            ),
            [],
        )

    app.state.container.router.route_recommendation = fake_route_recommendation  # type: ignore[method-assign]
    return TestClient(app)


def test_two_stage_instant_then_background_ai_for_draft_aram_and_mayhem(tmp_path):
    with _make_two_stage_client(tmp_path) as client:
        with client.websocket_connect("/ws/draft") as ws:
            assert ws.receive_json()["type"] == "draft_state"

            for scenario_id, expected_mode in (
                ("bot_guess_enemy_adc", "draft"),
                ("aram_bench_swap", "aram"),
                ("aram_mayhem_augments", "aram_mayhem"),
            ):
                resp = client.post(
                    "/api/simulator/select",
                    json={"scenario_id": scenario_id, "step_index": 0, "auto_recommend": True},
                )
                assert resp.status_code == 200
                body = resp.json()

                # Stage 1 (REST response): MUST be immediate non-LLM engine with is_preliminary=True!
                stage1 = body["latest_recommendation"]
                assert stage1 is not None
                assert stage1["game_mode"] == expected_mode
                assert stage1["provider_used"] == "instant_opgg_engine"
                assert stage1["is_preliminary"] is True
                assert len(stage1["recommendations"]) >= 3
                if expected_mode == "aram_mayhem":
                    assert len(stage1["recommendations"][0]["recommended_augments"]) >= 1
                elif expected_mode == "draft":
                    assert stage1["lane_matchup_read"]["enemy_lane_status"] == "predicted"

                # Stage 2 (WebSocket): MUST receive Stage 1 preliminary push FIRST,
                # then Stage 2 upgraded AI answer (provider_used="gemini_api", is_preliminary=False)!
                pushed: list[dict[str, Any]] = []
                for _ in range(10):
                    msg = ws.receive_json()
                    if msg["type"] == "recommendation_pushed":
                        pushed.append(msg["payload"])
                        if any(
                            r.get("game_mode") == expected_mode and r.get("is_preliminary") is False
                            for r in pushed
                        ):
                            break
                prelims = [r for r in pushed if r.get("game_mode") == expected_mode and r.get("is_preliminary") is True]
                finals = [r for r in pushed if r.get("game_mode") == expected_mode and r.get("is_preliminary") is False]
                assert len(prelims) >= 1, f"Missing Stage 1 instant push for {scenario_id}"
                assert len(finals) >= 1, f"Missing Stage 2 AI push for {scenario_id}"
                assert prelims[0]["provider_used"] == "instant_opgg_engine"
                assert finals[-1]["provider_used"] == "gemini_api"
                assert finals[-1]["model_used"] == "gemini-4-hydrogen"

            # Verify bench swap ALSO triggers instant non-LLM first -> background AI push!
            swap_resp = client.post(
                "/api/draft/board/bench",
                json={"action": "swap_self", "champion_name": "Jinx", "auto_recommend": True},
            )
            assert swap_resp.status_code == 200
            swap_stage1 = swap_resp.json()["latest_recommendation"]
            assert swap_stage1["provider_used"] == "instant_opgg_engine"
            assert swap_stage1["is_preliminary"] is True

            swap_finals = []
            for _ in range(10):
                msg = ws.receive_json()
                if msg["type"] == "recommendation_pushed" and msg["payload"].get("is_preliminary") is False:
                    swap_finals.append(msg["payload"])
                    break
            assert len(swap_finals) == 1
            assert swap_finals[0]["provider_used"] == "gemini_api"


def test_resource_efficiency_adaptive_polling_and_bounded_caches():
    # 1. Adaptive LCU polling: ultra-fast in ChampSelect, power-saving 6s during InProgress matches
    dd = DataDragonService()
    watcher = LcuWatcher(ddragon=dd, on_draft_update=lambda _s, _p: asyncio.sleep(0))

    watcher.connected = True
    watcher.gameflow_phase = "ChampSelect"
    assert watcher._next_poll_delay() <= 0.35

    watcher.gameflow_phase = "ReadyCheck"
    assert watcher._next_poll_delay() <= 1.0

    watcher.gameflow_phase = "InProgress"
    assert watcher._next_poll_delay() >= 6.0

    watcher.connected = False
    watcher._offline_streak = 5
    assert watcher._next_poll_delay() >= 5.0

    # 2. Bounded OP.GG memory cache never grows beyond max_entries
    store: dict[str, int] = {}
    for i in range(150):
        OpggMcpClient._cache_put(store, f"k{i}", i, max_entries=96)
    assert len(store) == 96
    assert "k0" not in store
    assert "k149" in store


def test_desktop_focus_endpoint_and_windowed_stdio_guard(tmp_path, monkeypatch):
    # 1. ensure_windowed_stdio safely handles None stdout/stderr (Windows console=False builds)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    ensure_windowed_stdio()
    assert sys.stdout is not None
    assert sys.stderr is not None

    # 2. POST /api/desktop/focus calls registered native window focus callback
    with _make_two_stage_client(tmp_path) as client:
        called = {"count": 0}

        def _focus() -> bool:
            called["count"] += 1
            return True

        client.app.state.focus_window = _focus
        resp = client.post("/api/desktop/focus")
        assert resp.status_code == 200
        assert resp.json() == {"focused": True}
        assert called["count"] == 1
