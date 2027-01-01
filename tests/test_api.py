"""End-to-end FastAPI REST & WebSocket integration tests for DraftSage."""

from __future__ import annotations

from fastapi.testclient import TestClient

from draftsage.api.app import create_app
from draftsage.config import AppConfig, SecretStore


def _make_test_client(tmp_path) -> TestClient:
    cfg = AppConfig()
    cfg.lcu.enabled = False
    cfg.llm.provider_order = ["antigravity_cli", "gemini_api", "statistical_fallback"]
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline-test"
    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "test_cache.db",
        start_lcu=False,
    )
    return TestClient(app)


def test_health_bootstrap_and_compliance_endpoint(tmp_path):
    with _make_test_client(tmp_path) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        boot = client.get("/api/bootstrap")
        assert boot.status_code == 200
        body = boot.json()
        assert body["draft_state"]["anonymized"] is True
        assert len(body["simulator_scenarios"]) >= 3
        assert "isn't endorsed by Riot Games" in body["legal_disclaimer"]

        comp = client.get("/api/compliance/report")
        assert comp.status_code == 200
        report = comp.json()
        assert report["passed"] is True
        assert report["passed_count"] == report["total_count"]


def test_websocket_auto_push_on_simulator_turn_and_simulated_failover(tmp_path):
    with _make_test_client(tmp_path) as client:
        with client.websocket_connect("/ws/draft") as ws:
            init_msg = ws.receive_json()
            assert init_msg["type"] == "draft_state"
            init_prov = ws.receive_json()
            assert init_prov["type"] == "provider_status"
            init_live = ws.receive_json()
            assert init_live["type"] == "live_game_state"
            init_clr = ws.receive_json()
            assert init_clr["type"] == "recommendation_cleared"

            # Give gemini_api an offline local relay URL so a remote provider is eligible
            # and simulated Antigravity exhaustion executes the full two-stage failover chain.
            client.app.state.container.config.llm.providers["gemini_api"].base_url = "http://127.0.0.1:1/offline"
            # Enable simulated Antigravity exhaustion
            sim_resp = client.post(
                "/api/providers/simulate-exhaustion",
                json={"exhausted": True},
            )
            assert sim_resp.status_code == 200
            status_msg = ws.receive_json()
            assert status_msg["type"] == "provider_status"

            # Jump directly to Mid Pick Turn (Step 2) -> must push instant non-LLM FIRST,
            # then run background LLM chain and push failover + finalized answer over WS!
            step_resp = client.post(
                "/api/simulator/select",
                json={"scenario_id": "mid_ranked_draft", "step_index": 2, "auto_recommend": True},
            )
            assert step_resp.status_code == 200
            payload = step_resp.json()
            rec = payload["latest_recommendation"]
            assert rec is not None
            assert rec["turn_type"] == "pick"
            assert rec["auto_pushed"] is True
            assert rec["provider_used"] == "instant_opgg_engine"
            assert rec["is_preliminary"] is True
            assert len(rec["recommendations"]) >= 3

            # Drain WS events to verify BOTH Stage 1 instant push AND Stage 2 background failover + AI push!
            seen_types = set()
            pushed_recs = []
            failover_events = []
            for _ in range(10):
                msg = ws.receive_json()
                seen_types.add(msg["type"])
                if msg["type"] == "recommendation_pushed":
                    pushed_recs.append(msg["payload"])
                elif msg["type"] == "provider_failover":
                    failover_events.append(msg["payload"])
                if (
                    "provider_failover" in seen_types
                    and any(not r.get("is_preliminary") for r in pushed_recs)
                ):
                    break
            assert "draft_state" in seen_types
            assert "provider_failover" in seen_types
            assert "recommendation_pushed" in seen_types
            assert any(r.get("is_preliminary") is True for r in pushed_recs)
            final_rec = next(r for r in pushed_recs if not r.get("is_preliminary"))
            assert any(
                evt["from_provider"] == "antigravity_cli"
                and evt["reason"] == "simulated_quota_exhausted"
                for evt in (final_rec.get("failover_events") or failover_events)
            )


def test_opgg_meta_leaderboard_and_interactive_board_editing(tmp_path):
    with _make_test_client(tmp_path) as client:
        # 1. OP.GG meta endpoint must return win-rate-sorted champions (WR > Tier)
        meta_resp = client.get("/api/opgg/meta?role=MIDDLE")
        assert meta_resp.status_code == 200
        meta = meta_resp.json()
        assert meta["ranking_priority"] == "win_rate"
        wrs = [c["win_rate"] for c in meta["champions"]]
        assert wrs == sorted(wrs, reverse=True)
        assert meta["champions"][0]["win_rate_rank"] == 1

        # 2. Switch role to TOP and edit Enemy Top + Jungle picks -> updates enemy_comp & recommendations
        role_resp = client.post("/api/draft/role", json={"role": "TOP", "auto_recommend": True})
        assert role_resp.status_code == 200
        assert role_resp.json()["draft_state"]["local_role"] == "TOP"

        slot_resp = client.post(
            "/api/draft/board/slot",
            json={"team": "their", "cell_id": 5, "champion_name": "Jax", "auto_recommend": True},
        )
        assert slot_resp.status_code == 200
        body = slot_resp.json()
        assert any(s["champion_name"] == "Jax" for s in body["draft_state"]["their_team"])
        assert "Jax" in body["latest_recommendation"]["board_picks_considered"]["enemies_revealed"]

        # 3. Add and remove a ban -> excluded from recommendations while banned
        ban_add = client.post(
            "/api/draft/board/ban",
            json={"team": "their", "champion_name": "Malphite", "action": "add", "auto_recommend": True},
        )
        assert ban_add.status_code == 200
        rec_names = [r["champion_name"] for r in ban_add.json()["latest_recommendation"]["recommendations"]]
        assert "Malphite" not in rec_names


def test_save_secrets_to_env_preserves_comments_and_filters_allowed_keys(tmp_path):
    from draftsage.config import save_secrets_to_env

    env_file = tmp_path / ".env"
    env_file.write_text("# Keep comment\nGEMINI_API_KEY=\nDRAFTSAGE_PORT=8765\n", encoding="utf-8")

    save_secrets_to_env(
        {
            "GEMINI_API_KEY": "test-gemini-value",
            "RIOT_API_KEY": "test-riot-value",
            "DISALLOWED_VAR": "should-not-be-written",
        },
        env_path=env_file,
    )
    content = env_file.read_text(encoding="utf-8")
    assert "# Keep comment" in content
    assert "DRAFTSAGE_PORT=8765" in content
    assert "GEMINI_API_KEY=test-gemini-value" in content
    assert "RIOT_API_KEY=test-riot-value" in content
    assert "DISALLOWED_VAR" not in content


def test_defaults_to_live_standby_and_syncs_actual_lcu_gameflow_phases(tmp_path, monkeypatch):
    from draftsage.services import lcu_watcher

    with _make_test_client(tmp_path) as client:
        # 1. Default startup must be real live standby (never fake Simulator picks!)
        boot = client.get("/api/bootstrap").json()
        draft = boot["draft_state"]
        assert draft["source"] == "idle"
        assert draft["lcu_connected"] is False
        assert draft["gameflow_phase"] == "Offline"
        assert draft["is_my_turn"] is False
        assert all(not s["champion_name"] and not s["intent_champion_name"] for s in draft["my_team"])
        assert all(not s["champion_name"] for s in draft["their_team"])
        assert draft["my_bans"] == [] and draft["their_bans"] == []

        # 2. Simulate League Client open in Lobby -> /api/draft/live reflects real Lobby phase
        fake_lockfile = lcu_watcher.LockfileInfo("LeagueClient", 1234, 29999, "secret-token", "https")
        monkeypatch.setattr(lcu_watcher, "discover_lockfile", lambda _p="": fake_lockfile)

        async def fake_get(self, path: str):
            if path == "/lol-gameflow/v1/gameflow-phase":
                return "Lobby"
            return None

        monkeypatch.setattr(lcu_watcher.ReadOnlyLcuClient, "get", fake_get)

        live_resp = client.post("/api/draft/live")
        assert live_resp.status_code == 200
        live_draft = live_resp.json()["draft_state"]
        assert live_draft["source"] == "lcu"
        assert live_draft["lcu_connected"] is True
        assert live_draft["gameflow_phase"] == "Lobby"
        assert live_draft["is_my_turn"] is False
        assert live_resp.json()["latest_recommendation"] is None


def test_stability_edge_cases_expired_riot_key_stale_lockfile_corrupt_cache(tmp_path, monkeypatch):
    import sqlite3
    from draftsage.services import lcu_watcher, riot_api
    from draftsage.services.cache import SqliteCache
    from draftsage.services.ddragon import DataDragonService

    # 1. Corrupted SQLite cache row self-heals instead of throwing JSONDecodeError
    cache = SqliteCache(tmp_path / "corrupt.db")
    with sqlite3.connect(str(tmp_path / "corrupt.db")) as conn:
        conn.execute(
            "INSERT INTO cache_entries (cache_key, value_json, expires_at, updated_at) VALUES (?, ?, ?, ?)",
            ("broken-key", "{not-valid-json", 9999999999.0, 1.0),
        )
        conn.commit()
    assert cache.get("broken-key") is None

    # 2. Practice Tool / null-field LCU champ select payload never crashes parser
    dd = DataDragonService()
    minimal = lcu_watcher.parse_champ_select_session(
        {
            "localPlayerCellId": 0,
            "actions": None,
            "bans": None,
            "myTeam": [{"cellId": 0, "championId": -1, "assignedPosition": None}],
            "theirTeam": [],
            "timer": None,
        },
        ddragon=dd,
    )
    assert minimal.anonymized is True
    assert minimal.is_my_turn is False

    # 3. Startup survives expired RIOT_API_KEY (HTTP 403) without crashing FastAPI lifespan
    async def fail_riot_profile(self, *args, **kwargs):
        raise riot_api.RiotApiError("Riot API authentication failed (HTTP 403).")

    monkeypatch.setattr(riot_api.RiotApiClient, "get_player_profile", fail_riot_profile)
    with _make_test_client(tmp_path) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        boot = client.get("/api/bootstrap")
        assert boot.status_code == 200
        assert boot.json()["player_profile"]["data_source"] == "demo_profile"

        # 4. Stale lockfile on port 11111 fails over cleanly to live candidate on port 22222
        stale = lcu_watcher.LockfileInfo("LeagueClient", 1, 11111, "old", "https")
        live = lcu_watcher.LockfileInfo("LeagueClient", 2, 22222, "live-tok", "https")
        monkeypatch.setattr(lcu_watcher, "discover_lockfile", lambda _p="": stale)
        monkeypatch.setattr(lcu_watcher, "discover_lockfile_candidates", lambda _p="": [stale, live])

        async def mock_lcu_get(self, path: str):
            if self.lockfile.port == 11111:
                raise ConnectionError("Stale lockfile port refused")
            if path == "/lol-gameflow/v1/gameflow-phase":
                return "Matchmaking"
            return None

        monkeypatch.setattr(lcu_watcher.ReadOnlyLcuClient, "get", mock_lcu_get)
        res = client.post("/api/draft/live")
        assert res.status_code == 200
        assert res.json()["draft_state"]["lcu_connected"] is True
        assert res.json()["draft_state"]["gameflow_phase"] == "Matchmaking"



