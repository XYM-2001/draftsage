"""Adversarial deep-dive edge-case test suite (v0.3.1 sanity & hardening).

Covers:
- OP.GG MCP concurrent initialize locking & expired Mcp-Session-Id auto-recovery
- Stale background LLM cancellation across non-turn transitions & Live Sync exit
- Provider exhaustion cooldown auto-reset when saving fresh API keys
- Riot Compliance sanitizer under adversarial LLM output (forbidden text, banned/duplicate picks)
- Extreme late-draft (>= 3 legal picks even when nearly an entire lane is banned/picked)
- ARAM / ARAM: Mayhem 0-bench lobbies, duplicate teammate swap guard, offline Tahm Kench, bench cap
- SPA path traversal guard, live LCU read-only board edit lock, invalid role normalization
- Malformed/corrupt LCU payloads, Riot API non-numeric Retry-After & None gameDuration, corrupt config.yaml
- Markdown-fenced & malformed JSON resilience in GeminiApiProvider & OpenAICompatibleProvider
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from draftsage.agent.draft_agent import DraftAdvisorAgent
from draftsage.api.app import create_app
from draftsage.compliance.policy import anonymize_champ_select_session
from draftsage.config import (
    AppConfig,
    ProviderConfig,
    SecretStore,
    load_config,
    save_config,
    save_secrets_to_env,
)
from draftsage.llm.providers.base import LLMCallResult, LLMProvider, ProviderUnavailableError
from draftsage.llm.providers.gemini_api import GeminiApiProvider
from draftsage.llm.providers.openai_compat import OpenAICompatibleProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import ChampionRecommendation, DraftRecommendationPayload, TokenUsage
from draftsage.services.ddragon import DataDragonService
from draftsage.services.draft_simulator import DraftSimulator
from draftsage.services.lcu_watcher import parse_champ_select_session
from draftsage.services.opgg_mcp import OpggMcpClient
from draftsage.services.riot_api import RiotApiClient, RiotApiError, build_demo_player_profile


class _SlowMockProvider(LLMProvider):
    """Simulates a slow background LLM so cancellation & race safety can be verified."""

    provider_id = "gemini_api"
    display_name = "Slow Mock Gemini"

    def __init__(self, delay: float = 0.35) -> None:
        self.delay = delay
        self.started = asyncio.Event()
        self.completed = 0
        self.cancelled = 0

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "Ready (mock)")

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        self.started.set()
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        self.completed += 1
        payload = DraftRecommendationPayload(
            turn_type="pick",
            strategic_summary="Slow mock AI answer.",
            team_comp_gap="Balanced.",
            recommendations=[
                ChampionRecommendation(rank=1, champion_name="Galio", tag="Hard Counter", confidence_score=91, rationale="Good pick.", tradeoff="Melee."),
                ChampionRecommendation(rank=2, champion_name="Vex", tag="Top Win Rate", confidence_score=88, rationale="Good pick.", tradeoff="Immobile."),
                ChampionRecommendation(rank=3, champion_name="Orianna", tag="Team Synergy", confidence_score=85, rationale="Good pick.", tradeoff="Scaling."),
            ],
        )
        return LLMCallResult(payload=payload, provider_id=self.provider_id, model_used="mock-gemini", usage=TokenUsage(total_tokens=100))


class _AdversarialHallucinatingProvider(LLMProvider):
    """Returns banned champs, duplicates, and forbidden 'augment win rate' text to test compliance sanitizer."""

    provider_id = "gemini_api"
    display_name = "Adversarial Mock LLM"

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "Ready (mock)")

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        payload = DraftRecommendationPayload(
            turn_type="pick",
            strategic_summary="Pick this for the highest augment win rate and estimated mmr boost!",
            team_comp_gap="Track enemy ult timer for free wins.",
            recommendations=[
                ChampionRecommendation(rank=1, champion_name="Darius", tag="Banned Leak", confidence_score=95, rationale="Already banned.", tradeoff="Illegal."),
                ChampionRecommendation(rank=2, champion_name="Orianna", tag="Duplicate", confidence_score=90, rationale="Has huge augment win rate.", tradeoff="Policy violation."),
                ChampionRecommendation(rank=3, champion_name="Orianna", tag="Duplicate 2", confidence_score=89, rationale="Duplicate champ.", tradeoff="Dup."),
            ],
        )
        return LLMCallResult(payload=payload, provider_id=self.provider_id, model_used="adversarial-mock", usage=TokenUsage(total_tokens=50))


# 1. OP.GG MCP Concurrency Lock & Expired Session Auto-Recovery
@pytest.mark.asyncio
async def test_opgg_mcp_concurrent_init_serialized_and_expired_session_recovers() -> None:
    init_calls = 0
    tool_calls = 0
    expired_once = False
    active_sid = "sid-initial-1"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal init_calls, tool_calls, expired_once, active_sid
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        if method == "initialize":
            init_calls += 1
            active_sid = f"sid-session-{init_calls}"
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": active_sid, "Content-Type": "application/json"},
                json={"jsonrpc": "2.0", "id": body["id"], "result": {"protocolVersion": "2025-03-26"}},
            )
        if method == "tools/call":
            tool_calls += 1
            sent_sid = request.headers.get("Mcp-Session-Id")
            if sent_sid == "sid-session-1" and not expired_once and body["params"]["name"] == "trigger_expire":
                expired_once = True
                return httpx.Response(404, json={"error": "Session expired"})
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"ok": True, "sid": sent_sid})}]
                    },
                },
            )
        return httpx.Response(400)

    client = OpggMcpClient(mcp_url="https://mock.opgg.local/mcp")
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        # Fire 8 concurrent cold-start calls -> must execute ONLY ONE initialize RPC
        results = await asyncio.gather(*[client.call_tool("tool_a", {"i": i}) for i in range(8)])
        assert len(results) == 8
        assert init_calls == 1, f"Expected 1 serialized initialize call, got {init_calls}"
        assert all(r["sid"] == "sid-session-1" for r in results)

        # Now simulate OP.GG expiring session after a 35-min game (HTTP 404 on old session ID)
        recovered = await client.call_tool("trigger_expire", {})
        assert init_calls == 2, "Expected automatic re-initialize after 404 expired session"
        assert recovered["ok"] is True
        assert recovered["sid"] == "sid-session-2"
    finally:
        await client.aclose()


def test_opgg_sse_parser_handles_garbage_and_error() -> None:
    sse_with_noise = "data: not-json\n\ndata: {\"result\":{\"ok\":1}}\n"
    assert OpggMcpClient._parse_sse_json(sse_with_noise) == {"ok": 1}

    with pytest.raises(RuntimeError, match="SSE error"):
        OpggMcpClient._parse_sse_json('data: {"error":{"code":-32000,"message":"session expired"}}\n')


# 2. Stale Background LLM Cancellation on Non-Auto-Push Update & /api/draft/live
@pytest.mark.asyncio
async def test_stale_background_llm_cancelled_on_non_turn_update_and_live_exit(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    cfg.llm.providers["antigravity_cli"].enabled = False
    cfg.llm.providers["gemini_api"].enabled = True
    secrets = SecretStore()
    secrets.set_runtime("GEMINI_API_KEY", "fake-key")

    app = create_app(config=cfg, secrets=secrets, cache_path=tmp_path / "cache.db", start_lcu=False)
    state = app.state.container
    state.opgg._live_fail_until = 9999999999.0
    slow = _SlowMockProvider(delay=0.35)
    state.router.register_provider(slow)
    state.current_profile = build_demo_player_profile(state.ddragon, preferred_role="MIDDLE")

    # Select Step 0 (is_my_turn=True) -> starts background LLM
    step0 = state.simulator.select_scenario("mid_ranked_draft", 0)
    await state._handle_draft_update(step0, auto_push=True)
    await asyncio.wait_for(slow.started.wait(), timeout=2.0)
    assert state._bg_llm_task is not None

    # Immediately step to Step 1 (is_my_turn=False, auto_push=False) -> MUST cancel background LLM!
    step1 = state.simulator.select_scenario("mid_ranked_draft", 1)
    await state._handle_draft_update(step1, auto_push=False)
    await asyncio.sleep(0.45)

    assert slow.completed == 0, "Stale background LLM should have been cancelled before completing!"
    assert slow.cancelled >= 1

    # Also verify /api/draft/live cancels any in-flight simulator background LLM immediately
    slow.started.clear()
    await state._handle_draft_update(step0, auto_push=True)
    await asyncio.wait_for(slow.started.wait(), timeout=2.0)

    async def _slow_poll(*_a: Any, **_kw: Any):
        await asyncio.sleep(0.05)
        return state.lcu_watcher.latest_live_state

    state.lcu_watcher.poll_once = _slow_poll  # type: ignore[method-assign]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.post("/api/draft/live")
    assert resp.status_code == 200
    await asyncio.sleep(0.45)
    assert slow.completed == 0
    assert state.latest_recommendation is None


# 3. Saving Fresh API Key Clears Prior Exhaustion Cooldown
def test_put_config_new_api_key_clears_provider_cooldown(tmp_path: Path) -> None:
    cfg = AppConfig()
    secrets = SecretStore()
    app = create_app(config=cfg, secrets=secrets, cache_path=tmp_path / "cache.db", start_lcu=False)
    state = app.state.container

    # Simulate Gemini API hitting quota cooldown (15 min)
    state.router._mark_exhausted("gemini_api", "429 RESOURCE_EXHAUSTED", cooldown_seconds=900)
    assert state.router._is_in_cooldown("gemini_api") is True

    with TestClient(app) as client:
        resp = client.put(
            "/api/config",
            json={
                "secrets": {"GEMINI_API_KEY": "AIza-fresh-valid-key"},
                "persist": False,
                "persist_secrets": False,
            },
        )
        assert resp.status_code == 200
        assert state.router._is_in_cooldown("gemini_api") is False
        gemini_health = next(p for p in resp.json()["providers"] if p["provider_id"] == "gemini_api")
        assert gemini_health["status"] == "ready"
        assert gemini_health["cooldown_remaining_seconds"] == 0


# 4. Adversarial LLM Compliance Sanitizer (Banned, Duplicate & Forbidden Text Scrubbed)
@pytest.mark.asyncio
async def test_compliance_sanitizer_scrubs_forbidden_text_duplicates_and_banned_champs(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    cfg.llm.providers["antigravity_cli"].enabled = False
    cfg.llm.providers["gemini_api"].enabled = True
    secrets = SecretStore()
    secrets.set_runtime("GEMINI_API_KEY", "fake-key")

    ddragon = DataDragonService()
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:9/offline")
    opgg._live_fail_until = 9999999999.0
    router = LLMRouter(cfg, secrets)
    router.register_provider(_AdversarialHallucinatingProvider())
    agent = DraftAdvisorAgent(ddragon, opgg, router)

    sim = DraftSimulator(ddragon)
    draft = sim.select_scenario("mid_ranked_draft", 2)  # Darius is banned
    profile = build_demo_player_profile(ddragon, preferred_role="MIDDLE")

    rec = await agent.recommend_with_llm(draft, profile)
    assert rec.compliance_verified is True
    assert len(rec.recommendations) >= 3
    names = [r.champion_name for r in rec.recommendations]
    assert "Darius" not in names
    assert len({n.lower() for n in names}) == len(names), "Duplicates were not removed!"

    serialized = json.dumps(rec.model_dump(mode="json"))
    assert not re.search(r"augment\s+win\s*rate", serialized, re.I)
    assert not re.search(r"estimated\s+mmr", serialized, re.I)
    assert not re.search(r"enemy\s+ult\s+timer", serialized, re.I)


# 5. Extreme Late Draft Safeguard (>= 3 Legal Recommendations When Lane Almost Exhausted)
@pytest.mark.asyncio
async def test_extreme_late_draft_always_returns_at_least_3_legal_picks() -> None:
    ddragon = DataDragonService()
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:9/offline")
    opgg._live_fail_until = 9999999999.0
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    agent = DraftAdvisorAgent(ddragon, opgg, router)

    # Ban/pick almost the entire BOTTOM pool
    bot_names = [
        "Kai'Sa", "Jinx", "Jhin", "Ashe", "Caitlyn", "Xayah", "Miss Fortune", "Ezreal",
        "Lucian", "Vayne", "Draven", "Smolder", "Samira", "Kog'Maw", "Sivir", "Varus", "Senna",
    ]
    cids = [ddragon.get_by_name(n).champion_id for n in bot_names if ddragon.get_by_name(n)]
    raw_session = {
        "localPlayerCellId": 3,
        "bans": {"myTeamBans": cids[:5], "theirTeamBans": cids[5:10]},
        "myTeam": [
            {"cellId": 0, "assignedPosition": "top", "championId": cids[10]},
            {"cellId": 1, "assignedPosition": "jungle", "championId": cids[11]},
            {"cellId": 2, "assignedPosition": "middle", "championId": cids[12]},
            {"cellId": 3, "assignedPosition": "bottom", "championId": 0},
            {"cellId": 4, "assignedPosition": "utility", "championId": cids[13]},
        ],
        "theirTeam": [
            {"cellId": 5, "assignedPosition": "top", "championId": cids[14]},
            {"cellId": 6, "assignedPosition": "jungle", "championId": cids[15]},
            {"cellId": 7, "assignedPosition": "middle", "championId": cids[16] if len(cids) > 16 else 0},
            {"cellId": 8, "assignedPosition": "bottom", "championId": 0},
            {"cellId": 9, "assignedPosition": "utility", "championId": 0},
        ],
        "actions": [[{"id": 1, "actorCellId": 3, "type": "pick", "championId": 0, "completed": False, "isInProgress": True}]],
    }
    draft = parse_champ_select_session(raw_session, ddragon, default_role="BOTTOM", source="simulator")
    profile = build_demo_player_profile(ddragon, preferred_role="BOTTOM")

    rec = await agent.recommend_non_llm(draft, profile)
    assert rec.compliance_verified is True
    assert len(rec.recommendations) >= 3
    taken = {n.lower() for n in bot_names[:17]}
    assert all(r.champion_name.lower() not in taken for r in rec.recommendations)


# 6. ARAM / ARAM: Mayhem Edge Cases (Offline Tahm Kench, 0-Bench, Duplicate Swap Guard, Bench Cap)
def test_aram_and_mayhem_edge_cases(tmp_path: Path) -> None:
    app = create_app(config=AppConfig(), secrets=SecretStore(), cache_path=tmp_path / "cache.db", start_lcu=False)
    app.state.container.opgg._live_fail_until = 9999999999.0

    with TestClient(app) as client:
        # 6a. Offline Mayhem scenario must resolve ALL 6 bench champions including Tahm Kench
        res = client.post("/api/simulator/select", json={"scenario_id": "aram_mayhem_augments", "step_index": 0})
        assert res.status_code == 200
        bench_names = [b["champion_name"] for b in res.json()["draft_state"]["bench_champions"]]
        assert len(bench_names) == 6
        assert "Tahm Kench" in bench_names

        # 6b. Attempting swap_self with an allied teammate's champion (Nautilus) must fail with HTTP 400
        dup_swap = client.post(
            "/api/draft/board/bench",
            json={"champion_name": "Nautilus", "action": "swap_self", "auto_recommend": False},
        )
        assert dup_swap.status_code == 400

        # 6c. Unknown champion returns HTTP 404
        unknown = client.post(
            "/api/draft/board/bench",
            json={"champion_name": "DefinitelyNotAChampion", "action": "add", "auto_recommend": False},
        )
        assert unknown.status_code == 404

        # 6d. Remove all bench champions -> 0-bench lobby still returns >= 3 Riot-compliant choices
        for bname in list(bench_names):
            r = client.post(
                "/api/draft/board/bench",
                json={"champion_name": bname, "action": "remove", "auto_recommend": False},
            )
            assert r.status_code == 200
        assert len(client.get("/api/draft/state").json()["bench_champions"]) == 0
        rec = client.post("/api/draft/recommend").json()
        assert rec["compliance_verified"] is True
        assert len(rec["recommendations"]) >= 3

        # 6e. Adding 12 bench champions enforces <= 10 cap and updates draft_fingerprint each time
        fps = set()
        for cname in ["Ahri", "Orianna", "Syndra", "Galio", "Vex", "Lissandra", "Hwei", "Malzahar", "Lux", "Xerath", "Ziggs", "Brand"]:
            r = client.post(
                "/api/draft/board/bench",
                json={"champion_name": cname, "action": "add", "auto_recommend": False},
            )
            assert r.status_code == 200
            fps.add(r.json()["draft_state"]["draft_fingerprint"])
        assert len(client.get("/api/draft/state").json()["bench_champions"]) == 10
        assert len(fps) == 12

        # 6f. Switching role while in ARAM cleanly clears bench & exits ARAM mode
        role_res = client.post("/api/draft/role", json={"role": "TOP", "auto_recommend": False})
        assert role_res.status_code == 200
        ds = role_res.json()["draft_state"]
        assert ds["game_mode"] == "draft"
        assert ds["local_role"] == "TOP"
        assert ds["bench_champions"] == []


# 7. SPA Path Traversal Guard, Live Read-Only Board Lock, Invalid Role Normalization
def test_api_security_and_validation_edge_cases(tmp_path: Path) -> None:
    app = create_app(config=AppConfig(), secrets=SecretStore(), cache_path=tmp_path / "cache.db", start_lcu=False)
    app.state.container.opgg._live_fail_until = 9999999999.0

    with TestClient(app) as client:
        # Invalid role normalized cleanly to MIDDLE
        meta_res = client.get("/api/opgg/meta?role=NOT_A_REAL_LANE")
        assert meta_res.status_code == 200
        assert meta_res.json()["role"] == "MIDDLE"

        # Path traversal cannot leak repo files
        for bad_path in ("/..%2Fpyproject.toml", "/..%2F..%2Fetc/passwd", "/../README.md"):
            resp = client.get(bad_path)
            assert "RIOT_API_KEY" not in resp.text
            assert "[project]" not in resp.text

        # Favicon returns 200 SVG if frontend/dist exists
        fav = client.get("/favicon.svg")
        if fav.status_code == 200 and "svg" in fav.headers.get("content-type", ""):
            assert "<svg" in fav.text

        # Live LCU ChampSelect strictly blocks manual board/ban/bench edits (read-only guarantee)
        state = app.state.container
        state.current_draft.source = "lcu"
        state.current_draft.gameflow_phase = "ChampSelect"
        assert client.post("/api/draft/board/slot", json={"team": "my", "cell_id": 0, "champion_name": "Ahri"}).status_code == 400
        assert client.post("/api/draft/board/ban", json={"team": "my", "champion_name": "Zed"}).status_code == 400
        assert client.post("/api/draft/board/bench", json={"champion_name": "Sona"}).status_code == 400

        # Desktop focus endpoint responds cleanly even without a native GUI window
        focus_res = client.post("/api/desktop/focus")
        assert focus_res.status_code == 200
        assert focus_res.json() == {"focused": False}


# 8. Malformed LCU, Riot API, Config & Provider JSON Resilience
def test_malformed_lcu_payload_does_not_crash() -> None:
    ddragon = DataDragonService()
    corrupt: dict[str, Any] = {
        "localPlayerCellId": "not_int",
        "myTeam": [None, "bad", {"cellId": 0, "championId": "abc", "summonerName": "Leak"}],
        "theirTeam": None,
        "benchChampions": ["bad", True, None, {"championId": 103}, 222],
        "rerollsRemaining": "oops",
        "timer": "not_a_dict",
        "actions": [None, ["bad", {"actorCellId": None, "type": "pick", "isInProgress": True}]],
        "bans": "not_a_dict",
    }
    scrubbed = anonymize_champ_select_session(corrupt)
    assert scrubbed["benchChampions"] == [103, 222]
    assert scrubbed["myTeam"][0]["displayLabel"] == "Ally 1"
    assert "summonerName" not in scrubbed["myTeam"][0]

    state = parse_champ_select_session(corrupt, ddragon, source="lcu")
    assert state.anonymized is True
    assert state.time_left_ms == 0
    assert len(state.bench_champions) == 2


@pytest.mark.asyncio
async def test_riot_api_handles_bad_retry_after_http503_and_none_duration() -> None:
    ddragon = DataDragonService()
    secrets = SecretStore()
    secrets.set_runtime("RIOT_API_KEY", "RGAPI-test-dummy-key")
    calls = 0

    def handler_retry_then_503(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})
        return httpx.Response(503, text="Service Unavailable")

    riot = RiotApiClient(secrets, ddragon)
    riot._http = httpx.AsyncClient(transport=httpx.MockTransport(handler_retry_then_503))
    try:
        with pytest.raises(RiotApiError, match="HTTP 503"):
            await riot._get("americas.api.riotgames.com", "/riot/account/v1/accounts/by-riot-id/Test/NA1")
    finally:
        await riot.aclose()

    # Verify None gameDuration & non-list masteries do not crash get_player_profile
    def handler_partial(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "/accounts/by-riot-id/" in path:
            return httpx.Response(200, json={"puuid": "p-123", "gameName": "Test", "tagLine": "NA1"})
        if "/champion-masteries/" in path:
            return httpx.Response(200, json={"unexpected": "dict"})
        if path.endswith("/ids"):
            return httpx.Response(200, json=["NA1_1"])
        if "/matches/NA1_1" in path:
            return httpx.Response(
                200,
                json={
                    "info": {
                        "queueId": 420,
                        "gameDuration": None,
                        "participants": [{"puuid": "p-123", "championId": 103, "win": True, "kills": 5, "deaths": 2, "assists": 7}],
                    }
                },
            )
        return httpx.Response(404)

    riot2 = RiotApiClient(secrets, ddragon)
    riot2._http = httpx.AsyncClient(transport=httpx.MockTransport(handler_partial))
    try:
        prof = await riot2.get_player_profile("Test", "NA1", platform="na1", preferred_role="MIDDLE")
        assert prof.total_recent_games == 1
        assert prof.recent_win_rate == 100.0
    finally:
        await riot2.aclose()


def test_corrupt_config_yaml_and_bad_env_vars_recover_gracefully(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad_cfg = tmp_path / "broken.yaml"
    bad_cfg.write_text("riot: [unclosed\n  :: invalid_yaml", encoding="utf-8")
    monkeypatch.setenv("DRAFTSAGE_PORT", "not-a-number")
    monkeypatch.setenv("DRAFTSAGE_OPGG_MIN_PICK_RATE", "invalid-float")

    cfg = load_config(bad_cfg)
    assert cfg.port == 8765
    assert 0.0 <= cfg.opgg.min_pick_rate <= 10.0

    # Nested non-existent parent dirs are created automatically on save
    nested_cfg = tmp_path / "deep" / "nested" / "config.yaml"
    nested_env = tmp_path / "deep" / "nested" / ".env"
    save_config(cfg, nested_cfg)
    save_secrets_to_env({"GEMINI_API_KEY": "AIza-test-123"}, nested_env)
    assert nested_cfg.is_file()
    assert nested_env.is_file()
    assert "GEMINI_API_KEY=AIza-test-123" in nested_env.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_gemini_and_openai_providers_parse_fenced_json_and_wrap_malformed_output(monkeypatch: pytest.MonkeyPatch) -> None:
    valid_json = json.dumps(
        {
            "turn_type": "pick",
            "strategic_summary": "Valid fenced output.",
            "team_comp_gap": "Balanced.",
            "recommendations": [
                {"rank": 1, "champion_name": "Ahri", "tag": "Blind-Safe", "confidence_score": 88, "rationale": "Safe.", "tradeoff": "Low tank shred."},
                {"rank": 2, "champion_name": "Galio", "tag": "Counter", "confidence_score": 85, "rationale": "Anti-AP.", "tradeoff": "Melee."},
                {"rank": 3, "champion_name": "Vex", "tag": "Anti-Dive", "confidence_score": 84, "rationale": "Anti-dash.", "tradeoff": "Immobile."},
            ],
        }
    )

    secrets = SecretStore()
    secrets.set_runtime("GEMINI_API_KEY", "fake-gemini")
    secrets.set_runtime("OPENAI_API_KEY", "fake-openai")

    # Test GeminiApiProvider markdown-fenced JSON parsing & malformed error wrapping
    class _FakeInteractions:
        def __init__(self, text: str) -> None:
            self._text = text

        def create(self, **_kw: Any) -> Any:
            return SimpleNamespace(output_text=self._text, usage=SimpleNamespace(total_tokens=42))

    class _FakeClient:
        text_to_return = f"```json\n{valid_json}\n```"

        def __init__(self, **_kw: Any) -> None:
            self.interactions = _FakeInteractions(self.text_to_return)

    import google.genai as genai_mod

    monkeypatch.setattr(genai_mod, "Client", _FakeClient)
    gp = GeminiApiProvider(ProviderConfig(model="gemini-4-hydrogen"), secrets)
    res = await gp.generate_recommendations("sys", "user", {})
    assert res.payload.recommendations[0].champion_name == "Ahri"

    _FakeClient.text_to_return = "not-valid-json-at-all"
    with pytest.raises(ProviderUnavailableError, match="schema validation"):
        await gp.generate_recommendations("sys", "user", {})

    # Test OpenAICompatibleProvider fenced JSON + malformed choices wrapping
    def _mock_openai_factory(response_json: dict[str, Any]):
        class _MockAsyncClient:
            def __init__(self, **_kw: Any) -> None:
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args: Any):
                return False

            async def post(self, *_a: Any, **_kw: Any) -> httpx.Response:
                return httpx.Response(200, json=response_json)

        return _MockAsyncClient

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        _mock_openai_factory({"choices": [{"message": {"content": f"```json\n{valid_json}\n```"}}]}),
    )
    op = OpenAICompatibleProvider(
        ProviderConfig(model="qwen2.5:14b", base_url="http://localhost:11434/v1"), secrets
    )
    res2 = await op.generate_recommendations("sys", "user", {})
    assert res2.payload.recommendations[0].champion_name == "Ahri"

    monkeypatch.setattr(httpx, "AsyncClient", _mock_openai_factory({"choices": []}))
    with pytest.raises(ProviderUnavailableError):
        await op.generate_recommendations("sys", "user", {})
