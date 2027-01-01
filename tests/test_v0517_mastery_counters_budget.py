"""Comprehensive v0.5.17 tests for Mastery accuracy, Live OP.GG counters, Mayhem matching, hard Gemini budget caps & relay."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from draftsage.agent.draft_agent import DraftAdvisorAgent
from draftsage.config import AppConfig, ProviderConfig, SecretStore
from draftsage.llm.providers.gemini_api import GeminiApiProvider
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import DraftRecommendationPayload, TokenUsage
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import DraftSlot, DraftState
from draftsage.services.live_game import count_enemy_comp_traits
from draftsage.services.mayhem_advisor import _classify_augment_tags
from draftsage.services.opgg_mcp import ChampionMetaStats, MatchupEdge, OpggMcpClient, parse_opgg_counters_page
from draftsage.services.playstyle import compute_playstyle_profile, extract_opgg_match_features
from draftsage.services.riot_api import ChampionMasterySummary, PlayerProfile, RiotApiClient
from fastapi.testclient import TestClient


def test_riot_mastery_graceful_degrade_and_aram_never_poisons_sr_role(tmp_path: Path) -> None:
    dd = DataDragonService(cache=SqliteCache(tmp_path / "m.db"))
    ahri = dd.get_by_name("Ahri")
    jinx = dd.get_by_name("Jinx")
    assert ahri is not None and jinx is not None

    client = RiotApiClient(SecretStore(), dd)
    # 1 SR game + 1 ARAM game on Ahri -> primary_role MUST stay MIDDLE (never ARAM!)
    # 1 Mayhem game (queue 2400) on Jinx -> primary_role is ARAM (tracks Mayhem!)
    sr_match = {
        "match_id": "NA1_1",
        "source": "riot_api",
        "queue_id": 420,
        "game_creation_ms": 1_750_000_000_000,
        "game_duration_s": 1800,
        "champion_id": ahri.champion_id,
        "champion_name": "Ahri",
        "role": "MIDDLE",
        "win": True,
        "stats": {"kills": 7, "deaths": 2, "assists": 8, "cs_per_min": 7.5},
    }
    aram_ahri = {
        "match_id": "NA1_2",
        "source": "riot_api",
        "queue_id": 450,
        "game_creation_ms": 1_750_000_100_000,
        "game_duration_s": 1100,
        "champion_id": ahri.champion_id,
        "champion_name": "Ahri",
        "role": "ARAM",
        "win": False,
        "stats": {"kills": 4, "deaths": 7, "assists": 10, "cs_per_min": 2.0},
    }
    mayhem_jinx = {
        "match_id": "NA1_3",
        "source": "riot_api",
        "queue_id": 2400,
        "game_creation_ms": 1_750_000_200_000,
        "game_duration_s": 900,
        "champion_id": jinx.champion_id,
        "champion_name": "Jinx",
        "role": "ARAM",
        "win": True,
        "stats": {"kills": 12, "deaths": 4, "assists": 14, "cs_per_min": 3.0},
    }
    recent, inferred_role, total_g, recent_wr = client._build_recent_from_matches(
        [sr_match, aram_ahri, mayhem_jinx],
        preferred_role="MIDDLE",
    )
    by_name = {r.champion_name: r for r in recent}
    assert by_name["Ahri"].primary_role == "MIDDLE"
    assert by_name["Jinx"].primary_role == "ARAM"
    assert inferred_role == "MIDDLE"
    assert total_g == 3 and abs(recent_wr - 66.7) < 0.2
    assert compute_playstyle_profile([sr_match, aram_ahri, mayhem_jinx], ddragon=dd).sample_games == 1


@pytest.mark.asyncio
async def test_zero_key_opgg_merges_season_stats_and_no_bogus_novice_penalty(tmp_path: Path) -> None:
    cache = SqliteCache(tmp_path / "opgg_m.db")
    dd = DataDragonService(cache=cache)
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", cache=cache)
    lee = dd.get_by_name("Lee Sin")
    jinx = dd.get_by_name("Jinx")
    assert lee is not None and jinx is not None

    async def _mock_profile(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "puuid": "opgg-p",
            "season_stats_ranked": True,
            "season_stats": [
                {"id": lee.champion_id, "play": 45, "win": 26, "lose": 19, "position": "JUNGLE", "game_second": 45 * 1800,
                 "basic": {"kill": 300, "death": 180, "assist": 360}},
            ],
            "all_mode_stats": [
                {"id": jinx.champion_id, "play": 20, "win": 13, "lose": 7, "game_length_second": 20 * 1100,
                 "kills": 180, "deaths": 100, "assists": 220},
            ],
            "recent_champion_stats": [],
            "matches": [],
        }

    opgg.get_summoner_profile_and_matches = _mock_profile  # type: ignore[method-assign]
    riot = RiotApiClient(SecretStore(), dd, cache=cache, opgg=opgg)
    prof = await riot.get_player_profile("ZeroKey", "NA1", platform="na1", preferred_role="JUNGLE", force_refresh=True)
    assert prof.data_source == "opgg_profile"
    assert prof.masteries == []
    by_name = {r.champion_name: r for r in prof.recent_champions}
    assert by_name["Lee Sin"].games == 45 and by_name["Lee Sin"].primary_role == "JUNGLE"
    assert by_name["Jinx"].primary_role == "ARAM"
    assert "Jinx" not in prof.comfort_pool  # all_mode_stats-only stays out of SR comfort_pool!

    # Zero-key OP.GG profile (masteries=[]) must NOT get bogus -2.5 high_skill_novice penalty!
    res = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=0,
        personal_games=0,
        personal_wr=None,
        meta_wr=51.0,
        traits=frozenset({"high_skill"}),
        has_real_riot_profile=True,
        has_real_masteries=False,
    )
    assert res["high_skill_novice"] is False and res["comfort_score"] >= 0.0

    # Real Riot API mastery profile DOES flag unplayed high-skill champion!
    res_real = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=0,
        personal_games=0,
        personal_wr=None,
        meta_wr=51.0,
        traits=frozenset({"high_skill"}),
        has_real_riot_profile=True,
        has_real_masteries=True,
    )
    assert res_real["high_skill_novice"] is True and res_real["comfort_score"] < 0.0
    cache.close()


def test_counter_polarity_ban_dedup_mayhem_tags_and_burst_not_dive() -> None:
    # 1. Strict 50% WR polarity in parse_opgg_counters_page (5 rows to clear RSC table threshold)
    payload = {
        "data": [
            {"play": 2000, "win": 1004, "win_rate": 0.502, "champion": {"name": "Kassadin"}},
            {"play": 2000, "win": 990, "win_rate": 0.495, "champion": {"name": "Ekko"}},
            {"play": 2000, "win": 920, "win_rate": 0.460, "champion": {"name": "Vex"}},
            {"play": 2000, "win": 1120, "win_rate": 0.560, "champion": {"name": "Malphite"}},
            {"play": 2000, "win": 1080, "win_rate": 0.540, "champion": {"name": "Yasuo"}},
        ]
    }
    html = f'<html><script>self.__next_f.push([1,"12:{json.dumps(payload).replace(chr(34), chr(92) + chr(34))}"])</script></html>'
    strong, weak = parse_opgg_counters_page(html, baseline_wr=53.0)
    assert "Kassadin" not in [e.opponent for e in weak]
    assert "Ekko" not in [e.opponent for e in strong]
    assert "Vex" in [e.opponent for e in weak]
    assert "Malphite" in [e.opponent for e in strong]

    # 2. Non-dive burst mages excluded from enemy_assassin_dive_count
    dd = DataDragonService()
    assert count_enemy_comp_traits(["Annie", "Syndra", "Lux"], dd)["assassin_dive"] == 0
    assert count_enemy_comp_traits(["Zed", "Lee Sin"], dd)["assassin_dive"] >= 2

    # 3. Expanded Mayhem augment tags
    assert "anti_heal" in _classify_augment_tags("Anti-Heal", "Ignite wounds reduce healing by 60%.")
    assert "anti_tank" in _classify_augment_tags("Shred", "Deals bonus max health magic damage with armor shred.")
    assert "defensive_survival" in _classify_augment_tags("Stasis", "Gain invulnerability and stasis at low health.")

    # 4. Ban hover_bonus is NOT double-counted across duplicate edges
    ban_res = StatisticalFallbackProvider()._recommend_bans(
        {
            "role": "MIDDLE",
            "game_mode": "draft",
            "lane_meta_stats": [
                {"champion_name": "Galio", "role": "MIDDLE", "tier": 1, "win_rate": 51.0, "win_rate_rank": 3, "pick_rate": 6.0, "ban_rate": 4.0},
                {"champion_name": "Vex", "role": "MIDDLE", "tier": 1, "win_rate": 51.5, "win_rate_rank": 2, "pick_rate": 5.0, "ban_rate": 5.0},
                {"champion_name": "Malzahar", "role": "MIDDLE", "tier": 1, "win_rate": 51.2, "win_rate_rank": 4, "pick_rate": 5.0, "ban_rate": 3.0},
            ],
            "self_intent_champion": "Sylas",
            "self_intent_weaknesses": [
                {"opponent": "Galio", "win_rate": 47.0, "play": 1000, "delta": -3.0},
                {"opponent": "Galio", "win_rate": 44.0, "play": 1200, "delta": -6.0},
            ],
            "enemy_board_weaknesses": [],
            "ally_hover_weaknesses": [],
            "ally_champions": [],
            "enemy_champions": [],
            "bans": [],
        }
    )
    galio = next(r for r in ban_res.recommendations if r.champion_name == "Galio")
    assert galio.matchup_delta == 3.0  # first edge counted; duplicate skipped!

    # 5. KIWI/Mayhem feature extraction tracks queue 2400 / ARAM without polluting SR DNA
    kiwi = extract_opgg_match_features({"game_id": "k1", "game_type": "ARAM_MAYHEM", "champion_name": "Ahri", "game_length_second": 900, "is_win": True}, dd)
    assert kiwi is not None and kiwi["queue_id"] == 2400 and kiwi["role"] == "ARAM"
    assert compute_playstyle_profile([kiwi], ddragon=dd).sample_games == 0


@pytest.mark.asyncio
async def test_asyncio_wait_harvests_fast_critical_counter_when_secondary_stalls(tmp_path: Path) -> None:
    cache = SqliteCache(tmp_path / "wait.db")
    dd = DataDragonService(cache=cache)
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", cache=cache)

    mid_meta = [
        ChampionMetaStats(champion_name="Sylas", role="MIDDLE", tier=1, win_rate=49.5, win_rate_rank=10, pick_rate=8.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Vex", role="MIDDLE", tier=1, win_rate=52.0, win_rate_rank=1, pick_rate=6.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Annie", role="MIDDLE", tier=1, win_rate=51.8, win_rate_rank=2, pick_rate=4.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Ahri", role="MIDDLE", tier=1, win_rate=51.5, win_rate_rank=3, pick_rate=10.0, data_source="opgg_mcp"),
    ]

    async def _mock_all():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": mid_meta, "BOTTOM": [], "UTILITY": []}

    async def _mock_analysis(champ: str, role: str, **_kw: Any):
        if champ == "Sylas":
            await asyncio.sleep(0.05)
            return ChampionMetaStats(
                champion_name="Sylas",
                role="MIDDLE",
                tier=1,
                win_rate=49.5,
                data_source="opgg_mcp",
                weak_against=[
                    MatchupEdge(opponent=f"Opp{i}", win_rate=44.0, delta=-6.0, games=1500)
                    for i in range(7)
                ] + [MatchupEdge(opponent="Vex", win_rate=43.0, delta=-7.0, games=2000)],
                strong_against=[MatchupEdge(opponent="Malphite", win_rate=57.0, delta=7.0, games=1000)],
            )
        # Slow secondary call exceeds secondary timeout!
        await asyncio.sleep(3.0)
        return None

    opgg.get_all_roles_meta = _mock_all  # type: ignore[method-assign]
    opgg.get_champion_analysis = _mock_analysis  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, LLMRouter(cfg, SecretStore()))
    draft = DraftState(
        in_champ_select=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=2,
        local_role="MIDDLE",
        is_my_turn=True,
        turn_action_type="ban",
        my_team=[
            DraftSlot(cell_id=0, display_label="Ally 1", assigned_role="TOP", intent_champion_name="Aatrox"),
            DraftSlot(cell_id=2, display_label="You", is_self=True, assigned_role="MIDDLE", intent_champion_name="Sylas", is_acting_now=True, action_type="ban"),
        ],
        their_team=[DraftSlot(cell_id=i, display_label=f"Enemy {i-4}") for i in range(5, 10)],
    )
    prof = PlayerProfile(
        riot_id="M#NA1", game_name="M", tag_line="NA1", platform="na1", region="americas", puuid="p",
        primary_role="MIDDLE",
        masteries=[
            ChampionMasterySummary(
                champion_id=517, champion_key="Sylas", champion_name="Sylas",
                mastery_level=10, mastery_points=100000, icon_url="",
            )
        ],
        data_source="riot_api",
    )
    prep = await agent._prepare_context(draft, prof, enrich_live_matchups=True)
    weak_opps = [e["opponent"] for e in prep["context"]["self_intent_weaknesses"]]
    assert "Vex" in weak_opps  # critical Sylas counter preserved even though secondary timed out!
    cache.close()


@pytest.mark.asyncio
async def test_sqlite_hard_budget_caps_persist_across_restart_and_reset(tmp_path: Path) -> None:
    db_path = tmp_path / "budget.db"
    cache1 = SqliteCache(db_path)
    cfg = AppConfig()
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    cfg.llm.providers["gemini_api"] = ProviderConfig(
        enabled=True,
        model="gemini-helium",
        daily_request_cap=2,
        monthly_usd_cap=0.05,
    )
    secrets = SecretStore()
    secrets.set_runtime("GEMINI_API_KEY", "test-key")
    router1 = LLMRouter(cfg, secrets, cache=cache1)

    calls = {"n": 0}

    class _FakeGemini:
        provider_id = "gemini_api"
        display_name = "Gemini API"
        quota_note = ""

        async def check_availability(self): return (True, "ready")
        async def generate_recommendations(self, system_instruction, user_prompt, context):
            from draftsage.llm.providers.base import LLMCallResult
            calls["n"] += 1
            return LLMCallResult(
                provider_id="gemini_api",
                model_used="gemini-helium",
                payload=DraftRecommendationPayload(
                    turn_type="pick",
                    strategic_summary="Ok",
                    team_comp_gap="Balanced",
                    recommendations=[
                        {"rank": 1, "champion_name": "Ahri", "tag": "Meta", "confidence_score": 85, "rationale": "Strong."},
                        {"rank": 2, "champion_name": "Vex", "tag": "Counter", "confidence_score": 82, "rationale": "Counter."},
                        {"rank": 3, "champion_name": "Galio", "tag": "Comp", "confidence_score": 80, "rationale": "Tank."},
                    ],
                ),
                usage=TokenUsage(input_tokens=1100, output_tokens=260, total_tokens=1360),
            )

    router1._providers["gemini_api"] = _FakeGemini()  # type: ignore[assignment]
    assert router1.has_eligible_remote_provider() is True
    await router1.route_recommendation("sys", "u1", {"role": "MIDDLE", "turn_type": "pick"}, use_cache=False)
    await router1.route_recommendation("sys", "u2", {"role": "MIDDLE", "turn_type": "pick"}, use_cache=False)
    assert calls["n"] == 2
    assert router1.has_eligible_remote_provider() is False  # hit daily_request_cap=2!

    # Reset exhaustion & simulate app restart with a fresh cache connection + router
    router1.reset_exhaustion()
    assert router1.has_eligible_remote_provider() is False
    cache1.prune_expired()
    cache1.close()

    cache2 = SqliteCache(db_path)
    router2 = LLMRouter(cfg, secrets, cache=cache2)
    router2._providers["gemini_api"] = _FakeGemini()  # type: ignore[assignment]
    assert router2.has_eligible_remote_provider() is False  # persisted across restart!
    statuses = await router2.get_provider_statuses()
    gem = next(s for s in statuses if s.provider_id == "gemini_api")
    assert gem.daily_requests_used == 2
    assert gem.daily_request_cap == 2
    assert gem.budget_blocked_reason != ""
    cache2.close()


def test_gemini_relay_client_headers_and_standalone_relay_enforcement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. GeminiApiProvider relay mode uses placeholder api_key and sends passcode headers
    secrets = SecretStore()
    secrets.set_runtime("GEMINI_RELAY_PASSCODE", "friend-secret-123")
    prov = GeminiApiProvider(
        ProviderConfig(enabled=True, model="gemini-helium", base_url="https://relay.example.com"),
        secrets,
    )
    assert prov._resolve_auth() == ("", "https://relay.example.com", "friend-secret-123")

    captured: dict[str, Any] = {}

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def close(self) -> None: pass

    import google.genai as genai_mod

    monkeypatch.setattr(genai_mod, "Client", _FakeClient)
    prov._get_client("relay-proxy", "https://relay.example.com", "friend-secret-123")
    assert captured["api_key"] == "relay-proxy"
    assert captured["http_options"]["base_url"] == "https://relay.example.com"
    assert captured["http_options"]["headers"]["X-DraftSage-Passcode"] == "friend-secret-123"

    # 2. Standalone relay/gemini_relay.py enforces passcode (401), model allowlist (403), and daily cap (429)
    monkeypatch.setenv("GEMINI_API_KEY", "server-only-key")
    monkeypatch.setenv("FRIEND_PASSCODE", "squad-pass")
    monkeypatch.setenv("ALLOWED_MODELS", "gemini-helium")
    monkeypatch.setenv("DAILY_REQUEST_CAP", "1")
    monkeypatch.setenv("RELAY_DB_PATH", str(tmp_path / "relay.db"))

    spec = importlib.util.spec_from_file_location("gemini_relay_mod", Path("relay/gemini_relay.py"))
    assert spec is not None and spec.loader is not None
    relay_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(relay_mod)

    class _FakeAsyncClient:
        def __init__(self, *a: Any, **kw: Any) -> None: pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a: Any): pass
        async def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> httpx.Response:
            assert headers.get("x-goog-api-key") == "server-only-key"
            return httpx.Response(200, json={"usage": {"input_tokens": 100, "output_tokens": 50}, "ok": True})

    monkeypatch.setattr(relay_mod.httpx, "AsyncClient", _FakeAsyncClient)

    with TestClient(relay_mod.app) as client:
        assert client.get("/health").status_code == 200
        # Wrong passcode -> 401
        r401 = client.post("/v1/interactions", json={"model": "gemini-helium"}, headers={"X-DraftSage-Passcode": "nope"})
        assert r401.status_code == 401
        # Disallowed model -> 403
        r403 = client.post("/v1/interactions", json={"model": "gemini-4-neon"}, headers={"X-DraftSage-Passcode": "squad-pass"})
        assert r403.status_code == 403
        # Allowed request #1 -> 200
        r200 = client.post("/v1/interactions", json={"model": "gemini-helium"}, headers={"X-DraftSage-Passcode": "squad-pass"})
        assert r200.status_code == 200
        # Request #2 exceeds DAILY_REQUEST_CAP=1 -> 429 RESOURCE_EXHAUSTED
        r429 = client.post("/v1/interactions", json={"model": "gemini-helium"}, headers={"X-DraftSage-Passcode": "squad-pass"})
        assert r429.status_code == 429
        assert r429.json()["error"]["status"] == "RESOURCE_EXHAUSTED"
