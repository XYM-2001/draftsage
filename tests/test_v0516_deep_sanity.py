"""End-to-end regression tests for v0.5.16 deep sanity fixes, edge cases, and concurrency hardening."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from draftsage.agent.draft_agent import DraftAdvisorAgent
from draftsage.api.app import create_app
from draftsage.config import (
    PLATFORM_TO_REGION,
    AppConfig,
    SecretStore,
    account_region_for_platform,
    save_secrets_to_env,
)
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import DraftRecommendationPayload, TokenUsage
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import DraftSlot, DraftState, _infer_platform_from_settings
from draftsage.services.opgg_mcp import ChampionMetaStats, OpggMcpClient
from draftsage.services.playstyle import (
    PlayerPlaystyleProfile,
    PlaystyleAxes,
    compute_playstyle_profile,
    extract_opgg_match_features,
    refine_playstyle_with_ai,
)
from draftsage.services.riot_api import PlayerProfile, normalize_riot_id
from fastapi.testclient import TestClient


def test_cross_source_match_dedup_prefers_riot_api(tmp_path: Path) -> None:
    cache = SqliteCache(tmp_path / "dedup.db")
    base_ts = 1_750_000_000_000
    opgg_row = {
        "match_id": "OPGG_hash123",
        "source": "opgg_mcp",
        "queue_id": 420,
        "game_creation_ms": base_ts,
        "game_duration_s": 1920,
        "champion_id": 96,
        "champion_name": "Kog'Maw",
        "role": "BOTTOM",
        "win": True,
        "stats": {"dpm": 900.0, "kp": 0.65},
    }
    riot_row = {
        "match_id": "NA1_9988776655",
        "source": "riot_api",
        "queue_id": 420,
        "game_creation_ms": base_ts + 45_000,  # within 120s window
        "game_duration_s": 1924,  # within 10s window
        "champion_id": 96,
        "champion_name": "Kog'Maw",
        "role": "BOTTOM",
        "win": True,
        "stats": {"dpm": 910.0, "kp": 0.67, "lane_gold_xp_adv": -500.0},
    }
    cache.upsert_player_matches("na1:kog#na1", [opgg_row])
    assert cache.count_player_matches("na1:kog#na1") == 1

    # Arriving Riot match replaces shadowed OP.GG row
    cache.upsert_player_matches("na1:kog#na1", [riot_row])
    assert cache.count_player_matches("na1:kog#na1") == 1
    stored = cache.get_player_matches("na1:kog#na1", limit=10)
    assert stored[0]["source"] == "riot_api"
    assert stored[0]["match_id"] == "NA1_9988776655"

    # Re-arriving OP.GG duplicate is skipped cleanly
    cache.upsert_player_matches("na1:kog#na1", [opgg_row])
    assert cache.count_player_matches("na1:kog#na1") == 1
    assert cache.get_player_matches("na1:kog#na1", limit=10)[0]["source"] == "riot_api"

    # Defensive dedup inside compute_playstyle_profile
    prof = compute_playstyle_profile([opgg_row, riot_row], ddragon=DataDragonService(cache=cache))
    assert prof.sample_games == 1
    cache.close()


@pytest.mark.asyncio
async def test_ai_playstyle_cache_survives_150_cap_and_shrink(tmp_path: Path) -> None:
    cache = SqliteCache(tmp_path / "ai_cap.db")
    calls = {"n": 0}

    class _FakeRouter:
        async def route_structured_json(self, system_instruction, user_prompt, json_schema):
            calls["n"] += 1
            return (
                {
                    "archetype": f"Archetype {calls['n']}",
                    "summary": f"Summary {calls['n']}.",
                    "highlights": ["32m+ 68% WR"],
                },
                "gemini_api",
                "gemini-helium",
                TokenUsage(total_tokens=50),
            )

    base = PlayerPlaystyleProfile(
        archetype="Scaling Teamfighter",
        summary="Strong late game.",
        sample_games=150,
        confidence=0.85,
        axes=PlaystyleAxes(lane=-0.4, scale=0.7, tf=0.6, aggro=0.0, surv=0.2, macro=0.0),
        highlights=["32m+ 68% WR"],
        data_fingerprint="fp-150-a",
    )
    router = _FakeRouter()
    r1 = await refine_playstyle_with_ai(
        base, router, cache=cache, player_key="na1:p#na1", newest_match_id="NA1_150", new_matches_since_ai=0
    )
    assert r1.ai_refined is True and calls["n"] == 1

    # Preserve rich stats_vector / newest_match_id already cached
    cache.set_playstyle_cache(
        "na1:p#na1",
        match_count=150,
        newest_match_id="NA1_150",
        data_fingerprint="fp-150-a",
        stats_vector={"rich_key": 1, "axes": base.axes.model_dump()},
        ai_summary={
            "archetype": r1.archetype,
            "summary": r1.summary,
            "highlights": r1.highlights,
            "ai_fingerprint": "fp-150-a",
            "ai_newest_match_id": "NA1_150",
            "ai_match_count": 150,
        },
        ai_model="gemini-helium",
    )

    # 3 new matches at cap 150 -> still reuses cached summary
    p_plus3 = base.model_copy(update={"data_fingerprint": "fp-150-b"})
    r2 = await refine_playstyle_with_ai(
        p_plus3, router, cache=cache, player_key="na1:p#na1", newest_match_id="NA1_153", new_matches_since_ai=3
    )
    assert r2.archetype == "Archetype 1" and calls["n"] == 1

    # 5 new matches at cap 150 -> re-synthesizes and preserves rich stats_vector!
    p_plus5 = base.model_copy(update={"data_fingerprint": "fp-150-c"})
    r3 = await refine_playstyle_with_ai(
        p_plus5, router, cache=cache, player_key="na1:p#na1", newest_match_id="NA1_155", new_matches_since_ai=5
    )
    assert r3.archetype == "Archetype 2" and calls["n"] == 2
    saved = cache.get_playstyle_cache("na1:p#na1")
    assert saved is not None
    assert saved["stats_vector"].get("archetype") == "Archetype 2"
    assert "duration_curve" in saved["stats_vector"]
    assert saved["newest_match_id"] == "NA1_155"

    # Large sample drop uses abs() rather than signed subtraction
    p_drop = base.model_copy(update={"sample_games": 10, "data_fingerprint": "fp-drop"})
    r4 = await refine_playstyle_with_ai(p_drop, router, cache=cache, player_key="na1:p#na1")
    assert r4.archetype == "Archetype 3" and calls["n"] == 3
    cache.close()


def test_platform_routing_secret_clear_and_riot_id_normalization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert PLATFORM_TO_REGION["me1"] == "europe"
    assert PLATFORM_TO_REGION["ph2"] == "sea"
    assert PLATFORM_TO_REGION["th2"] == "sea"
    assert account_region_for_platform("oc1") == "asia"
    assert account_region_for_platform("sg2") == "asia"
    assert account_region_for_platform("me1") == "europe"
    assert account_region_for_platform("na1") == "americas"

    # Normalization handles spaces, NBSP, embedded #, and leading #
    assert normalize_riot_id("  Hide\u00a0on bush#KR1 ", "") == ("Hide on bush", "KR1")
    assert normalize_riot_id("Faker", " #KR1 ") == ("Faker", "KR1")

    # SecretStore explicit empty override shadows os.environ and save_secrets_to_env removes key
    env_file = tmp_path / ".env"
    env_file.write_text("RIOT_API_KEY=old-key\nGEMINI_API_KEY=keep-me\n", encoding="utf-8")
    monkeypatch.setenv("RIOT_API_KEY", "old-key")
    secrets = SecretStore()
    secrets.set_runtime("RIOT_API_KEY", "")
    assert secrets.get("RIOT_API_KEY") == ""
    save_secrets_to_env({"RIOT_API_KEY": ""}, env_path=env_file)
    assert "RIOT_API_KEY" not in env_file.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=keep-me" in env_file.read_text(encoding="utf-8")

    # _infer_platform_from_settings skips blank first region line
    settings = tmp_path / "LeagueClientSettings.yaml"
    settings.write_text('install:\n  region: ""\n  region: "ME1"\n', encoding="utf-8")
    assert _infer_platform_from_settings(tmp_path / "lockfile", "") == "me1"


def test_opgg_self_heal_and_non_sr_modes_excluded() -> None:
    dd = DataDragonService()
    urf = extract_opgg_match_features(
        {"game_id": "abc", "game_type": "URF", "champion_name": "Kog'Maw", "game_length_second": 1200, "is_win": True},
        dd,
    )
    assert urf is None

    kiwi = extract_opgg_match_features(
        {"game_id": "def", "game_type": "KIWI", "champion_name": "Jinx", "game_length_second": 900, "is_win": True},
        dd,
    )
    assert kiwi is not None and kiwi["queue_id"] == 2400 and kiwi["role"] == "ARAM"
    assert compute_playstyle_profile([kiwi], ddragon=dd).sample_games == 0

    sr = extract_opgg_match_features(
        {
            "game_id": "xyz",
            "game_type": "SOLORANKED",
            "game_length_second": 1800,
            "is_win": True,
            "position": "JUNGLE",
            "champion_name": "Lee Sin",
            "stats": {"total_heal": 9999, "kill": 7, "death": 2, "assist": 9},
        },
        dd,
    )
    assert sr is not None
    assert sr["stats"]["heal_shield"] == 0.0


@pytest.mark.asyncio
async def test_pick_excludes_ally_hover_utility_exempt_fill_fallback_and_ban_dedup(tmp_path: Path) -> None:
    cache = SqliteCache(tmp_path / "draft_sanity.db")
    dd = DataDragonService(cache=cache)
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", cache=cache)

    sup_meta = [
        ChampionMetaStats(champion_name="Lux", role="UTILITY", tier=1, win_rate=51.8, win_rate_rank=1, pick_rate=9.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Sona", role="UTILITY", tier=1, win_rate=52.2, win_rate_rank=2, pick_rate=4.5, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Seraphine", role="UTILITY", tier=1, win_rate=51.4, win_rate_rank=3, pick_rate=4.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Pyke", role="UTILITY", tier=2, win_rate=50.5, win_rate_rank=4, pick_rate=6.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Senna", role="UTILITY", tier=2, win_rate=50.3, win_rate_rank=5, pick_rate=7.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Poppy", role="UTILITY", tier=2, win_rate=51.0, win_rate_rank=6, pick_rate=3.0, data_source="opgg_mcp"),
    ]
    mid_meta = [
        ChampionMetaStats(champion_name="LeBlanc", role="MIDDLE", tier=1, win_rate=51.0, win_rate_rank=1, pick_rate=7.0, ban_rate=10.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Ahri", role="MIDDLE", tier=1, win_rate=52.0, win_rate_rank=2, pick_rate=11.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Orianna", role="MIDDLE", tier=1, win_rate=51.5, win_rate_rank=3, pick_rate=9.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Galio", role="MIDDLE", tier=1, win_rate=51.4, win_rate_rank=4, pick_rate=6.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Vex", role="MIDDLE", tier=1, win_rate=52.3, win_rate_rank=5, pick_rate=5.0, data_source="opgg_mcp"),
    ]

    async def _mock_all():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": mid_meta, "BOTTOM": [], "UTILITY": sup_meta}

    opgg.get_all_roles_meta = _mock_all  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, LLMRouter(cfg, SecretStore()))
    prof = PlayerProfile(
        riot_id="SupMain#NA1",
        game_name="SupMain",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="sup-puuid",
        primary_role="UTILITY",
        data_source="riot_api",
    )

    # 1. local_role="FILL" falls back to profile.primary_role ("UTILITY");
    #    teammate-hovered Lux is excluded; AP supports (Sona/Seraphine) stay allowed even with 3 AP allies!
    draft_sup = DraftState(
        in_champ_select=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=4,
        local_role="FILL",
        is_my_turn=True,
        turn_action_type="pick",
        my_team=[
            DraftSlot(cell_id=0, display_label="Ally 1", assigned_role="TOP", champion_name="Rumble", locked_in=True),
            DraftSlot(cell_id=1, display_label="Ally 2", assigned_role="JUNGLE", champion_name="Lillia", locked_in=True),
            DraftSlot(cell_id=2, display_label="Ally 3", assigned_role="MIDDLE", intent_champion_name="Lux"),
            DraftSlot(cell_id=3, display_label="Ally 4", assigned_role="BOTTOM", champion_name="Karthus", locked_in=True),
            DraftSlot(cell_id=4, display_label="You", is_self=True, assigned_role="FILL", is_acting_now=True, action_type="pick"),
        ],
        their_team=[DraftSlot(cell_id=i, display_label=f"Enemy {i-4}") for i in range(5, 10)],
    )
    sup_rec = await agent.recommend_non_llm(draft_sup, prof, refining_with_ai=False)
    assert sup_rec.role == "UTILITY"
    names = [r.champion_name for r in sup_rec.recommendations]
    assert "Lux" not in names  # ally hover excluded on pick turn!
    assert any(c in names for c in ("Sona", "Seraphine"))  # AP supports NOT stripped under 3 AP allies!
    assert all(not r.rationale.startswith("Combines ") for r in sup_rec.recommendations)

    # 2. Case-insensitive ban dedup (LeBlanc vs Leblanc)
    fb = StatisticalFallbackProvider()
    ban_res = fb._recommend_bans(
        {
            "role": "MIDDLE",
            "game_mode": "draft",
            "lane_meta_stats": [m.model_dump() for m in mid_meta],
            "self_intent_champion": "Ahri",
            "self_intent_weaknesses": [
                {"opponent": "Leblanc", "win_rate": 46.0, "play": 500},
                {"opponent": "LeBlanc", "win_rate": 46.0, "play": 500},
            ],
            "enemy_board_weaknesses": [],
            "ally_hover_weaknesses": [],
            "ally_champions": [],
            "enemy_champions": [],
            "bans": [],
        }
    )
    ban_names = [r.champion_name.lower() for r in ban_res.recommendations]
    assert len(ban_names) == len(set(ban_names))

    # 3. Negative playstyle clash goes to tradeoff, NOT positive rationale
    clash_item = {
        "name": "Draven",
        "tag": "Meta Pick",
        "score": 50.0,
        "meta_wr": 51.5,
        "wr_rank": 3,
        "tier": 1,
        "counter_delta": 0.0,
        "matchup_delta_mean": 0.0,
        "synergy_delta": 0.0,
        "comp_reasons": [],
        "comp_penalty_warn": "",
        "personal_games": 0,
        "personal_wr": None,
        "mastery_pts": 0,
        "style_score": -3.1,
        "style_note": "demands early snowball (clashes with scaling style)",
        "fit_tags": [],
        "traits": set(),
        "syn_neg": [],
        "synergy_notes": [],
        "counter_notes": [],
    }
    rec_card = StatisticalFallbackProvider.build_pick_recommendation(
        clash_item,
        rank=1,
        context={
            "role": "BOTTOM",
            "ally_champions": [],
            "enemy_champions": [],
            "enemy_comp_threats": {},
            "lane_matchup_read": {},
        },
        top_score=50.0,
    )
    assert "clashes with scaling style" not in rec_card.rationale.lower()
    assert "snowball" in rec_card.tradeoff.lower() or "scaling" in rec_card.tradeoff.lower()
    cache.close()


@pytest.mark.asyncio
async def test_router_coalescing_caller_cancel_does_not_crash_peer() -> None:
    cfg = AppConfig()
    cfg.llm.provider_order = ["gemini_api"]
    secrets = SecretStore()
    secrets.set_runtime("GEMINI_API_KEY", "test-key")
    router = LLMRouter(cfg, secrets)
    started = asyncio.Event()

    async def _slow_gen(*_args, **_kwargs):
        started.set()
        await asyncio.sleep(0.15)
        from draftsage.llm.providers.base import LLMCallResult
        return LLMCallResult(
            payload=DraftRecommendationPayload(
                turn_type="pick",
                strategic_summary="Ok",
                team_comp_gap="Balanced",
                recommendations=[
                    {"rank": 1, "champion_name": "Ahri", "tag": "Meta", "confidence_score": 85, "rationale": "Strong pick."},
                    {"rank": 2, "champion_name": "Orianna", "tag": "Safe", "confidence_score": 82, "rationale": "Control."},
                    {"rank": 3, "champion_name": "Galio", "tag": "Comp", "confidence_score": 80, "rationale": "Frontline."},
                ],
            ),
            provider_id="gemini_api",
            model_used="gemini-helium",
            usage=TokenUsage(total_tokens=10),
        )

    class _FakeProv:
        provider_id = "gemini_api"
        display_name = "Gemini"
        def is_available(self): return True
        async def generate_recommendations(self, system_instruction, user_prompt, context):
            return await _slow_gen()

    router._providers = {"gemini_api": _FakeProv()}  # type: ignore[dict-item]
    task_a = asyncio.create_task(router.route_recommendation("sys", "same-usr", {"role": "MIDDLE", "turn_type": "pick"}))
    await started.wait()
    task_b = asyncio.create_task(router.route_recommendation("sys", "same-usr", {"role": "MIDDLE", "turn_type": "pick"}))
    await asyncio.sleep(0.02)
    task_a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task_a
    res_b, _failovers = await task_b
    assert res_b.provider_id == "gemini_api"
    assert res_b.payload.recommendations[0].champion_name == "Ahri"


def test_api_zero_key_sync_error_overlay_fields_sim_step_and_ws_reconnect(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.lcu.enabled = False
    cfg.updates.enabled = False
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["statistical_fallback"]
    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "api_v0516.db",
        start_lcu=False,
    )
    state = app.state.container

    with TestClient(app) as client:
        # 1. Zero-key sync failure returns HTTP 400 and preserves prior config/profile
        state.config.riot.game_name = "KeepMe"
        state.config.riot.tag_line = "NA1"
        state.opgg.get_summoner_profile_and_matches = AsyncMock(return_value={})  # type: ignore[method-assign]
        bad = client.post("/api/player/sync", json={"game_name": "Ghost#KR1", "tag_line": "", "platform": "kr"})
        assert bad.status_code == 400
        assert state.config.riot.game_name == "KeepMe"
        assert state.config.riot.tag_line == "NA1"

        # 2. Mayhem overlay state exposes last_ocr_scan_at & evaluate allows clearing already_seen=[]
        state.overlay_state.already_seen = ["Jeweled Gauntlet"]
        ev = client.post(
            "/api/mayhem/evaluate",
            json={"champion_name": "Jinx", "offered": ["Giant Slayer", "Infernal Conduit", ""], "already_seen": []},
        )
        assert ev.status_code == 200
        ov = client.get("/api/overlay/state").json()
        assert "last_ocr_scan_at" in ov
        assert ov["already_seen"] == []

        # 3. /api/simulator/step rejects invalid direction & returns step_index
        bad_step = client.post("/api/simulator/step?direction=sideways")
        assert bad_step.status_code == 422
        client.post("/api/simulator/select", json={"scenario_id": "mid_ranked_draft", "step_index": 0})
        ok_step = client.post("/api/simulator/step?direction=next")
        assert ok_step.status_code == 200
        assert ok_step.json()["step_index"] == 1

        # 4. WS connect emits live_game_state even when in_game=False
        with client.websocket_connect("/ws/draft?channel=overlay") as ov_ws:
            m1 = ov_ws.receive_json()
            assert m1["type"] == "live_game_state"
            assert m1["payload"]["in_game"] is False
            m2 = ov_ws.receive_json()
            assert m2["type"] == "mayhem_overlay_state"
