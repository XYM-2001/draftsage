"""Comprehensive v0.5.15 tests for Adaptive AI Playstyle DNA, zero-key OP.GG sync, LCU auto-detect & AI caching."""

from __future__ import annotations

import json
import time
from typing import Any
from unittest.mock import AsyncMock

import pytest
from draftsage.agent.draft_agent import DRAFT_SYSTEM_INSTRUCTION, DraftAdvisorAgent
from draftsage.api.app import create_app
from draftsage.compliance.policy import ALLOWED_LCU_ENDPOINTS
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.antigravity_cli import AntigravityCliProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import TokenUsage, compact_llm_json_schema
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import (
    BanEntry,
    DraftSlot,
    DraftState,
    LcuWatcher,
    _infer_platform_from_settings,
)
from draftsage.services.opgg_mcp import ChampionMetaStats, OpggMcpClient
from draftsage.services.playstyle import (
    PlayerPlaystyleProfile,
    PlaystyleAxes,
    compute_playstyle_profile,
    extract_opgg_match_features,
    extract_riot_match_features,
    format_playstyle_for_prompt,
    refine_playstyle_with_ai,
    score_ban_playstyle_shield,
    score_champion_playstyle_fit,
)
from draftsage.services.riot_api import PlayerProfile, RiotApiClient
from fastapi.testclient import TestClient


def _sample_riot_match(
    match_id: str,
    puuid: str,
    *,
    champ_id: int = 96,  # Kog'Maw
    opp_champ_id: int = 119,  # Draven
    queue_id: int = 420,
    duration_s: int = 2160,
    win: bool = True,
    early_surrender: bool = False,
    creation_ms: int | None = None,
    lane_adv: float = -450.0,
    cs_10: int = 62,
    kp: float = 0.72,
    dmg_share: float = 0.34,
    dpm: float = 980.0,
    deaths: int = 3,
    role: str = "BOTTOM",
) -> dict[str, Any]:
    return {
        "metadata": {"matchId": match_id},
        "info": {
            "queueId": queue_id,
            "gameCreation": creation_ms or int(time.time() * 1000),
            "gameDuration": duration_s,
            "participants": [
                {
                    "puuid": puuid,
                    "teamId": 100,
                    "championId": champ_id,
                    "teamPosition": role,
                    "win": win,
                    "gameEndedInEarlySurrender": early_surrender,
                    "kills": 10,
                    "deaths": deaths,
                    "assists": 12,
                    "totalMinionsKilled": 265,
                    "neutralMinionsKilled": 18,
                    "goldEarned": 16800,
                    "totalDamageDealtToChampions": int(dpm * (duration_s / 60.0)),
                    "damageDealtToTurrets": 4200,
                    "damageDealtToObjectives": 11500,
                    "timeCCingOthers": 18,
                    "totalHealsOnTeammates": 0,
                    "totalDamageShieldedOnTeammates": 0,
                    "doubleKills": 2,
                    "tripleKills": 1,
                    "quadraKills": 0,
                    "pentaKills": 0,
                    "visionScore": 26,
                    "challenges": {
                        "killParticipation": kp,
                        "teamDamagePercentage": dmg_share,
                        "damagePerMinute": dpm,
                        "goldPerMinute": 465.0,
                        "damageTakenOnTeamPercentage": 0.14,
                        "laningPhaseGoldExpAdvantage": lane_adv,
                        "maxCsAdvantageOnLaneOpponent": -14.0,
                        "laneMinionsFirst10Minutes": cs_10,
                        "turretPlatesTaken": 1,
                        "soloKills": 0,
                        "visionScorePerMinute": 0.72,
                        "multikills": 3,
                        "takedownsFirst25Minutes": 6,
                        "takedowns": 22,
                    },
                },
                {
                    "puuid": "enemy-adc-puuid",
                    "teamId": 200,
                    "championId": opp_champ_id,
                    "teamPosition": role,
                    "win": not win,
                    "kills": 6,
                    "deaths": 7,
                    "assists": 5,
                    "totalMinionsKilled": 240,
                    "neutralMinionsKilled": 4,
                    "goldEarned": 14200,
                    "totalDamageDealtToChampions": 22000,
                },
            ],
        },
    }


def _kog_teamfighter_matches(dd: DataDragonService, n: int = 16) -> list[dict[str, Any]]:
    now_ms = int(time.time() * 1000)
    out: list[dict[str, Any]] = []
    for i in range(n):
        # Mostly wins long 33m+ games on Kog'Maw/Jinx style with weak early lane & huge teamfight DPS
        is_long = i < int(n * 0.75)
        dur = 2160 if is_long else 1320
        won = True if is_long else (i % 4 == 0)
        feat = extract_riot_match_features(
            _sample_riot_match(
                f"NA1_{1000 + i}",
                "kog-puuid",
                champ_id=96,
                duration_s=dur,
                win=won,
                creation_ms=now_ms - i * 3600_000,
                lane_adv=-650.0,
                cs_10=58,
                kp=0.78,
                dmg_share=0.36,
                dpm=1050.0 if is_long else 540.0,
                deaths=3,
            ),
            "kog-puuid",
            dd,
        )
        assert feat is not None
        out.append(feat)
    return out


def test_sqlite_player_matches_dedupe_cap_and_prune_exemption(tmp_path) -> None:
    cache = SqliteCache(tmp_path / "dna.db")
    # Insert 210 matches; cap should retain newest 200 and survive prune_expired()
    batch = [
        {
            "match_id": f"NA1_{i}",
            "source": "riot_api",
            "queue_id": 420,
            "game_creation_ms": 1_700_000_000_000 + i * 1000,
            "game_duration_s": 1950,
            "champion_id": 96,
            "champion_name": "Kog'Maw",
            "role": "BOTTOM",
            "win": i % 2 == 0,
            "stats": {"dpm": 920.0, "kp": 0.7},
        }
        for i in range(210)
    ]
    inserted = cache.upsert_player_matches("na1:kog#na1", batch, max_per_player=200)
    assert inserted == 210
    # Re-upserting existing IDs keeps total capped at 200
    cache.upsert_player_matches("na1:kog#na1", batch[:5], max_per_player=200)
    ids = cache.get_player_match_ids("na1:kog#na1")
    assert len(ids) == 200
    assert "NA1_209" in ids and "NA1_0" not in ids

    # Expired TTL entries get pruned; player_matches & player_playstyle_cache are preserved!
    cache.set("temp:expired", {"x": 1}, ttl_seconds=-10)
    cache.set_playstyle_cache(
        "na1:kog#na1",
        match_count=200,
        newest_match_id="NA1_209",
        data_fingerprint="fp123",
        stats_vector={"archetype": "Scaling Teamfighter"},
        ai_summary={"archetype": "Scaling Teamfighter", "summary": "Late-game carry.", "highlights": ["32m+ 75% WR"]},
        ai_model="gemini-helium",
    )
    assert cache.prune_expired() == 1
    assert len(cache.get_player_matches("na1:kog#na1", limit=250)) == 200
    cached_ps = cache.get_playstyle_cache("na1:kog#na1")
    assert cached_ps is not None
    assert cached_ps["data_fingerprint"] == "fp123"
    assert cached_ps["ai_model"] == "gemini-helium"
    assert cached_ps["ai_summary"]["highlights"] == ["32m+ 75% WR"]
    cache.close()


def test_match_feature_extraction_filters_excluded_queues_remakes_and_aram(tmp_path) -> None:
    dd = DataDragonService(cache=SqliteCache(tmp_path / "ext.db"))

    # Valid Riot SR match captures challenges + direct lane-opponent delta
    feat = extract_riot_match_features(
        _sample_riot_match("NA1_1", "p1", duration_s=2040, lane_adv=-420.0, kp=0.71),
        "p1",
        dd,
    )
    assert feat is not None
    assert feat["source"] == "riot_api"
    assert feat["role"] == "BOTTOM"
    assert feat["stats"]["opp_cs_diff"] == 39.0  # (265+18) - (240+4)
    assert feat["stats"]["opp_gold_diff"] == 2600.0  # 16800 - 14200
    assert feat["stats"]["lane_gold_xp_adv"] == -420.0

    # Excluded queues & remakes dropped
    for q in (0, 1700, 1710, 2300):
        assert extract_riot_match_features(_sample_riot_match(f"Q_{q}", "p1", queue_id=q), "p1", dd) is None
    assert extract_riot_match_features(_sample_riot_match("REM1", "p1", duration_s=180), "p1", dd) is None
    assert extract_riot_match_features(_sample_riot_match("REM2", "p1", early_surrender=True), "p1", dd) is None

    # OP.GG nested match shape extraction + timeline slopes + exclusions
    opgg_row = {
        "id": "NA1_9001",
        "created_at": "2026-12-30T20:00:00Z",
        "game_type": "SOLORANKED",
        "game_length_second": 2100,
        "participants": [
            {
                "champion_id": 96,
                "champion_name": "Kog'Maw",
                "team_key": "BLUE",
                "position": "ADC",
                "stats": {
                    "result": "WIN",
                    "kill": 9,
                    "death": 2,
                    "assist": 11,
                    "minion_kill": 270,
                    "neutral_minion_kill": 10,
                    "gold_earned": 16500,
                    "total_damage_dealt_to_champions": 42000,
                    "total_damage_taken": 15000,
                    "total_heal": 2000,
                    "time_ccing_others": 14,
                    "ward_place": 12,
                    "vision_wards_bought_in_game": 2,
                    "largest_multi_kill": 3,
                    "op_score": 8.4,
                    "op_score_timeline": [
                        {"second": 300, "score": 4.8},
                        {"second": 900, "score": 6.2},
                        {"second": 1800, "score": 8.9},
                    ],
                    "op_score_timeline_analysis": {"left": "UP", "right": "UP", "last": "EXCELLENT"},
                },
            }
        ],
        "teams": [
            {"key": "BLUE", "game_stat": {"is_win": True, "champion_kill": 28, "gold_earned": 65000}},
        ],
    }
    opgg_feat = extract_opgg_match_features(opgg_row, dd)
    assert opgg_feat is not None
    assert opgg_feat["source"] == "opgg_mcp"
    assert opgg_feat["role"] == "BOTTOM"
    assert opgg_feat["stats"]["timeline_left_slope"] == "UP"
    assert opgg_feat["stats"]["timeline_last"] == "EXCELLENT"
    assert opgg_feat["stats"]["timeline_late_score"] > opgg_feat["stats"]["timeline_early_score"]

    for bad_type in ("CUSTOM", "CUSTOM_GAME", "ARENA", "CHERRY", "BRAWL"):
        assert extract_opgg_match_features({**opgg_row, "game_type": bad_type}, dd) is None
    assert extract_opgg_match_features({**opgg_row, "game_length_second": 240}, dd) is None

    # ARAM games do not pollute SR Playstyle DNA
    aram_feat = extract_riot_match_features(_sample_riot_match("ARAM_1", "p1", queue_id=450, role=""), "p1", dd)
    sr_dna = compute_playstyle_profile([aram_feat] if aram_feat else [], ddragon=dd)
    assert sr_dna.sample_games == 0 and sr_dna.confidence == 0.0


@pytest.mark.asyncio
async def test_opgg_zero_key_summoner_sync_never_requests_elo(tmp_path) -> None:
    cache = SqliteCache(tmp_path / "opgg_zero.db")
    dd = DataDragonService(cache=cache)
    opgg = OpggMcpClient(mcp_url="https://mcp-api.op.gg/mcp", cache=cache)
    captured_calls: list[tuple[str, dict[str, Any]]] = []

    async def _fake_call_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        captured_calls.append((tool_name, arguments))
        if tool_name == "lol_get_summoner_profile":
            return {
                "data": {
                    "summoner": {
                        "puuid": "opgg-puuid-1",
                        "ranked_most_champions": {
                            "my_champion_stats": [
                                {
                                    "id": 96,
                                    "play": 40,
                                    "win": 26,
                                    "lose": 14,
                                    "game_second": 40 * 2040,
                                    "basic": {
                                        "kill": 320,
                                        "death": 160,
                                        "assist": 360,
                                        "kill_participation": 26.0,
                                        "damage_to_champion": 1_360_000,
                                        "damage_participation": 12.8,
                                        "damage_distribution": 6.4,
                                        "cs": 10000,
                                        "gold": 620000,
                                        "vision_score": 960,
                                        "ward_placed": 400,
                                        "ward_kill": 160,
                                        "vision_ward": 80,
                                        "op_score": 280,
                                        "lane_score": 1640,
                                        "lane_score_count": 40,
                                        "lane_lead": 14,
                                        "double_kill": 40,
                                        "triple_kill": 10,
                                        "quadra_kill": 2,
                                        "penta_kill": 0,
                                    },
                                    "extend": {
                                        "lane_cs_10_minute": 2480,
                                        "jungle_cs_10_minute": 0,
                                        "lane_advantage_7_minute": 8,
                                        "solo_kill": 6,
                                        "turret_kill": 50,
                                        "damage_to_turret": 180000,
                                        "damage_to_objective": 420000,
                                        "damage_taken": 640000,
                                        "damage_self_mitigated": 320000,
                                        "cc_score": 400,
                                        "cc": 320,
                                        "heal_to_team": 0,
                                        "shield_to_team": 0,
                                        "save_ally": 0,
                                    },
                                }
                            ]
                        },
                    }
                }
            }
        return {
            "data": {
                "game_history": [
                    {
                        "id": "NA1_777",
                        "created_at": "2026-12-30T19:00:00Z",
                        "game_type": "SOLORANKED",
                        "game_length_second": 2100,
                        "participants": [
                            {
                                "champion_id": 96,
                                "champion_name": "Kog'Maw",
                                "team_key": "BLUE",
                                "position": "ADC",
                                "stats": {
                                    "result": "WIN",
                                    "kill": 10,
                                    "death": 2,
                                    "assist": 9,
                                    "minion_kill": 265,
                                    "neutral_minion_kill": 12,
                                    "gold_earned": 16200,
                                    "total_damage_dealt_to_champions": 39500,
                                    "total_damage_taken": 14000,
                                    "op_score": 8.2,
                                    "op_score_timeline": [
                                        {"second": 300, "score": 5.0},
                                        {"second": 1800, "score": 8.8},
                                    ],
                                    "op_score_timeline_analysis": {"left": "UP", "right": "UP", "last": "EXCELLENT"},
                                },
                            }
                        ],
                        "teams": [{"key": "BLUE", "game_stat": {"is_win": True, "champion_kill": 27}}],
                    }
                ]
            }
        }

    opgg.call_tool = _fake_call_tool  # type: ignore[method-assign]
    riot = RiotApiClient(secrets=SecretStore(), ddragon=dd, cache=cache, opgg=opgg)
    # Zero RIOT_API_KEY configured!
    prof = await riot.get_player_profile("ScaleMain", "NA1", "na1", preferred_role="BOTTOM", force_refresh=True)
    assert prof.data_source == "opgg_profile"
    assert prof.playstyle is not None
    # Edge case check: 1 recent SR match + 40-game season_stats must still produce confident DNA!
    assert prof.playstyle.confidence > 0.5
    assert prof.playstyle.sample_games >= 40
    assert prof.playstyle.axes.scale > 0.0

    # Strict Riot compliance: NEVER request elo / previous_season_tiers / current_season_high_tiers
    for tool_name, args in captured_calls:
        fields_blob = " ".join(args.get("desired_output_fields", [])).lower()
        assert "elo" not in fields_blob, f"{tool_name} requested elo: {fields_blob}"
        assert "previous_season_tiers" not in fields_blob
        assert "current_season_high_tiers" not in fields_blob

    # Subsequent call hits cached OP.GG profile
    cached_prof = await riot.get_player_profile("ScaleMain", "NA1", "na1", preferred_role="BOTTOM")
    assert cached_prof.data_source == "opgg_profile_cached"
    assert cached_prof.playstyle is not None
    cache.close()


def test_lcu_current_summoner_allowlist_and_platform_inference(tmp_path) -> None:
    assert "/lol-summoner/v1/current-summoner" in ALLOWED_LCU_ENDPOINTS
    assert len(ALLOWED_LCU_ENDPOINTS) == 4

    settings_file = tmp_path / "LeagueClientSettings.yaml"
    settings_file.write_text('install:\n  globals:\n    region: "EUW"\n', encoding="utf-8")
    assert _infer_platform_from_settings(tmp_path / "lockfile", "CUSTOM") == "euw1"
    assert _infer_platform_from_settings(tmp_path / "missing_dir" / "lockfile", "KR1") == "kr"
    assert _infer_platform_from_settings(tmp_path / "missing_dir" / "lockfile", "NA1") == "na1"

    watcher = LcuWatcher(ddragon=DataDragonService(), on_draft_update=AsyncMock())
    assert watcher.local_summoner is None


@pytest.mark.asyncio
async def test_kogmaw_scaling_teamfighter_pick_transfer_and_ban_shield(tmp_path) -> None:
    cache = SqliteCache(tmp_path / "kog.db")
    dd = DataDragonService(cache=cache)
    kog_matches = _kog_teamfighter_matches(dd, n=16)
    kog_dna = compute_playstyle_profile(kog_matches, ddragon=dd)

    assert kog_dna.confidence > 0.55
    assert kog_dna.axes.scale > 0.25
    assert kog_dna.axes.tf > 0.25
    assert kog_dna.axes.lane < 0.0
    assert kog_dna.duration_curve["late_32"].win_rate > kog_dna.duration_curve["early_25"].win_rate

    # Zero-shot Pick transfer: Kog'Maw is banned -> unplayed Jinx/Smolder/Twitch beat equal-WR Draven/Lucian
    jinx_fit = score_champion_playstyle_fit("Jinx", "BOTTOM", kog_dna, ddragon=dd, personal_games=0, meta_wr=51.5)
    smolder_fit = score_champion_playstyle_fit("Smolder", "BOTTOM", kog_dna, ddragon=dd, personal_games=0, meta_wr=51.5)
    draven_fit = score_champion_playstyle_fit("Draven", "BOTTOM", kog_dna, ddragon=dd, personal_games=0, meta_wr=51.5)
    lucian_fit = score_champion_playstyle_fit("Lucian", "BOTTOM", kog_dna, ddragon=dd, personal_games=0, meta_wr=51.5)
    assert jinx_fit["style_score"] > draven_fit["style_score"] + 4.0
    assert smolder_fit["style_score"] > lucian_fit["style_score"] + 3.0
    assert jinx_fit["is_style_fit"] is True

    # Suitability gate zeroes positive playstyle bonus on comp error
    gated_fit = score_champion_playstyle_fit("Jinx", "BOTTOM", kog_dna, ddragon=dd, draft_suitability=0.0, meta_wr=51.5)
    assert gated_fit["style_score"] == 0.0

    # End-to-end DraftAdvisorAgent Pick & Ban scoring with equal OP.GG WR
    bot_meta = [
        ChampionMetaStats(champion_name="Kog'Maw", role="BOTTOM", tier=1, win_rate=52.0, win_rate_rank=1, pick_rate=5.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Jinx", role="BOTTOM", tier=1, win_rate=51.5, win_rate_rank=2, pick_rate=12.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Smolder", role="BOTTOM", tier=1, win_rate=51.5, win_rate_rank=3, pick_rate=8.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Twitch", role="BOTTOM", tier=2, win_rate=51.5, win_rate_rank=4, pick_rate=4.5, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Draven", role="BOTTOM", tier=1, win_rate=51.5, win_rate_rank=5, pick_rate=6.5, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Lucian", role="BOTTOM", tier=2, win_rate=51.5, win_rate_rank=6, pick_rate=7.5, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Caitlyn", role="BOTTOM", tier=1, win_rate=51.5, win_rate_rank=7, pick_rate=14.0, data_source="opgg_mcp"),
    ]
    sup_meta = [
        ChampionMetaStats(champion_name="Blitzcrank", role="UTILITY", tier=1, win_rate=51.2, win_rate_rank=1, pick_rate=8.3, ban_rate=14.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Nautilus", role="UTILITY", tier=2, win_rate=50.5, win_rate_rank=2, pick_rate=11.0, ban_rate=9.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Janna", role="UTILITY", tier=1, win_rate=51.4, win_rate_rank=3, pick_rate=5.0, ban_rate=2.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Braum", role="UTILITY", tier=1, win_rate=51.2, win_rate_rank=4, pick_rate=5.2, ban_rate=2.0, data_source="opgg_mcp"),
    ]
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", cache=cache)

    async def _mock_all():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": sup_meta}

    opgg.get_all_roles_meta = _mock_all  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, LLMRouter(cfg, SecretStore()))
    prof = PlayerProfile(
        riot_id="KogTF#NA1",
        game_name="KogTF",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="kog-puuid",
        primary_role="BOTTOM",
        playstyle=kog_dna,
        data_source="riot_api",
    )
    draft_pick = DraftState(
        in_champ_select=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=3,
        local_role="BOTTOM",
        is_my_turn=True,
        turn_action_type="pick",
        my_team=[
            DraftSlot(cell_id=0, display_label="Ally 1", assigned_role="TOP", champion_name="Aatrox", locked_in=True),
            DraftSlot(cell_id=1, display_label="Ally 2", assigned_role="JUNGLE", champion_name="Sejuani", locked_in=True),
            DraftSlot(cell_id=2, display_label="Ally 3", assigned_role="MIDDLE", champion_name="Orianna", locked_in=True),
            DraftSlot(cell_id=3, display_label="You", is_self=True, assigned_role="BOTTOM", is_acting_now=True, action_type="pick"),
            DraftSlot(cell_id=4, display_label="Ally 4", assigned_role="UTILITY", champion_name="Lulu", locked_in=True),
        ],
        their_team=[
            DraftSlot(cell_id=5, display_label="Enemy 1", assigned_role="TOP", champion_name="Malphite", locked_in=True),
            DraftSlot(cell_id=6, display_label="Enemy 2", assigned_role="JUNGLE", champion_name="Jarvan IV", locked_in=True),
            DraftSlot(cell_id=7, display_label="Enemy 3", assigned_role="MIDDLE", champion_name="Syndra", locked_in=True),
            DraftSlot(cell_id=8, display_label="Enemy 4"),
            DraftSlot(cell_id=9, display_label="Enemy 5"),
        ],
        their_bans=[BanEntry(champion_name="Kog'Maw")],
    )
    pick_rec = await agent.recommend_non_llm(draft_pick, prof, refining_with_ai=False)
    top3 = [r.champion_name for r in pick_rec.recommendations[:3]]
    assert set(top3).issubset({"Jinx", "Smolder", "Twitch"}), f"Expected scaling teamfight ADCs, got {top3}"

    # 4-AD critical team comp check: when allies are 3 pure AD, AP/MIXED still dominates even playstyle!
    draft_skew = draft_pick.model_copy(deep=True)
    draft_skew.my_team[0].champion_name = "Garen"
    draft_skew.my_team[1].champion_name = "Viego"
    draft_skew.my_team[2].champion_name = "Zed"
    draft_skew.my_team[4].champion_name = "Thresh"
    skew_rec = await agent.recommend_non_llm(draft_skew, prof, refining_with_ai=False)
    assert skew_rec.recommendations[0].damage_type in {"AP", "MIXED"}

    # Ban Playstyle Shield: Draven/Caitlyn bullies + Blitzcrank/Nautilus hook sups boosted for weak-lane scaler
    draven_ban = score_ban_playstyle_shield("Draven", "BOTTOM", "BOTTOM", kog_dna, pick_rate=6.5, eff_wr=51.5, ddragon=dd)
    blitz_ban = score_ban_playstyle_shield("Blitzcrank", "UTILITY", "BOTTOM", kog_dna, pick_rate=8.3, eff_wr=51.2, ddragon=dd)
    assert draven_ban["is_style_shield"] and draven_ban["ban_bonus"] > 0
    assert blitz_ban["is_style_shield"] and blitz_ban["is_bot_partner_threat"] is True

    # Lane-dominant early snowballer shields against safe neutralizers/disengage (Janna/Braum)
    snowball_axes = PlaystyleAxes(lane=0.75, scale=-0.55, tf=-0.1, aggro=0.65, surv=0.1, macro=-0.2)
    snowball_dna = PlayerPlaystyleProfile(
        archetype="Lane-Dominant Snowballer",
        sample_games=25,
        confidence=0.76,
        axes=snowball_axes,
        by_role={"BOTTOM": snowball_axes},
        by_role_games={"BOTTOM": 25},
    )
    janna_ban = score_ban_playstyle_shield("Janna", "UTILITY", "BOTTOM", snowball_dna, pick_rate=5.0, eff_wr=51.4, ddragon=dd)
    assert janna_ban["is_style_shield"] and janna_ban["ban_bonus"] > 0

    # Prompt budget invariants with active Playstyle DNA
    prep_p = await agent._prepare_context(draft_pick, prof, enrich_live_matchups=False)
    prompt_p = agent._build_user_prompt(prep_p["context"], prof)
    assert json.loads(prompt_p)["dna"]["id"] == kog_dna.archetype
    schema_len = len(json.dumps(compact_llm_json_schema(), separators=(",", ":")))
    assert "Pick ONLY from cands" in DRAFT_SYSTEM_INSTRUCTION
    assert "COUNTERS, WIN RATE & COMP FIT OVER MASTERY" in DRAFT_SYSTEM_INSTRUCTION
    assert len(DRAFT_SYSTEM_INSTRUCTION) <= 850
    assert len(DRAFT_SYSTEM_INSTRUCTION) + len(prompt_p) + schema_len < 4700
    assert format_playstyle_for_prompt(kog_dna, "BOTTOM", "ban") is not None
    cache.close()


@pytest.mark.asyncio
async def test_ai_playstyle_refiner_caching_compliance_and_cli_stream_isolation(tmp_path) -> None:
    cache = SqliteCache(tmp_path / "ai_ps.db")
    base = PlayerPlaystyleProfile(
        archetype="Scaling Teamfighter",
        summary="Weak early lane, excels in 32m+ teamfights.",
        sample_games=20,
        confidence=0.71,
        axes=PlaystyleAxes(lane=-0.55, scale=0.8, tf=0.75, aggro=-0.2, surv=0.25, macro=-0.1),
        highlights=["32m+ 72% WR", "Teamfight 88", "Lane 23"],
        data_fingerprint="fp-20",
    )

    class _FakeRouter:
        def __init__(self, payload: dict[str, Any]):
            self.payload = payload
            self.calls = 0

        async def route_structured_json(self, system_instruction, user_prompt, json_schema):
            self.calls += 1
            return self.payload, "gemini_api", "gemini-helium", TokenUsage(total_tokens=120)

    # 1. Prohibited MMR/ELO text is rejected cleanly (never leaks into profile)
    bad_router = _FakeRouter({"archetype": "Hidden MMR Climber", "summary": "Estimated MMR 2100 carry.", "highlights": ["High ELO"]})
    rejected = await refine_playstyle_with_ai(base, bad_router, cache=cache, player_key="na1:p#na1")
    assert rejected.ai_refined is False
    assert "MMR" not in rejected.summary and "ELO" not in " ".join(rejected.highlights)

    # 2. Valid refinement caches & skips re-calling when < 5 new matches elapsed
    good_router = _FakeRouter(
        {
            "archetype": "Patient Hypercarry",
            "summary": "Absorbs lane pressure and closes late teamfights with high DPS.",
            "highlights": ["32m+ 72% WR", "Teamfight 88", "Low Deaths"],
        }
    )
    refined = await refine_playstyle_with_ai(base, good_router, cache=cache, player_key="na1:p#na1")
    assert refined.ai_refined is True and refined.archetype == "Patient Hypercarry"
    assert good_router.calls == 1

    plus_3 = base.model_copy(update={"sample_games": 23, "data_fingerprint": "fp-23"})
    reused = await refine_playstyle_with_ai(plus_3, good_router, cache=cache, player_key="na1:p#na1")
    assert reused.ai_refined is True and reused.archetype == "Patient Hypercarry"
    assert good_router.calls == 1  # skipped because < 5 new matches!

    # 3. AntigravityCliProvider.generate_structured_json uses one-shot _run_cli and preserves _stream_proc
    cfg = AppConfig()
    cli = AntigravityCliProvider(cfg.llm.providers["antigravity_cli"])
    cli._binary_path = lambda: "/usr/bin/agy"  # type: ignore[method-assign]
    sentinel_proc = object()
    cli._stream_proc = sentinel_proc  # type: ignore[assignment]
    cli._run_cli = AsyncMock(  # type: ignore[method-assign]
        return_value=(
            0,
            json.dumps(
                {
                    "status": "SUCCESS",
                    "structured_output": {
                        "archetype": "Scaling Carry",
                        "summary": "Strong late teamfighter.",
                        "highlights": ["32m+ WR"],
                    },
                    "usage": {"total_tokens": 90},
                }
            ),
            "",
        )
    )
    data, pid, _, _ = await cli.generate_structured_json("sys", "usr", {"type": "object"})
    assert pid == "antigravity_cli" and data["archetype"] == "Scaling Carry"
    assert cli._stream_proc is sentinel_proc
    cache.close()


def test_api_playstyle_endpoint_and_zero_key_sync(tmp_path) -> None:
    cfg = AppConfig()
    cfg.lcu.enabled = False
    cfg.updates.enabled = False
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["statistical_fallback"]
    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "api_dna.db",
        start_lcu=False,
    )
    state = app.state.container

    with TestClient(app) as client:
        r0 = client.get("/api/player/playstyle")
        assert r0.status_code == 200
        body0 = r0.json()
        assert body0["stored_matches_count"] == 0
        assert "auto_detected_summoner" in body0

        # Zero-key sync succeeds gracefully via OP.GG mocked response
        async def _mock_opgg_sync(game_name: str, tag_line: str, platform: str = "na1", limit: int = 20):
            return {
                "puuid": "api-opgg-puuid",
                "season_stats": [
                    {
                        "id": 96,
                        "play": 30,
                        "win": 20,
                        "lose": 10,
                        "game_second": 30 * 2100,
                        "basic": {"kill": 240, "death": 110, "assist": 270, "kill_participation": 20.5, "damage_to_champion": 1_050_000, "damage_participation": 10.2, "damage_distribution": 4.8, "cs": 7800, "gold": 480000, "vision_score": 700, "op_score": 210, "lane_score": 1200, "lane_score_count": 30, "lane_lead": 9},
                        "extend": {"lane_cs_10_minute": 1800, "lane_advantage_7_minute": 5, "solo_kill": 3, "turret_kill": 35, "damage_to_turret": 120000, "damage_to_objective": 300000},
                    }
                ],
                "matches": [],
            }

        state.opgg.get_summoner_profile_and_matches = _mock_opgg_sync  # type: ignore[method-assign]
        rs = client.post(
            "/api/player/sync",
            json={"game_name": "KogApi", "tag_line": "NA1", "platform": "na1", "preferred_role": "BOTTOM", "force_refresh": True},
        )
        assert rs.status_code == 200
        synced = rs.json()
        assert synced["data_source"] == "opgg_profile"
        assert synced["playstyle"]["confidence"] > 0.5

        r1 = client.get("/api/player/playstyle")
        assert r1.status_code == 200
        assert r1.json()["playstyle"]["archetype"] == synced["playstyle"]["archetype"]
