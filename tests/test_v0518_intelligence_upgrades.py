"""Comprehensive v0.5.18 tests for Live Recent-Pool Ban Shield, Trajectory & Momentum, Win-Condition Diagnostics, and Zero-Key Recency Separation."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from draftsage.agent.draft_agent import (
    DRAFT_SYSTEM_INSTRUCTION,
    DraftAdvisorAgent,
    _select_recent_pool_targets,
)
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import compact_llm_json_schema
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import DraftSlot, DraftState
from draftsage.services.opgg_mcp import ChampionMetaStats, MatchupEdge, OpggMcpClient
from draftsage.services.playstyle import (
    PlayerPlaystyleProfile,
    PlaystyleAxes,
    WinConditionProfile,
    compute_playstyle_profile,
    format_playstyle_for_prompt,
    refine_playstyle_with_ai,
    score_champion_playstyle_fit,
)
from draftsage.services.riot_api import (
    ChampionMasterySummary,
    PlayerProfile,
    RecentChampionPerf,
    RiotApiClient,
    _compute_sr_account_momentum,
)


def _make_match(
    mid: str,
    cid: int,
    cname: str,
    role: str,
    win: bool,
    ts_ms: int,
    *,
    queue_id: int = 420,
    dur_s: int = 1860,
    lane_gx: float = 0.0,
    cs_adv: float = 0.0,
    plates: int = 0,
    solo_kills: int = 0,
    kp: float = 0.55,
    deaths: int = 3,
    kills: int = 7,
    assists: int = 7,
    dmg_share: float = 0.25,
) -> dict[str, Any]:
    return {
        "match_id": mid,
        "source": "riot_api",
        "queue_id": queue_id,
        "game_creation_ms": ts_ms,
        "game_duration_s": dur_s,
        "champion_id": cid,
        "champion_name": cname,
        "role": role,
        "win": win,
        "stats": {
            "kills": kills,
            "deaths": deaths,
            "assists": assists,
            "cs_per_min": 8.0,
            "dpm": 720.0,
            "gpm": 440.0,
            "kp": kp,
            "dmg_share": dmg_share,
            "dmg_taken_share": 0.16,
            "lane_gold_xp_adv": lane_gx,
            "cs_adv_lane": cs_adv,
            "cs_at_10": 78.0 if lane_gx > 0 else 64.0,
            "plates": plates,
            "solo_kills": solo_kills,
            "turret_dmg": 2800.0,
            "obj_dmg": 4200.0,
            "cc_time": 20.0,
            "heal_shield": 200.0,
            "vision_pm": 0.9,
            "multikills": 1 if win else 0,
            "early_takedown_ratio": 0.65 if lane_gx > 0 else 0.42,
        },
    }


def test_upgrade4_momentum_recency_trend_and_backward_compat(tmp_path) -> None:
    dd = DataDragonService()
    cache = SqliteCache(tmp_path / "u4.db")
    base_ms = 1_760_000_000_000

    # Build 16 SR matches (newest-first timestamps) + 2 ARAM losses at the very top that MUST be ignored by SR momentum
    matches: list[dict[str, Any]] = [
        _make_match("ARAM1", 51, "Caitlyn", "ARAM", False, base_ms + 2_000_000, queue_id=450),
        _make_match("ARAM2", 51, "Caitlyn", "ARAM", False, base_ms + 1_900_000, queue_id=2400),
    ]
    # Newest 10 SR: 8W 2L (starts with W4 streak!)
    sr_wins = [True, True, True, True, False, True, True, True, False, True, False, False, False, True, False, False]
    for i, won in enumerate(sr_wins):
        # First 8 games include 6 Jinx games (5W 1L -> rising trend vs older 4L)
        if i < 6:
            cname, cid = "Jinx", 222
            w_override = i != 4
        elif i < 10:
            cname, cid = "Jinx", 222
            w_override = False
        else:
            cname, cid = "Kog'Maw", 96
            w_override = won
        matches.append(
            _make_match(
                f"SR_{i}",
                cid,
                cname,
                "BOTTOM",
                won if i >= 10 else w_override,
                base_ms - i * 3_600_000,
                queue_id=420,
            )
        )

    streak, rec10, mom = _compute_sr_account_momentum(matches)
    assert streak == "W4"
    assert rec10 == 50.0  # i=0..3 True (4), i=4 False, i=5 True, i=6..9 False -> 5W/10 = 50.0%
    assert mom == 30.0  # 50.0% vs 16.7% (1W/6) -> clamped +30.0

    client = RiotApiClient(SecretStore(), dd, cache=cache)
    recent, primary_role, total_g, _wr = client._build_recent_from_matches(matches, "BOTTOM", window=30)
    assert primary_role == "BOTTOM"
    assert total_g == 18
    jinx = next(c for c in recent if c.champion_name == "Jinx")
    assert jinx.recent_games == 10
    assert jinx.recent_win_rate == 50.0
    assert jinx.last_played_ms == base_ms
    assert jinx.trend_delta > 20.0  # newest 5 (4W1L = 80%) vs older 5 (1W4L = 20%) -> clamped +35.0
    assert jinx.trend_delta == 35.0

    # Backward-compatible validation of old JSON without new v0.5.18 fields
    old_prof = PlayerProfile.model_validate(
        {
            "riot_id": "Old#NA1",
            "game_name": "Old",
            "tag_line": "NA1",
            "platform": "na1",
            "region": "americas",
            "puuid": "old-p",
            "recent_champions": [
                {
                    "champion_id": 96,
                    "champion_name": "Kog'Maw",
                    "champion_key": "KogMaw",
                    "icon_url": "",
                    "games": 8,
                    "wins": 5,
                    "losses": 3,
                    "win_rate": 62.5,
                    "avg_kills": 7.0,
                    "avg_deaths": 4.0,
                    "avg_assists": 7.0,
                    "kda": 3.5,
                    "avg_cs_per_min": 8.0,
                    "primary_role": "BOTTOM",
                }
            ],
        }
    )
    assert old_prof.account_streak == ""
    assert old_prof.recent_10_win_rate is None
    assert old_prof.recent_champions[0].recent_games == 0
    assert old_prof.recent_champions[0].trend_delta == 0.0
    cache.close()


@pytest.mark.asyncio
async def test_upgrade4_zero_key_opgg_preserves_recency_over_stale_season(tmp_path) -> None:
    dd = DataDragonService()
    cache = SqliteCache(tmp_path / "u4_opgg.db")
    base_ms = 1_760_500_000_000

    class _FakeOpgg:
        async def get_summoner_profile_and_matches(self, **kwargs):
            return {
                "puuid": "opgg-p",
                "season_stats_ranked": True,
                "season_stats": [
                    # Stale season main: 40 games, 48% WR (not played in recent matches!)
                    {"id": 51, "champion_name": "Caitlyn", "play": 40, "win": 19, "lose": 21, "position": "ADC"},
                    # Current weekly main: 25 season games at 40% WR, 6 games recently (5W1L=83.3% vs 19g@26.3% -> +35.0)
                    {"id": 96, "champion_name": "Kog'Maw", "play": 25, "win": 10, "lose": 15, "position": "ADC"},
                    # Rising weekly pick: 15 season games at 40% WR, 4 games recently (4W0L=100% -> recent-vs-season +35.0)
                    {"id": 222, "champion_name": "Jinx", "play": 15, "win": 6, "lose": 9, "position": "ADC"},
                ],
                "recent_champion_stats": [],
                "all_mode_stats": [],
                "matches": [
                    *[
                        {
                            "game_id": f"G{i}",
                            "game_type": "SOLORANKED",
                            "game_length_second": 1850,
                            "created_at": (base_ms - i * 3_600_000) / 1000.0,
                            "champion_id": 96,
                            "champion_name": "Kog'Maw",
                            "position": "ADC",
                            "is_win": i != 2,
                            "kill": 8,
                            "death": 3,
                            "assist": 7,
                            "minion_kill": 240,
                        }
                        for i in range(6)
                    ],
                    *[
                        {
                            "game_id": f"J{i}",
                            "game_type": "SOLORANKED",
                            "game_length_second": 1820,
                            "created_at": (base_ms - (10 + i) * 3_600_000) / 1000.0,
                            "champion_id": 222,
                            "champion_name": "Jinx",
                            "position": "ADC",
                            "is_win": True,
                            "kill": 9,
                            "death": 2,
                            "assist": 8,
                            "minion_kill": 250,
                        }
                        for i in range(4)
                    ],
                ],
            }

    client = RiotApiClient(SecretStore(), dd, cache=cache, opgg=_FakeOpgg())
    profile = await client.get_player_profile("Test", "NA1", "na1", preferred_role="BOTTOM", force_refresh=True)
    assert profile.data_source == "opgg_profile"
    assert profile.recent_champions[0].champion_name == "Kog'Maw"
    assert profile.recent_champions[1].champion_name == "Jinx"
    kog = profile.recent_champions[0]
    assert kog.games == 25
    assert kog.recent_games == 6
    assert kog.recent_win_rate == pytest.approx(83.3, abs=0.2)
    assert kog.last_played_ms > 0
    assert kog.trend_delta == 35.0  # 6g @ 83.3% vs earlier 19g @ 26.3% clamped to +35.0

    jinx = profile.recent_champions[1]
    assert jinx.games == 15
    assert jinx.recent_games == 4
    assert jinx.recent_win_rate == 100.0
    assert jinx.trend_delta == 35.0  # 100.0% recent vs 40.0% season clamped to +35.0

    cait = next(c for c in profile.recent_champions if c.champion_name == "Caitlyn")
    assert cait.games == 40
    assert cait.recent_games == 0
    assert cait.recent_win_rate is None
    assert profile.account_streak == "W2"
    cache.close()


@pytest.mark.asyncio
async def test_upgrade3_win_condition_diagnostics_and_scoring(tmp_path) -> None:
    dd = DataDragonService()
    cache = SqliteCache(tmp_path / "u3.db")
    base_ms = 1_760_000_000_000

    # Build a CS/plate lane-dominating player who wins 5/5 when ahead in lane and loses 4/5 when behind
    matches: list[dict[str, Any]] = []
    for i in range(12):
        won = i in {0, 1, 2, 3, 4, 5, 10}
        ahead = i < 6
        matches.append(
            _make_match(
                f"M_{i}",
                51 if ahead else 96,
                "Caitlyn" if ahead else "Kog'Maw",
                "BOTTOM",
                won,
                base_ms - i * 3_600_000,
                lane_gx=1200.0 if ahead else -1100.0,
                cs_adv=18.0 if ahead else -14.0,
                plates=2 if ahead else 0,
                solo_kills=0,
                kp=0.52,
                deaths=2 if won else 7,
            )
        )

    ps = compute_playstyle_profile(matches, ddragon=dd)
    wc = ps.win_conditions
    assert wc.win_games == 7
    assert wc.loss_games == 5
    assert wc.ahead_lane_games == 6
    assert wc.ahead_lane_win_rate == 100.0
    assert wc.behind_lane_games == 6
    assert wc.behind_lane_win_rate == pytest.approx(16.7, abs=0.2)
    assert wc.lane_win_method == "cs_plate_lead"
    assert "Snowballs leads" in wc.primary_win_path or "CS & plate" in wc.primary_win_path
    assert wc.account_streak == "W6"
    assert any("WR ahead" in h for h in ps.highlights)

    # Playstyle fit rewards strong lane bully over weak-lane scaler for snowball-dependent player
    cait_fit = score_champion_playstyle_fit("Caitlyn", "BOTTOM", ps, ddragon=dd, meta_wr=51.0)
    kog_fit = score_champion_playstyle_fit("Kog'Maw", "BOTTOM", ps, ddragon=dd, meta_wr=51.0)
    assert cait_fit["style_score"] > kog_fit["style_score"]

    # Prompt formatting includes compact `win` and `mom`
    compact_dna = format_playstyle_for_prompt(ps, "BOTTOM", "pick")
    assert compact_dna is not None
    assert "cs_lead" in compact_dna.get("win", "")
    assert "W6" in compact_dna.get("mom", "")

    # AI refiner includes win_cond in payload
    seen_prompts: list[str] = []

    class _FakeRouter:
        async def route_structured_json(self, system_instruction, user_prompt, json_schema):
            seen_prompts.append(user_prompt)
            return (
                {"archetype": "Lane Converter", "summary": "Wins with CS leads.", "highlights": ["100% WR ahead"]},
                "mock",
                "mock-m",
                {},
            )

    refined = await refine_playstyle_with_ai(ps, _FakeRouter(), cache=cache, player_key="p:k#1")
    assert refined.ai_refined is True
    assert "win_cond" in json.loads(seen_prompts[0])
    cache.close()


def test_upgrade2_trajectory_and_account_momentum_readiness() -> None:
    base_kwargs: dict[str, Any] = {
        "mastery_pts": 80_000,
        "mastery_level": 10,
        "personal_games": 8,
        "personal_wr": 52.0,
        "personal_kda": 2.9,
        "personal_role": "BOTTOM",
        "recent_streak": "W2",
        "target_role": "BOTTOM",
        "meta_wr": 50.5,
        "has_real_riot_profile": True,
        "has_real_masteries": True,
    }
    rising = StatisticalFallbackProvider.compute_personal_readiness(**base_kwargs, trend_delta=18.0)
    falling = StatisticalFallbackProvider.compute_personal_readiness(**base_kwargs, trend_delta=-18.0)
    assert rising["comfort_score"] > falling["comfort_score"]
    assert "up" in rising["prompt_tag"]
    assert "dn" in falling["prompt_tag"]

    # Tilt stabilization: account on L4 boosts steady comfort main and mildly penalizes novice high-skill gamble
    steady_normal = StatisticalFallbackProvider.compute_personal_readiness(**base_kwargs, account_streak="")
    steady_tilt = StatisticalFallbackProvider.compute_personal_readiness(**base_kwargs, account_streak="L4")
    assert steady_tilt["comfort_score"] > steady_normal["comfort_score"]

    novice_normal = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=2_000,
        personal_games=1,
        personal_wr=50.0,
        target_role="MIDDLE",
        traits=frozenset({"high_skill"}),
        has_real_riot_profile=True,
        has_real_masteries=True,
        account_streak="",
    )
    novice_tilt = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=2_000,
        personal_games=1,
        personal_wr=50.0,
        target_role="MIDDLE",
        traits=frozenset({"high_skill"}),
        has_real_riot_profile=True,
        has_real_masteries=True,
        account_streak="L4",
    )
    assert novice_tilt["comfort_score"] < novice_normal["comfort_score"]

    # Hot-hand ride: account W4 boosts hot recent main
    hot_base = StatisticalFallbackProvider.compute_personal_readiness(**base_kwargs, recent_games=5, account_streak="")
    hot_ride = StatisticalFallbackProvider.compute_personal_readiness(**base_kwargs, recent_games=5, account_streak="W4")
    assert hot_ride["comfort_score"] > hot_base["comfort_score"]


@pytest.mark.asyncio
async def test_upgrade1_live_recent_pool_ban_shield_prewarm_and_prompt_budget(tmp_path) -> None:
    dd = DataDragonService()
    cache = SqliteCache(tmp_path / "u1.db")
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", cache=cache)

    bot_meta = [
        ChampionMetaStats(champion_name="Kog'Maw", role="BOTTOM", tier=1, win_rate=51.8, win_rate_rank=1, pick_rate=5.5, ban_rate=3.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Jinx", role="BOTTOM", tier=1, win_rate=51.6, win_rate_rank=2, pick_rate=11.0, ban_rate=4.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Draven", role="BOTTOM", tier=2, win_rate=50.9, win_rate_rank=5, pick_rate=6.0, ban_rate=8.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Caitlyn", role="BOTTOM", tier=1, win_rate=51.1, win_rate_rank=4, pick_rate=14.0, ban_rate=9.0, data_source="opgg_mcp"),
        ChampionMetaStats(champion_name="Ashe", role="BOTTOM", tier=2, win_rate=50.5, win_rate_rank=6, pick_rate=9.0, ban_rate=2.0, data_source="opgg_mcp"),
    ]
    fetched_analyses: list[tuple[str, str]] = []
    live_analysis_map = {
        "kog'maw": ChampionMetaStats(
            champion_name="Kog'Maw",
            role="BOTTOM",
            win_rate=51.8,
            weak_against=[
                MatchupEdge(opponent="Draven", win_rate=44.5, delta=-5.5, games=800),
                # Positive WR edge (>50%) must NEVER be turned into a ban threat!
                MatchupEdge(opponent="Ashe", win_rate=51.5, delta=1.5, games=600),
            ],
            data_source="opgg_mcp",
        ),
        "jinx": ChampionMetaStats(
            champion_name="Jinx",
            role="BOTTOM",
            win_rate=51.6,
            weak_against=[
                MatchupEdge(opponent="Draven", win_rate=45.0, delta=-5.0, games=1100),
            ],
            data_source="opgg_mcp",
        ),
    }

    async def _mock_all():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": []}

    cached_live: dict[tuple[str, str], ChampionMetaStats] = {}

    async def _mock_fetch(name: str, role: str):
        key = (name.lower(), role.upper())
        fetched_analyses.append(key)
        stat = live_analysis_map.get(name.lower())
        if stat is not None:
            cached_live[key] = stat
        return stat

    def _mock_cached(name: str, role: str):
        return cached_live.get((name.lower(), role.upper()))

    opgg.get_all_roles_meta = _mock_all  # type: ignore[method-assign]
    opgg.get_champion_analysis = _mock_fetch  # type: ignore[method-assign]
    opgg.get_cached_champion_analysis = _mock_cached  # type: ignore[method-assign]

    # Build profile with hot recent mains (Kog'Maw & Jinx) + cold main (Caitlyn) + rusty mastery
    profile = PlayerProfile(
        riot_id="AdcMain#NA1",
        game_name="AdcMain",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="adc-p",
        primary_role="BOTTOM",
        account_streak="W3",
        momentum_delta=16.0,
        recent_champions=[
            RecentChampionPerf(champion_id=96, champion_name="Kog'Maw", champion_key="KogMaw", icon_url="", games=10, wins=7, losses=3, win_rate=70.0, avg_kills=9.0, avg_deaths=4.0, avg_assists=7.0, kda=4.0, avg_cs_per_min=8.4, primary_role="BOTTOM", recent_streak="W3", recent_games=6, recent_win_rate=83.3),
            RecentChampionPerf(champion_id=222, champion_name="Jinx", champion_key="Jinx", icon_url="", games=8, wins=5, losses=3, win_rate=62.5, avg_kills=8.0, avg_deaths=4.0, avg_assists=7.0, kda=3.75, avg_cs_per_min=8.6, primary_role="BOTTOM", recent_streak="W1", recent_games=4, recent_win_rate=75.0),
            RecentChampionPerf(champion_id=51, champion_name="Caitlyn", champion_key="Caitlyn", icon_url="", games=6, wins=2, losses=4, win_rate=33.3, avg_kills=5.0, avg_deaths=5.0, avg_assists=5.0, kda=2.0, avg_cs_per_min=7.8, primary_role="BOTTOM", recent_streak="L3", recent_games=3),
        ],
        masteries=[
            ChampionMasterySummary(
                champion_id=145,
                champion_name="Kai'Sa",
                champion_key="Kaisa",
                icon_url="",
                mastery_level=10,
                mastery_points=90_000,
                last_play_time=int((time.time() - 250 * 86400) * 1000),  # rusty >180d
            )
        ],
        comfort_pool=["Kog'Maw", "Jinx", "Caitlyn"],
        playstyle=PlayerPlaystyleProfile(
            archetype="Scaling Teamfighter",
            sample_games=20,
            confidence=0.71,
            axes=PlaystyleAxes(lane=-0.5, scale=0.8, tf=0.7, aggro=-0.1, surv=0.0, macro=0.0),
            by_role={"BOTTOM": PlaystyleAxes(lane=-0.5, scale=0.8, tf=0.7, aggro=-0.1, surv=0.0, macro=0.0)},
            by_role_games={"BOTTOM": 20},
            win_conditions=WinConditionProfile(win_games=12, loss_games=8, lane_win_method="farm_and_scale", account_streak="W3", momentum_delta=16.0),
        ),
        data_source="riot_api",
    )

    # _select_recent_pool_targets excludes cold Caitlyn & rusty Kai'Sa
    targets = _select_recent_pool_targets(
        profile, "BOTTOM", "", dd, {"kog'maw", "jinx", "draven", "caitlyn", "ashe"}
    )
    assert [t["champion"] for t in targets] == ["Kog'Maw", "Jinx"]
    assert targets[0]["weight"] == 1.0
    assert targets[1]["weight"] == 0.8

    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    agent = DraftAdvisorAgent(dd, opgg, LLMRouter(cfg, SecretStore()))

    draft_ban = DraftState(
        in_champ_select=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=3,
        local_role="BOTTOM",
        is_my_turn=True,
        turn_action_type="ban",
        my_team=[
            DraftSlot(cell_id=3, display_label="You", is_self=True, assigned_role="BOTTOM", is_acting_now=True, action_type="ban"),
        ],
        their_team=[],
    )

    # Before live enrichment, has_uncached_critical_opgg flags uncached recent mains!
    prep_cold = await agent._prepare_context(draft_ban, profile, turn_override="ban", enrich_live_matchups=False)
    assert agent.has_uncached_critical_opgg(prep_cold) is True

    # prewarm_draft_matchups warms top recent mains
    await agent.prewarm_draft_matchups(draft_ban, profile=profile)
    assert ("kog'maw", "BOTTOM") in fetched_analyses
    assert ("jinx", "BOTTOM") in fetched_analyses
    assert agent.has_uncached_critical_opgg(prep_cold) is False

    # Recommend bans using live recent-pool weaknesses
    ban_resp = await agent.recommend_non_llm(draft_ban, profile, turn_override="ban", refining_with_ai=False)
    top_ban = ban_resp.recommendations[0]
    assert top_ban.champion_name == "Draven"
    assert top_ban.tag == "Pool Protector Ban"
    assert "Kog'Maw" in top_ban.rationale and "Jinx" in top_ban.rationale
    assert "55.5% WR" in top_ban.rationale
    assert all(r.champion_name != "Ashe" or r.tag != "Pool Protector Ban" for r in ban_resp.recommendations)

    # Prompt carries multi-pool `pool_ctr` and obeys strict length & compliance budgets
    prep_live = await agent._prepare_context(draft_ban, profile, turn_override="ban", enrich_live_matchups=True)
    prompt_str = agent._build_user_prompt(prep_live["context"], profile)
    prompt_obj = json.loads(prompt_str)
    draven_cand = next(c for c in prompt_obj["cands"] if c["c"] == "Draven")
    assert draven_cand["pool_ctr"] == ["Kog'Maw+Jinx"]
    schema_len = len(json.dumps(compact_llm_json_schema(), separators=(",", ":")))
    assert len(DRAFT_SYSTEM_INSTRUCTION) <= 850
    assert len(DRAFT_SYSTEM_INSTRUCTION) + len(prompt_str) + schema_len < 4700

    # Hover dominance: hovering Jinx excludes Jinx from recent_pool_targets and HOVER_CTR stays dominant (pool_cap=10.0)
    draft_hover = draft_ban.model_copy(deep=True)
    draft_hover.my_team[0].intent_champion_name = "Jinx"
    prep_hover = await agent._prepare_context(draft_hover, profile, turn_override="ban", enrich_live_matchups=True)
    assert [t["champion"] for t in prep_hover["context"]["recent_pool_targets"]] == ["Kog'Maw"]
    scored_hover = StatisticalFallbackProvider.score_ban_candidates(prep_hover["context"])
    draven_hover = next(it for it in scored_hover if it["stat"]["champion_name"] == "Draven")
    assert "HOVER_CTR" in draven_hover["fit_tags"]
    assert draven_hover["hover_bonus"] > draven_hover["pool_bonus"]
    assert draven_hover["pool_bonus"] <= 10.0
    cache.close()
