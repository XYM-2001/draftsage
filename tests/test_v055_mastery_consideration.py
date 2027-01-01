"""Regression tests for v0.5.6 intelligent Personal EV mastery & match-history algorithm (no hard guarantee)."""

from __future__ import annotations

import json
import time
from unittest.mock import AsyncMock

import pytest

from draftsage.agent.draft_agent import DRAFT_SYSTEM_INSTRUCTION, DraftAdvisorAgent
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.base import LLMCallResult
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    ChampionRecommendation,
    DraftRecommendationPayload,
    compact_llm_json_schema,
)
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.draft_simulator import DraftSimulator
from draftsage.services.lcu_watcher import BanEntry, DraftSlot, DraftState
from draftsage.services.opgg_mcp import ChampionMetaStats, OpggMcpClient
from draftsage.services.riot_api import (
    ChampionMasterySummary,
    PlayerProfile,
    RecentChampionPerf,
    RiotApiClient,
)


def _make_agent(tmp_path) -> tuple[DataDragonService, OpggMcpClient, DraftAdvisorAgent]:
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline-v056"
    cache = SqliteCache(tmp_path / "v056.db")
    dd = DataDragonService(cache=cache)
    opgg = OpggMcpClient(
        mcp_url=cfg.opgg.mcp_url,
        cache=cache,
        ranking_priority="win_rate",
        min_pick_rate=1.0,
    )
    router = LLMRouter(cfg, SecretStore())
    return dd, opgg, DraftAdvisorAgent(ddragon=dd, opgg=opgg, router=router)


def _mastery(
    dd: DataDragonService, name: str, pts: int, lvl: int = 7, last_play_days_ago: int | None = None
) -> ChampionMasterySummary:
    info = dd.get_by_name(name)
    assert info is not None, f"Missing champion {name} in DataDragon"
    lpt = (
        int((time.time() - last_play_days_ago * 86400) * 1000)
        if last_play_days_ago is not None
        else 0
    )
    return ChampionMasterySummary(
        champion_id=info.champion_id,
        champion_name=info.name,
        champion_key=info.key,
        icon_url=info.icon_url,
        mastery_level=lvl,
        mastery_points=pts,
        last_play_time=lpt,
    )


def _recent(
    dd: DataDragonService,
    name: str,
    games: int,
    wins: int,
    role: str,
    *,
    kda: float = 3.2,
    streak: str = "",
) -> RecentChampionPerf:
    info = dd.get_by_name(name)
    assert info is not None, f"Missing champion {name} in DataDragon"
    return RecentChampionPerf(
        champion_id=info.champion_id,
        champion_name=info.name,
        champion_key=info.key,
        icon_url=info.icon_url,
        games=games,
        wins=wins,
        losses=games - wins,
        win_rate=round((wins / max(games, 1)) * 100.0, 1),
        avg_kills=6.0,
        avg_deaths=3.5,
        avg_assists=5.2,
        kda=kda,
        avg_cs_per_min=7.5,
        primary_role=role,
        recent_streak=streak,
    )


def _profile(
    masteries: list[ChampionMasterySummary] | None = None,
    recent: list[RecentChampionPerf] | None = None,
    role: str = "MIDDLE",
) -> PlayerProfile:
    m_list = masteries or []
    r_list = recent or []
    total_g = sum(r.games for r in r_list)
    total_w = sum(r.wins for r in r_list)
    comfort = list(
        dict.fromkeys([*(r.champion_name for r in r_list[:8]), *(m.champion_name for m in m_list[:8])])
    )[:12]
    return PlayerProfile(
        riot_id="SmartEV#NA1",
        game_name="SmartEV",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="test-v056-puuid",
        primary_role=role,
        total_recent_games=total_g,
        recent_win_rate=round((total_w / max(total_g, 1)) * 100.0, 1) if total_g else 0.0,
        masteries=m_list,
        recent_champions=r_list,
        comfort_pool=comfort,
        data_source="riot_api",
    )


def _simple_draft(
    *,
    my_role: str = "MIDDLE",
    allies: list[tuple[str, str]] | None = None,
    enemies: list[tuple[str, str]] | None = None,
    bans: list[str] | None = None,
) -> DraftState:
    roles = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
    ally_map = dict(allies or [])
    enemy_map = dict(enemies or [])
    my_team = [
        DraftSlot(
            cell_id=i,
            display_label="You" if r == my_role else f"Ally {i + 1}",
            is_self=(r == my_role),
            assigned_role=r,
            champion_name=ally_map.get(r, ""),
            locked_in=bool(ally_map.get(r, "")),
            is_acting_now=(r == my_role),
            action_type="pick" if r == my_role else "",
        )
        for i, r in enumerate(roles)
    ]
    their_team = [
        DraftSlot(
            cell_id=5 + i,
            display_label=f"Enemy {i + 1}",
            assigned_role=r,
            champion_name=enemy_map.get(r, ""),
            locked_in=bool(enemy_map.get(r, "")),
        )
        for i, r in enumerate(roles)
    ]
    return DraftState(
        in_champ_select=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=roles.index(my_role),
        local_role=my_role,
        is_my_turn=True,
        turn_action_type="pick",
        my_team=my_team,
        their_team=their_team,
        their_bans=[BanEntry(champion_name=b) for b in (bans or [])],
    )


@pytest.mark.asyncio
async def test_no_forced_guarantee_when_mastery_pick_is_far_worse_in_draft(tmp_path) -> None:
    """Syndra OTP (600k, 65% WR) must NOT be forced over 60-pt stronger counters/synergies in mid_ranked_draft."""
    dd, _, agent = _make_agent(tmp_path)
    sim = DraftSimulator(dd)
    otp = _profile(
        masteries=[_mastery(dd, "Syndra", 600_000, lvl=45, last_play_days_ago=1)],
        recent=[_recent(dd, "Syndra", games=20, wins=13, role="MIDDLE", kda=4.34, streak="W4")],
        role="MIDDLE",
    )
    pick_state = sim.select_scenario("mid_ranked_draft", 2)
    rec = await agent.recommend(pick_state, otp, auto_pushed=True)
    names = [r.champion_name for r in rec.recommendations]
    assert set(names[:2]) == {"Galio", "Vex"}
    assert "Syndra" not in names, f"Expected Syndra NOT forced over stronger picks, got {names}"


@pytest.mark.asyncio
async def test_weak_meta_mastery_pick_does_not_displace_strong_column(tmp_path) -> None:
    """A 65k mastery champion sitting at 48.2% WR must NOT displace 52.5-53.4% WR alternatives."""
    dd, opgg, agent = _make_agent(tmp_path)
    mid_meta = [
        ChampionMetaStats(champion_name="Ahri", role="MIDDLE", tier=1, win_rate=53.4, win_rate_rank=1, pick_rate=9.0),
        ChampionMetaStats(champion_name="Galio", role="MIDDLE", tier=1, win_rate=53.1, win_rate_rank=2, pick_rate=7.5),
        ChampionMetaStats(champion_name="Vex", role="MIDDLE", tier=1, win_rate=52.8, win_rate_rank=3, pick_rate=6.5),
        ChampionMetaStats(champion_name="Orianna", role="MIDDLE", tier=2, win_rate=52.5, win_rate_rank=4, pick_rate=6.0),
        ChampionMetaStats(champion_name="Swain", role="MIDDLE", tier=3, win_rate=48.2, win_rate_rank=28, pick_rate=1.8),
    ]

    async def _mock_all_roles():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": mid_meta, "BOTTOM": [], "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    prof = _profile(masteries=[_mastery(dd, "Swain", 65_000, lvl=9, last_play_days_ago=10)], role="MIDDLE")
    draft = _simple_draft(allies=[("TOP", "Ornn"), ("JUNGLE", "Lee Sin"), ("BOTTOM", "Jinx"), ("UTILITY", "Thresh")])
    rec = await agent.recommend_non_llm(draft, prof, refining_with_ai=False)
    names = [r.champion_name for r in rec.recommendations]
    assert "Swain" not in names


@pytest.mark.asyncio
async def test_competitive_proven_main_earns_spot_naturally_via_personal_ev(tmp_path) -> None:
    """When a player's active main is close in meta value and beating baseline, Personal EV naturally lifts it."""
    dd, opgg, agent = _make_agent(tmp_path)
    mid_meta = [
        ChampionMetaStats(champion_name="Viktor", role="MIDDLE", tier=1, win_rate=52.1, win_rate_rank=1, pick_rate=9.0),
        ChampionMetaStats(champion_name="Orianna", role="MIDDLE", tier=1, win_rate=52.0, win_rate_rank=2, pick_rate=7.5),
        ChampionMetaStats(champion_name="Malzahar", role="MIDDLE", tier=2, win_rate=51.9, win_rate_rank=3, pick_rate=6.5),
        ChampionMetaStats(champion_name="Hwei", role="MIDDLE", tier=2, win_rate=51.8, win_rate_rank=4, pick_rate=6.0),
        ChampionMetaStats(champion_name="Ahri", role="MIDDLE", tier=2, win_rate=51.3, win_rate_rank=9, pick_rate=5.0),
    ]

    async def _mock_all_roles():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": mid_meta, "BOTTOM": [], "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    prof = _profile(
        masteries=[_mastery(dd, "Ahri", 95_000, lvl=11, last_play_days_ago=2)],
        recent=[_recent(dd, "Ahri", games=10, wins=7, role="MIDDLE", kda=3.8, streak="W3")],
        role="MIDDLE",
    )
    draft = _simple_draft(allies=[("TOP", "Ornn"), ("JUNGLE", "Lee Sin"), ("BOTTOM", "Jinx"), ("UTILITY", "Thresh")])
    rec = await agent.recommend_non_llm(draft, prof, refining_with_ai=False)
    names = [r.champion_name for r in rec.recommendations]
    assert "Ahri" in names
    ahri = next(r for r in rec.recommendations if r.champion_name == "Ahri")
    assert ahri.tag == "Comfort + Meta"
    assert ahri.mastery_points == 95_000
    assert ahri.personal_games == 10
    assert "70% personal WR" in ahri.rationale or "70.0%" in ahri.rationale
    assert not ahri.rationale.startswith("Combines ")
    assert any(b in {"Hot Streak", "Proven Main"} for b in ahri.signal_badges)


def test_empirical_bayes_shrinkage_recency_rust_cold_form_and_role_transfer() -> None:
    """Validate the core math of compute_personal_readiness across all real-world player conditions."""
    now_ms = int(time.time() * 1000)

    # 1. Empirical Bayes: 1-0 (100% WR) gets gentle nod; 8-4 (66.7% over 12g) is much stronger
    r_1g = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=0, personal_games=1, personal_wr=100.0, meta_wr=51.0, now_ms=now_ms
    )
    r_12g = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=0, personal_games=12, personal_wr=66.7, meta_wr=51.0, now_ms=now_ms
    )
    assert 0.3 <= r_1g["comfort_score"] <= 1.2
    assert r_12g["comfort_score"] > r_1g["comfort_score"] * 3.0

    # 2. Anchored at OP.GG meta_wr: 60% over 10g on 48% WR champ beats 60% over 10g on 54% WR champ
    r_low_base = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=40_000, personal_games=10, personal_wr=60.0, meta_wr=48.0, now_ms=now_ms
    )
    r_high_base = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=40_000, personal_games=10, personal_wr=60.0, meta_wr=54.0, now_ms=now_ms
    )
    assert r_low_base["raw_ev_delta"] > r_high_base["raw_ev_delta"]

    # 3. Recency / rust decay: 300k played 400d ago << 300k played 2d ago
    r_fresh = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=300_000, last_play_time_ms=now_ms - 2 * 86_400_000, meta_wr=51.0, now_ms=now_ms
    )
    r_rusty = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=300_000, last_play_time_ms=now_ms - 400 * 86_400_000, meta_wr=51.0, now_ms=now_ms
    )
    assert r_fresh["recency_factor"] == 1.0 and not r_fresh["is_rusty"]
    assert r_rusty["recency_factor"] == 0.25 and r_rusty["is_rusty"]
    assert r_rusty["comfort_score"] < r_fresh["comfort_score"] * 0.35
    assert "rusty" in r_rusty["prompt_tag"]

    # 4. Cold-form penalty: 180k main at 30% WR over 10g, KDA 1.5, L3 => NEGATIVE comfort + warning
    r_cold = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=180_000,
        personal_games=10,
        personal_wr=30.0,
        personal_kda=1.5,
        recent_streak="L3",
        meta_wr=51.0,
        now_ms=now_ms,
    )
    assert r_cold["is_cold_form"] is True
    assert r_cold["comfort_score"] < -2.5
    assert "cold" in r_cold["prompt_tag"]
    assert not r_cold["is_proven_main"]

    # 5. Off-role partial credit: TOP history queued MIDDLE < MIDDLE history
    r_same_role = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=60_000, personal_games=6, personal_wr=66.7, personal_role="MIDDLE", target_role="MIDDLE", meta_wr=51.0, now_ms=now_ms
    )
    r_off_role = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=60_000, personal_games=6, personal_wr=66.7, personal_role="TOP", target_role="MIDDLE", meta_wr=51.0, now_ms=now_ms
    )
    assert r_off_role["comfort_score"] < r_same_role["comfort_score"]
    assert "offrole" in r_off_role["prompt_tag"]

    # 6. Champion complexity multiplier + draft suitability gate
    r_simple = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=200_000, last_play_time_ms=now_ms - 86_400_000, traits=frozenset({"tank"}), meta_wr=51.0, now_ms=now_ms
    )
    r_hard = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=200_000, last_play_time_ms=now_ms - 86_400_000, traits=frozenset({"high_skill"}), meta_wr=51.0, now_ms=now_ms
    )
    assert r_hard["comfort_score"] > r_simple["comfort_score"]
    r_skew = StatisticalFallbackProvider.compute_personal_readiness(
        mastery_pts=200_000, last_play_time_ms=now_ms - 86_400_000, fit_tags={"WARN_4AP"}, meta_wr=51.0, now_ms=now_ms
    )
    assert r_skew["draft_suitability"] == 0.0 and r_skew["comfort_score"] == 0.0


@pytest.mark.asyncio
async def test_stage2_llm_choice_is_respected_without_forced_mastery_overwrite(tmp_path) -> None:
    """If the LLM chooses 4 stronger meta picks over a weaker mastered pick, Stage 2 MUST NOT overwrite slot #4."""
    dd, opgg, agent = _make_agent(tmp_path)
    mid_meta = [
        ChampionMetaStats(champion_name="Ahri", role="MIDDLE", tier=1, win_rate=53.0, win_rate_rank=1, pick_rate=9.0),
        ChampionMetaStats(champion_name="Galio", role="MIDDLE", tier=1, win_rate=52.8, win_rate_rank=2, pick_rate=7.0),
        ChampionMetaStats(champion_name="Vex", role="MIDDLE", tier=1, win_rate=52.6, win_rate_rank=3, pick_rate=6.0),
        ChampionMetaStats(champion_name="Orianna", role="MIDDLE", tier=2, win_rate=52.3, win_rate_rank=4, pick_rate=5.5),
        ChampionMetaStats(champion_name="Lissandra", role="MIDDLE", tier=3, win_rate=48.5, win_rate_rank=25, pick_rate=2.0),
    ]

    async def _mock_all_roles():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": mid_meta, "BOTTOM": [], "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    prof = _profile(
        masteries=[_mastery(dd, "Lissandra", 95_000, lvl=11, last_play_days_ago=5)],
        recent=[_recent(dd, "Lissandra", games=6, wins=2, role="MIDDLE", kda=1.6, streak="L3")],
        role="MIDDLE",
    )
    draft = _simple_draft(allies=[("TOP", "Ornn"), ("JUNGLE", "Lee Sin"), ("BOTTOM", "Jinx"), ("UTILITY", "Thresh")])

    raw_llm = DraftRecommendationPayload(
        turn_type="pick",
        role="MIDDLE",
        strategic_summary="Meta mid options with strong skirmish and waveclear.",
        team_comp_gap="Balanced squad; add reliable mid priority.",
        recommendations=[
            ChampionRecommendation(rank=1, champion_name="Ahri", tag="Top Win Rate", confidence_score=91, meta_win_rate=53.0, rationale="Top WR mobile pick."),
            ChampionRecommendation(rank=2, champion_name="Galio", tag="Hard Counter", confidence_score=89, meta_win_rate=52.8, rationale="Strong roam and peel."),
            ChampionRecommendation(rank=3, champion_name="Vex", tag="Team Synergy", confidence_score=87, meta_win_rate=52.6, rationale="Great dive denial."),
            ChampionRecommendation(rank=4, champion_name="Orianna", tag="Blind-Safe Flex", confidence_score=84, meta_win_rate=52.3, rationale="Safe lane control."),
        ],
    )
    agent.router.route_recommendation = AsyncMock(  # type: ignore[method-assign]
        return_value=(
            LLMCallResult(payload=raw_llm, provider_id="gemini_api", model_used="gemini-3-flash-preview"),
            [],
        )
    )
    stage2 = await agent.recommend(draft=draft, profile=prof)
    assert [r.champion_name for r in stage2.recommendations] == ["Ahri", "Galio", "Vex", "Orianna"]
    assert not any("included your top viable mastery" in n.lower() for n in stage2.compliance_notes)


@pytest.mark.asyncio
async def test_shortlist_skips_cold_or_rusty_mains_and_keeps_competitive_deep_mains(tmp_path) -> None:
    """Shortlist skips rusty/cold mains so they never waste LLM slots, yet admits competitive rank #25 mains."""
    dd, opgg, agent = _make_agent(tmp_path)
    mid_meta = [
        ChampionMetaStats(champion_name="Ahri", role="MIDDLE", tier=1, win_rate=53.0, win_rate_rank=1, pick_rate=9.0),
        ChampionMetaStats(champion_name="Galio", role="MIDDLE", tier=1, win_rate=52.8, win_rate_rank=2, pick_rate=7.5),
        ChampionMetaStats(champion_name="Vex", role="MIDDLE", tier=1, win_rate=52.6, win_rate_rank=3, pick_rate=6.5),
        ChampionMetaStats(champion_name="Orianna", role="MIDDLE", tier=2, win_rate=52.3, win_rate_rank=4, pick_rate=6.0),
        ChampionMetaStats(champion_name="Malzahar", role="MIDDLE", tier=2, win_rate=52.1, win_rate_rank=5, pick_rate=5.0),
        ChampionMetaStats(champion_name="Lux", role="MIDDLE", tier=2, win_rate=51.9, win_rate_rank=6, pick_rate=5.5),
        ChampionMetaStats(champion_name="Viktor", role="MIDDLE", tier=2, win_rate=51.8, win_rate_rank=7, pick_rate=5.2),
        ChampionMetaStats(champion_name="Hwei", role="MIDDLE", tier=2, win_rate=51.7, win_rate_rank=8, pick_rate=4.8),
        ChampionMetaStats(champion_name="Syndra", role="MIDDLE", tier=2, win_rate=51.6, win_rate_rank=9, pick_rate=4.5),
        ChampionMetaStats(champion_name="Anivia", role="MIDDLE", tier=2, win_rate=51.5, win_rate_rank=10, pick_rate=3.0),
        ChampionMetaStats(champion_name="Brand", role="MIDDLE", tier=2, win_rate=51.4, win_rate_rank=11, pick_rate=3.2),
        ChampionMetaStats(champion_name="Swain", role="MIDDLE", tier=2, win_rate=50.8, win_rate_rank=13, pick_rate=2.4),
        ChampionMetaStats(champion_name="Xerath", role="MIDDLE", tier=3, win_rate=49.0, win_rate_rank=22, pick_rate=2.0),
    ]

    async def _mock_all_roles():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": mid_meta, "BOTTOM": [], "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    filler = [
        "Garen", "Darius", "Riven", "Fiora", "Jax", "Camille", "Sett", "Aatrox",
        "Mordekaiser", "Shen", "Ornn", "Sion", "Lee Sin", "Vi",
    ]
    prof = _profile(
        masteries=[
            *[_mastery(dd, n, 180_000 - i * 4_000, lvl=9, last_play_days_ago=3) for i, n in enumerate(filler)],
            _mastery(dd, "Swain", 82_000, lvl=10, last_play_days_ago=2),
            _mastery(dd, "Xerath", 250_000, lvl=15, last_play_days_ago=420),
        ],
        recent=[_recent(dd, "Swain", games=8, wins=6, role="MIDDLE", kda=3.9, streak="W3")],
        role="MIDDLE",
    )
    draft = _simple_draft(allies=[("TOP", "Ornn"), ("JUNGLE", "Lee Sin"), ("BOTTOM", "Jinx"), ("UTILITY", "Thresh")])
    prep = await agent._prepare_context(draft, prof, enrich_live_matchups=False)
    scored = StatisticalFallbackProvider.score_pick_candidates(prep["context"])
    prompt_str = agent._build_user_prompt(prep["context"], prof, scored_candidates=scored)
    prompt_obj = json.loads(prompt_str)
    cand_map = {c["c"]: c for c in prompt_obj["cands"]}
    assert "Swain" in cand_map and cand_map["Swain"]["my"] == "82k,8g/75%,W3"
    assert "Xerath" not in cand_map

    schema_len = len(json.dumps(compact_llm_json_schema(), separators=(",", ":")))
    assert "COUNTERS, WIN RATE & COMP FIT OVER MASTERY" in DRAFT_SYSTEM_INSTRUCTION
    assert len(DRAFT_SYSTEM_INSTRUCTION) <= 850
    total = len(DRAFT_SYSTEM_INSTRUCTION) + len(prompt_str) + schema_len
    assert total < 4700, f"Prompt budget {total} exceeded 4700 chars"


@pytest.mark.asyncio
async def test_riot_api_requests_top_40_masteries_and_builds_12_comfort_pool(tmp_path) -> None:
    """RiotApiClient fetches count=40 in one mastery request and builds up to 12 comfort_pool entries."""
    dd = DataDragonService(cache=SqliteCache(tmp_path / "riot_test.db"))
    secrets = SecretStore()
    secrets.set_runtime("RIOT_API_KEY", "RGAPI-test-key")
    client = RiotApiClient(secrets=secrets, ddragon=dd)

    sample_champs = [
        "Ahri", "Orianna", "Syndra", "Galio", "Vex", "Viktor",
        "Lux", "Swain", "Lissandra", "Malzahar", "Vel'Koz", "Xerath", "Ziggs", "Anivia",
    ]
    raw_masteries = [
        {
            "championId": dd.get_by_name(name).champion_id,
            "championLevel": 10,
            "championPoints": 150_000 - i * 5_000,
            "lastPlayTime": 1_700_000_000_000,
        }
        for i, name in enumerate(sample_champs)
    ]
    recent_champs = ["Yasuo", "Zed", "Ekko", "Akali", "Katarina"]
    match_ids = [f"NA1_{100 + i}" for i in range(len(recent_champs))]
    captured_calls: list[tuple[str, dict | None]] = []

    async def _fake_get(host: str, path: str, params: dict | None = None):
        captured_calls.append((path, params))
        if "/accounts/by-riot-id/" in path:
            return {"puuid": "puuid-123", "gameName": "Player", "tagLine": "NA1"}
        if "/champion-masteries/" in path:
            return raw_masteries
        if "/matches/by-puuid/" in path:
            return match_ids
        if "/matches/NA1_" in path:
            idx = int(path.rsplit("_", 1)[1]) - 100
            cid = dd.get_by_name(recent_champs[idx]).champion_id
            return {
                "info": {
                    "queueId": 420,
                    "gameDuration": 1800,
                    "participants": [
                        {
                            "puuid": "puuid-123",
                            "championId": cid,
                            "win": True,
                            "teamPosition": "MIDDLE",
                            "totalMinionsKilled": 180,
                            "neutralMinionsKilled": 0,
                            "kills": 8,
                            "deaths": 3,
                            "assists": 6,
                        }
                    ],
                }
            }
        raise AssertionError(f"Unexpected Riot API path: {path}")

    client._get = _fake_get  # type: ignore[method-assign]
    profile = await client.get_player_profile("Player", "NA1", platform="na1", preferred_role="MIDDLE", force_refresh=True)
    mastery_calls = [(p, params) for p, params in captured_calls if "/champion-masteries/" in p]
    assert len(mastery_calls) == 1
    assert "/top" not in mastery_calls[0][0]
    assert mastery_calls[0][1] is None
    assert len(profile.masteries) == len(sample_champs)
    assert len(profile.comfort_pool) == 12


@pytest.mark.asyncio
async def test_aram_mayhem_uses_personal_ev_for_hot_and_cold_mains(tmp_path) -> None:
    """ARAM: Mayhem rewards active hot mains and penalizes/warns on cold mains instead of praising them."""
    dd, _, agent = _make_agent(tmp_path)
    sim = DraftSimulator(dd)
    aram_state = sim.select_scenario("aram_mayhem_augments", 0)
    target = (
        aram_state.bench_champions[0].champion_name
        if aram_state.bench_champions
        else aram_state.current_champion
    )

    hot_prof = _profile(
        masteries=[_mastery(dd, target, 42_000, lvl=7, last_play_days_ago=2)],
        recent=[_recent(dd, target, games=5, wins=4, role="MIDDLE", kda=3.9, streak="W3")],
        role="MIDDLE",
    )
    prep_hot = await agent._prepare_context(aram_state, hot_prof, enrich_live_matchups=False)
    prompt_hot = json.loads(agent._build_user_prompt(prep_hot["context"], hot_prof))
    row_hot = next(r for r in prompt_hot["pool"] if r["c"] == target)
    assert row_hot.get("my") == "42k,5g/80%,W3"
    rec_hot = await agent.recommend_non_llm(aram_state, hot_prof, refining_with_ai=False)
    hot_card = next((r for r in rec_hot.recommendations if r.champion_name == target), None)
    assert hot_card is not None
    assert "42,000 mastery" in hot_card.rationale

    cold_prof = _profile(
        masteries=[_mastery(dd, target, 42_000, lvl=7, last_play_days_ago=2)],
        recent=[_recent(dd, target, games=8, wins=2, role="MIDDLE", kda=1.4, streak="L3")],
        role="MIDDLE",
    )
    prep_cold = await agent._prepare_context(aram_state, cold_prof, enrich_live_matchups=False)
    prompt_cold = json.loads(agent._build_user_prompt(prep_cold["context"], cold_prof))
    row_cold = next(r for r in prompt_cold["pool"] if r["c"] == target)
    assert "cold" in row_cold.get("my", "")
    rec_cold = await agent.recommend_non_llm(aram_state, cold_prof, refining_with_ai=False)
    cold_card = next((r for r in rec_cold.recommendations if r.champion_name == target), None)
    if cold_card is not None:
        assert "mastery comfort" not in cold_card.rationale.lower()
        assert "cold recent form" in cold_card.tradeoff.lower()
