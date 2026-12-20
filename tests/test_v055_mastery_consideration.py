"""Regression tests for v0.5.5 champion mastery & match-history intelligence."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from draftsage.agent.draft_agent import DRAFT_SYSTEM_INSTRUCTION, DraftAdvisorAgent
from draftsage.compliance.policy import validate_recommendation_bundle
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
from draftsage.services.lcu_watcher import BanEntry, DraftSlot, DraftState
from draftsage.services.opgg_mcp import ChampionMetaStats, OpggMcpClient
from draftsage.services.riot_api import (
    ChampionMasterySummary,
    PlayerProfile,
    RecentChampionPerf,
    RiotApiClient,
)
from draftsage.services.draft_simulator import DraftSimulator


def _make_agent(tmp_path) -> tuple[DataDragonService, OpggMcpClient, DraftAdvisorAgent]:
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline-v055"
    cache = SqliteCache(tmp_path / "v055.db")
    dd = DataDragonService(cache=cache)
    opgg = OpggMcpClient(
        mcp_url=cfg.opgg.mcp_url,
        cache=cache,
        ranking_priority="win_rate",
        min_pick_rate=1.0,
    )
    router = LLMRouter(cfg, SecretStore())
    return dd, opgg, DraftAdvisorAgent(ddragon=dd, opgg=opgg, router=router)


def _mastery(dd: DataDragonService, name: str, pts: int, lvl: int = 7) -> ChampionMasterySummary:
    info = dd.get_by_name(name)
    assert info is not None, f"Missing champion {name} in DataDragon"
    return ChampionMasterySummary(
        champion_id=info.champion_id,
        champion_name=info.name,
        champion_key=info.key,
        icon_url=info.icon_url,
        mastery_level=lvl,
        mastery_points=pts,
    )


def _recent(
    dd: DataDragonService, name: str, games: int, wins: int, role: str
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
        avg_assists=7.0,
        kda=3.71,
        avg_cs_per_min=7.5,
        primary_role=role,
        recent_streak="W2" if wins >= games - wins else "L1",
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
    comfort = list(dict.fromkeys([*(r.champion_name for r in r_list[:8]), *(m.champion_name for m in m_list[:8])]))[:12]
    return PlayerProfile(
        riot_id="MasteryTest#NA1",
        game_name="MasteryTest",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="test-v055-puuid",
        primary_role=role,
        total_recent_games=total_g,
        recent_win_rate=round((total_w / max(total_g, 1)) * 100.0, 1) if total_g else 0.0,
        masteries=m_list,
        recent_champions=r_list,
        comfort_pool=comfort,
        data_source="riot_api",
    )


def _simple_mid_draft(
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
async def test_stage1_guarantees_viable_mastery_pick_without_displacing_top2(tmp_path) -> None:
    """When top meta picks are all unplayed, slot #4 surfaces the player's viable mastered role pick."""
    dd, opgg, agent = _make_agent(tmp_path)
    mid_meta = [
        ChampionMetaStats(champion_name="Ahri", role="MIDDLE", tier=1, win_rate=53.4, win_rate_rank=1, pick_rate=9.0),
        ChampionMetaStats(champion_name="Galio", role="MIDDLE", tier=1, win_rate=53.1, win_rate_rank=2, pick_rate=7.5),
        ChampionMetaStats(champion_name="Vex", role="MIDDLE", tier=1, win_rate=52.8, win_rate_rank=3, pick_rate=6.5),
        ChampionMetaStats(champion_name="Orianna", role="MIDDLE", tier=2, win_rate=52.5, win_rate_rank=4, pick_rate=6.0),
        ChampionMetaStats(champion_name="Malzahar", role="MIDDLE", tier=2, win_rate=52.2, win_rate_rank=5, pick_rate=5.0),
        ChampionMetaStats(champion_name="Swain", role="MIDDLE", tier=2, win_rate=49.8, win_rate_rank=18, pick_rate=2.2),
    ]

    async def _mock_all_roles():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": mid_meta, "BOTTOM": [], "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]

    # Case A: mastery-only (65k pts, 0 recent games)
    prof_m = _profile(masteries=[_mastery(dd, "Swain", 65_000, lvl=9)], role="MIDDLE")
    draft = _simple_mid_draft(allies=[("TOP", "Ornn"), ("JUNGLE", "Lee Sin"), ("BOTTOM", "Jinx"), ("UTILITY", "Thresh")])
    rec_m = await agent.recommend_non_llm(draft, prof_m, refining_with_ai=False)
    names_m = [r.champion_name for r in rec_m.recommendations]
    assert len(names_m) == 4
    assert "Swain" in names_m
    assert names_m[0] in {"Ahri", "Galio", "Vex", "Orianna"}
    swain_rec = next(r for r in rec_m.recommendations if r.champion_name == "Swain")
    assert swain_rec.rank >= 3
    assert swain_rec.tag in {"Mastery Pick", "Comfort + Meta"}
    assert swain_rec.mastery_points == 65_000
    assert "65,000 mastery pts" in swain_rec.rationale
    assert any(b in {"Mastery Pick", "Hot Streak"} for b in swain_rec.signal_badges)

    # Case B: 25k mastery + 2 recent games
    prof_h = _profile(
        masteries=[_mastery(dd, "Swain", 25_000, lvl=6)],
        recent=[_recent(dd, "Swain", games=2, wins=1, role="MIDDLE")],
        role="MIDDLE",
    )
    rec_h = await agent.recommend_non_llm(draft, prof_h, refining_with_ai=False)
    assert "Swain" in [r.champion_name for r in rec_h.recommendations]
    swain_h = next(r for r in rec_h.recommendations if r.champion_name == "Swain")
    assert "match history" in swain_h.rationale.lower()


@pytest.mark.asyncio
async def test_syndra_otp_keeps_counters_top2_and_includes_syndra_in_top4(tmp_path) -> None:
    """Galio & Vex must still hold #1-#2 for optimal counterplay, while 600k Syndra appears in top 4."""
    dd, _, agent = _make_agent(tmp_path)
    sim = DraftSimulator(dd)
    otp = _profile(
        masteries=[_mastery(dd, "Syndra", 600_000, lvl=45)],
        recent=[_recent(dd, "Syndra", games=20, wins=13, role="MIDDLE")],
        role="MIDDLE",
    )
    pick_state = sim.select_scenario("mid_ranked_draft", 2)
    rec = await agent.recommend(pick_state, otp, auto_pushed=True)
    top_two = {r.champion_name for r in rec.recommendations[:2]}
    assert top_two == {"Galio", "Vex"}
    all_four = [r.champion_name for r in rec.recommendations]
    assert "Syndra" in all_four
    assert all_four.index("Syndra") >= 2


@pytest.mark.asyncio
async def test_deep_mastery_rank_25_and_low_pick_rate_exempt_from_cheese_penalty(tmp_path) -> None:
    """A mastered champ at index 25 with 0.8% PR avoids the -22 low-sample penalty and is shortlisted & picked."""
    dd, opgg, agent = _make_agent(tmp_path)
    filler_champs = [
        "Garen", "Darius", "Riven", "Fiora", "Jax", "Camille", "Sett", "Aatrox",
        "Mordekaiser", "Shen", "Ornn", "Sion", "Lee Sin", "Vi", "Viego", "Jarvan IV",
        "Kha'Zix", "Amumu", "Graves", "Sejuani", "Jinx", "Kai'Sa", "Jhin", "Ezreal",
        "Caitlyn",
    ]
    masteries = [_mastery(dd, name, 200_000 - i * 4_000, lvl=10) for i, name in enumerate(filler_champs)]
    # Index 25 is our role-matched mid mastery with 0.8% pick rate (< min_pick_rate=1.0)
    masteries.append(_mastery(dd, "Vel'Koz", 32_000, lvl=6))
    prof = _profile(masteries=masteries, role="MIDDLE")

    mid_meta = [
        ChampionMetaStats(champion_name="Ahri", role="MIDDLE", tier=1, win_rate=53.0, win_rate_rank=1, pick_rate=9.0),
        ChampionMetaStats(champion_name="Galio", role="MIDDLE", tier=1, win_rate=52.7, win_rate_rank=2, pick_rate=7.5),
        ChampionMetaStats(champion_name="Vex", role="MIDDLE", tier=1, win_rate=52.5, win_rate_rank=3, pick_rate=6.0),
        ChampionMetaStats(champion_name="Orianna", role="MIDDLE", tier=2, win_rate=52.2, win_rate_rank=4, pick_rate=5.8),
        ChampionMetaStats(champion_name="Vel'Koz", role="MIDDLE", tier=3, win_rate=51.4, win_rate_rank=12, pick_rate=0.8),
    ]

    async def _mock_all_roles():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": mid_meta, "BOTTOM": [], "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    draft = _simple_mid_draft(allies=[("TOP", "Ornn"), ("JUNGLE", "Lee Sin"), ("BOTTOM", "Jinx"), ("UTILITY", "Thresh")])
    prep = await agent._prepare_context(draft, prof, enrich_live_matchups=False)
    scored = StatisticalFallbackProvider.score_pick_candidates(prep["context"])
    vk = next(s for s in scored if s["name"] == "Vel'Koz")
    # Without exemption, low-sample penalty drops Vel'Koz below ~40 score
    assert vk["score"] > 55.0

    prompt_str = agent._build_user_prompt(prep["context"], prof, scored_candidates=scored)
    prompt_obj = json.loads(prompt_str)
    vk_cand = next((c for c in prompt_obj["cands"] if c["c"] == "Vel'Koz"), None)
    assert vk_cand is not None
    assert vk_cand["my"] == "32k"

    rec = await agent.recommend_non_llm(draft, prof, refining_with_ai=False)
    assert "Vel'Koz" in [r.champion_name for r in rec.recommendations]


@pytest.mark.asyncio
async def test_stage2_llm_guard_inserts_mastery_pick_at_rank4(tmp_path) -> None:
    """When an LLM returns 4 unplayed champs, Stage 2 preserves #1-#3 and places the top mastery pick at #4."""
    dd, opgg, agent = _make_agent(tmp_path)
    mid_meta = [
        ChampionMetaStats(champion_name="Ahri", role="MIDDLE", tier=1, win_rate=53.0, win_rate_rank=1, pick_rate=9.0),
        ChampionMetaStats(champion_name="Galio", role="MIDDLE", tier=1, win_rate=52.8, win_rate_rank=2, pick_rate=7.0),
        ChampionMetaStats(champion_name="Vex", role="MIDDLE", tier=1, win_rate=52.6, win_rate_rank=3, pick_rate=6.0),
        ChampionMetaStats(champion_name="Orianna", role="MIDDLE", tier=2, win_rate=52.3, win_rate_rank=4, pick_rate=5.5),
        ChampionMetaStats(champion_name="Lissandra", role="MIDDLE", tier=2, win_rate=50.6, win_rate_rank=14, pick_rate=3.0),
    ]

    async def _mock_all_roles():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": mid_meta, "BOTTOM": [], "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    prof = _profile(
        masteries=[_mastery(dd, "Lissandra", 95_000, lvl=11)],
        recent=[_recent(dd, "Lissandra", games=6, wins=4, role="MIDDLE")],
        role="MIDDLE",
    )
    draft = _simple_mid_draft(allies=[("TOP", "Ornn"), ("JUNGLE", "Lee Sin"), ("BOTTOM", "Jinx"), ("UTILITY", "Thresh")])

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
    names = [r.champion_name for r in stage2.recommendations]
    assert names[:3] == ["Ahri", "Galio", "Vex"]
    assert names[3] == "Lissandra"
    r4 = stage2.recommendations[3]
    assert r4.rank == 4
    assert r4.mastery_points == 95_000
    assert r4.personal_games == 6
    assert r4.personal_win_rate == 66.7
    assert any(b in {"Mastery Pick", "Hot Streak"} for b in r4.signal_badges)
    assert any("mastery" in n.lower() for n in stage2.compliance_notes)


@pytest.mark.asyncio
async def test_critical_3ap_comp_guard_blocks_ap_mastery_but_allows_ad_mastery(tmp_path) -> None:
    """Critical 3-AP team must not force a 4th pure-AP mastery champ, yet guarantees an AD/MIXED mastery ADC."""
    dd, opgg, agent = _make_agent(tmp_path)
    bot_meta = [
        ChampionMetaStats(champion_name="Jinx", role="BOTTOM", tier=1, win_rate=52.8, win_rate_rank=1, pick_rate=10.0),
        ChampionMetaStats(champion_name="Ashe", role="BOTTOM", tier=1, win_rate=52.2, win_rate_rank=2, pick_rate=8.0),
        ChampionMetaStats(champion_name="Sivir", role="BOTTOM", tier=2, win_rate=51.8, win_rate_rank=3, pick_rate=6.0),
        ChampionMetaStats(champion_name="Miss Fortune", role="BOTTOM", tier=2, win_rate=51.6, win_rate_rank=4, pick_rate=7.0),
        ChampionMetaStats(champion_name="Jhin", role="BOTTOM", tier=2, win_rate=50.5, win_rate_rank=9, pick_rate=7.5),
        ChampionMetaStats(champion_name="Seraphine", role="BOTTOM", tier=2, win_rate=53.2, win_rate_rank=1, pick_rate=2.0),
        ChampionMetaStats(champion_name="Lux", role="BOTTOM", tier=3, win_rate=50.0, win_rate_rank=15, pick_rate=1.2),
    ]

    async def _mock_all_roles():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    draft = _simple_mid_draft(
        my_role="BOTTOM",
        allies=[("TOP", "Mordekaiser"), ("JUNGLE", "Lillia"), ("MIDDLE", "Ahri"), ("UTILITY", "Thresh")],
        enemies=[("BOTTOM", "Caitlyn"), ("UTILITY", "Lux")],
    )

    ap_only_prof = _profile(
        masteries=[_mastery(dd, "Seraphine", 250_000), _mastery(dd, "Lux", 180_000)],
        role="BOTTOM",
    )
    rec_ap = await agent.recommend_non_llm(draft, ap_only_prof, refining_with_ai=False)
    for r in rec_ap.recommendations:
        assert dd.get_by_name(r.champion_name).damage_type != "AP"

    mixed_prof = _profile(
        masteries=[_mastery(dd, "Seraphine", 250_000), _mastery(dd, "Jhin", 48_000)],
        role="BOTTOM",
    )
    rec_mixed = await agent.recommend_non_llm(draft, mixed_prof, refining_with_ai=False)
    names = [r.champion_name for r in rec_mixed.recommendations]
    assert "Jhin" in names
    assert "Seraphine" not in names


@pytest.mark.asyncio
async def test_banned_and_offrole_mastered_champions_are_never_forced(tmp_path) -> None:
    """Banned/picked mastered champs and off-role OTPs must never leak into recommendations."""
    dd, opgg, agent = _make_agent(tmp_path)
    sup_meta = [
        ChampionMetaStats(champion_name="Nautilus", role="UTILITY", tier=1, win_rate=52.6, win_rate_rank=1, pick_rate=9.0),
        ChampionMetaStats(champion_name="Thresh", role="UTILITY", tier=1, win_rate=52.2, win_rate_rank=2, pick_rate=11.0),
        ChampionMetaStats(champion_name="Lulu", role="UTILITY", tier=1, win_rate=52.0, win_rate_rank=3, pick_rate=8.0),
        ChampionMetaStats(champion_name="Braum", role="UTILITY", tier=2, win_rate=51.8, win_rate_rank=4, pick_rate=5.0),
        ChampionMetaStats(champion_name="Janna", role="UTILITY", tier=1, win_rate=52.9, win_rate_rank=1, pick_rate=6.0),
    ]

    async def _mock_all_roles():
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": [], "UTILITY": sup_meta}

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    prof = _profile(
        masteries=[_mastery(dd, "Yasuo", 500_000, lvl=30), _mastery(dd, "Janna", 120_000, lvl=12)],
        recent=[_recent(dd, "Yasuo", games=10, wins=6, role="MIDDLE")],
        role="UTILITY",
    )
    draft = _simple_mid_draft(
        my_role="UTILITY",
        allies=[("TOP", "Ornn"), ("JUNGLE", "Lee Sin"), ("MIDDLE", "Ahri"), ("BOTTOM", "Jinx")],
        bans=["Janna"],
    )
    rec = await agent.recommend_non_llm(draft, prof, refining_with_ai=False)
    names = [r.champion_name for r in rec.recommendations]
    assert "Janna" not in names
    assert "Yasuo" not in names
    assert not validate_recommendation_bundle(
        [r.model_dump() for r in rec.recommendations],
        unavailable_champion_names={"Janna", "Ornn", "Lee Sin", "Ahri", "Jinx"},
        narrative_text=f"{rec.strategic_summary} {rec.team_comp_gap}",
    )


@pytest.mark.asyncio
async def test_riot_api_requests_top_40_masteries_and_builds_12_comfort_pool(tmp_path) -> None:
    """RiotApiClient should fetch count=40 in one mastery request and populate up to 12 comfort_pool entries."""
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
    captured_calls: list[tuple[str, dict | None]] = []

    recent_champs = ["Yasuo", "Zed", "Ekko", "Akali", "Katarina"]
    match_ids = [f"NA1_{100 + i}" for i in range(len(recent_champs))]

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
    assert mastery_calls[0][1] == {"count": 40}
    assert len(profile.masteries) == len(sample_champs)
    assert len(profile.recent_champions) == 5
    assert len(profile.comfort_pool) == 12
    assert profile.comfort_pool[:5] == recent_champs


@pytest.mark.asyncio
async def test_shortlist_includes_two_role_mastery_picks_and_respects_prompt_budget(tmp_path) -> None:
    """Shortlist includes up to 2 viable deep-list mastery picks with inline 'my' field within token budget."""
    dd, opgg, agent = _make_agent(tmp_path)
    mid_meta = [
        ChampionMetaStats(champion_name="Ahri", role="MIDDLE", tier=1, win_rate=53.5, win_rate_rank=1, pick_rate=9.0),
        ChampionMetaStats(champion_name="Galio", role="MIDDLE", tier=1, win_rate=53.2, win_rate_rank=2, pick_rate=7.5),
        ChampionMetaStats(champion_name="Vex", role="MIDDLE", tier=1, win_rate=53.0, win_rate_rank=3, pick_rate=6.5),
        ChampionMetaStats(champion_name="Orianna", role="MIDDLE", tier=2, win_rate=52.7, win_rate_rank=4, pick_rate=6.0),
        ChampionMetaStats(champion_name="Malzahar", role="MIDDLE", tier=2, win_rate=52.4, win_rate_rank=5, pick_rate=5.0),
        ChampionMetaStats(champion_name="Lux", role="MIDDLE", tier=2, win_rate=52.0, win_rate_rank=6, pick_rate=5.5),
        ChampionMetaStats(champion_name="Viktor", role="MIDDLE", tier=2, win_rate=51.8, win_rate_rank=7, pick_rate=5.2),
        ChampionMetaStats(champion_name="Hwei", role="MIDDLE", tier=2, win_rate=51.4, win_rate_rank=8, pick_rate=4.8),
        ChampionMetaStats(champion_name="Syndra", role="MIDDLE", tier=2, win_rate=51.1, win_rate_rank=9, pick_rate=4.5),
        ChampionMetaStats(champion_name="Anivia", role="MIDDLE", tier=2, win_rate=50.8, win_rate_rank=11, pick_rate=2.4),
        ChampionMetaStats(champion_name="Swain", role="MIDDLE", tier=2, win_rate=50.4, win_rate_rank=13, pick_rate=2.2),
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
            *[_mastery(dd, n, 180_000 - i * 4_000, lvl=9) for i, n in enumerate(filler)],
            _mastery(dd, "Anivia", 72_000, lvl=9),
            _mastery(dd, "Swain", 54_000, lvl=8),
        ],
        recent=[_recent(dd, "Swain", games=4, wins=3, role="MIDDLE")],
        role="MIDDLE",
    )
    draft = _simple_mid_draft(allies=[("TOP", "Ornn"), ("JUNGLE", "Lee Sin"), ("BOTTOM", "Jinx"), ("UTILITY", "Thresh")])
    prep = await agent._prepare_context(draft, prof, enrich_live_matchups=False)
    scored = StatisticalFallbackProvider.score_pick_candidates(prep["context"])
    prompt_str = agent._build_user_prompt(prep["context"], prof, scored_candidates=scored)
    prompt_obj = json.loads(prompt_str)
    cand_map = {c["c"]: c for c in prompt_obj["cands"]}
    assert "Anivia" in cand_map and cand_map["Anivia"]["my"] == "72k"
    assert "Swain" in cand_map and cand_map["Swain"]["my"] == "54k,4g/75%"

    schema_len = len(json.dumps(compact_llm_json_schema(), separators=(",", ":")))
    assert "COUNTERS, WIN RATE & COMP FIT OVER MASTERY" in DRAFT_SYSTEM_INSTRUCTION
    assert len(DRAFT_SYSTEM_INSTRUCTION) <= 850
    total = len(DRAFT_SYSTEM_INSTRUCTION) + len(prompt_str) + schema_len
    assert total < 4700, f"Prompt budget {total} exceeded 4700 chars"


@pytest.mark.asyncio
async def test_aram_mayhem_considers_mastery_and_recent_history_with_augments(tmp_path) -> None:
    """ARAM: Mayhem scores >=15k mastery / >=2g form, emits 'my' in prompt, and keeps mastery in rationale beside augments."""
    dd, _, agent = _make_agent(tmp_path)
    sim = DraftSimulator(dd)
    aram_state = sim.select_scenario("aram_mayhem_augments", 0)
    target = (
        aram_state.bench_champions[0].champion_name
        if aram_state.bench_champions
        else aram_state.current_champion
    )
    prof = _profile(
        masteries=[_mastery(dd, target, 42_000, lvl=7)],
        recent=[_recent(dd, target, games=3, wins=2, role="MIDDLE")],
        role="MIDDLE",
    )
    prep = await agent._prepare_context(aram_state, prof, enrich_live_matchups=False)
    prompt_obj = json.loads(agent._build_user_prompt(prep["context"], prof))
    target_row = next((r for r in prompt_obj["pool"] if r["c"] == target), None)
    assert target_row is not None
    assert target_row.get("my") == "42k,3g/67%"

    rec = await agent.recommend_non_llm(aram_state, prof, refining_with_ai=False)
    target_rec = next((r for r in rec.recommendations if r.champion_name == target), None)
    assert target_rec is not None
    assert "42,000 mastery" in target_rec.rationale
    assert "3g" in target_rec.rationale
