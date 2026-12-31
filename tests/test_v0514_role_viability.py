"""Regression tests for v0.5.14 strict OP.GG role verification, is_rip filtering, and tier-0 preservation."""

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
from draftsage.services.lcu_watcher import DraftSlot, DraftState
from draftsage.services.opgg_mcp import ChampionMetaStats, OpggMcpClient
from draftsage.services.riot_api import (
    ChampionMasterySummary,
    PlayerProfile,
    RecentChampionPerf,
)


def _make_agent(tmp_path) -> tuple[DataDragonService, OpggMcpClient, DraftAdvisorAgent]:
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline-v0514"
    cache = SqliteCache(tmp_path / "v0514.db")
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
    dd: DataDragonService, name: str, pts: int, lvl: int = 12, days_ago: int = 1
) -> ChampionMasterySummary:
    info = dd.get_by_name(name)
    assert info is not None
    return ChampionMasterySummary(
        champion_id=info.champion_id,
        champion_name=info.name,
        champion_key=info.key,
        icon_url=info.icon_url,
        mastery_level=lvl,
        mastery_points=pts,
        last_play_time=int((time.time() - days_ago * 86400) * 1000),
    )


def _recent(
    dd: DataDragonService, name: str, games: int, wins: int, role: str
) -> RecentChampionPerf:
    info = dd.get_by_name(name)
    assert info is not None
    return RecentChampionPerf(
        champion_id=info.champion_id,
        champion_name=info.name,
        champion_key=info.key,
        icon_url=info.icon_url,
        games=games,
        wins=wins,
        losses=games - wins,
        win_rate=round((wins / max(games, 1)) * 100.0, 1),
        avg_kills=5.0,
        avg_deaths=3.0,
        avg_assists=8.0,
        kda=4.3,
        avg_cs_per_min=6.5,
        primary_role=role,
        recent_streak="W4",
    )


def _support_draft(turn_type: str = "pick") -> DraftState:
    return DraftState(
        in_champ_select=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=4,
        local_role="UTILITY",
        is_my_turn=True,
        turn_action_type=turn_type,
        my_team=[
            DraftSlot(cell_id=0, display_label="Ally 1", assigned_role="TOP", champion_name="Garen", locked_in=True),
            DraftSlot(cell_id=1, display_label="Ally 2", assigned_role="JUNGLE", champion_name="Viego", locked_in=True),
            DraftSlot(cell_id=2, display_label="Ally 3", assigned_role="MIDDLE", champion_name="Zed", locked_in=True),
            DraftSlot(cell_id=3, display_label="Ally 4", assigned_role="BOTTOM", champion_name="Caitlyn", locked_in=True),
            DraftSlot(
                cell_id=4,
                display_label="You",
                is_self=True,
                assigned_role="UTILITY",
                is_acting_now=True,
                action_type=turn_type,
            ),
        ],
        their_team=[
            DraftSlot(cell_id=5, display_label="Enemy 1", assigned_role="TOP", champion_name="Darius", locked_in=True),
            DraftSlot(cell_id=6, display_label="Enemy 2", assigned_role="JUNGLE", champion_name="Lee Sin", locked_in=True),
            DraftSlot(cell_id=7, display_label="Enemy 3", assigned_role="MIDDLE", champion_name="Orianna", locked_in=True),
            DraftSlot(cell_id=8, display_label="Enemy 4", assigned_role="BOTTOM", champion_name="Jinx", locked_in=True),
            DraftSlot(cell_id=9, display_label="Enemy 5", assigned_role="UTILITY", champion_name="Lulu", locked_in=True),
        ],
    )


def _realistic_opgg_roles() -> dict[str, list[ChampionMetaStats]]:
    return {
        "TOP": [
            ChampionMetaStats(champion_name="Malphite", role="TOP", tier=1, win_rate=51.34, win_rate_rank=1, pick_rate=7.49, data_source="opgg_mcp"),
            ChampionMetaStats(champion_name="Sett", role="TOP", tier=2, win_rate=50.45, win_rate_rank=2, pick_rate=5.71, data_source="opgg_mcp"),
        ],
        "JUNGLE": [
            ChampionMetaStats(champion_name="Zac", role="JUNGLE", tier=2, win_rate=51.28, win_rate_rank=1, pick_rate=2.57, data_source="opgg_mcp"),
            ChampionMetaStats(champion_name="Sion", role="JUNGLE", tier=0, win_rate=53.94, win_rate_rank=1, pick_rate=5.3, data_source="opgg_mcp"),
        ],
        "MIDDLE": [
            ChampionMetaStats(champion_name="Annie", role="MIDDLE", tier=1, win_rate=52.38, win_rate_rank=1, pick_rate=3.20, data_source="opgg_mcp"),
        ],
        "BOTTOM": [
            ChampionMetaStats(champion_name="Jhin", role="BOTTOM", tier=1, win_rate=51.5, win_rate_rank=1, pick_rate=12.0, data_source="opgg_mcp"),
        ],
        "UTILITY": [
            ChampionMetaStats(champion_name="Braum", role="UTILITY", tier=1, win_rate=51.89, win_rate_rank=1, pick_rate=5.28, data_source="opgg_mcp"),
            ChampionMetaStats(champion_name="Rell", role="UTILITY", tier=2, win_rate=51.67, win_rate_rank=2, pick_rate=4.03, data_source="opgg_mcp"),
            ChampionMetaStats(champion_name="Nami", role="UTILITY", tier=1, win_rate=51.03, win_rate_rank=3, pick_rate=12.83, data_source="opgg_mcp"),
            ChampionMetaStats(champion_name="Blitzcrank", role="UTILITY", tier=1, win_rate=51.03, win_rate_rank=4, pick_rate=8.33, data_source="opgg_mcp"),
            ChampionMetaStats(champion_name="Alistar", role="UTILITY", tier=1, win_rate=51.34, win_rate_rank=5, pick_rate=7.24, data_source="opgg_mcp"),
            ChampionMetaStats(champion_name="Leona", role="UTILITY", tier=1, win_rate=51.03, win_rate_rank=6, pick_rate=7.76, data_source="opgg_mcp"),
            ChampionMetaStats(champion_name="Thresh", role="UTILITY", tier=1, win_rate=50.99, win_rate_rank=7, pick_rate=13.93, data_source="opgg_mcp"),
            ChampionMetaStats(champion_name="Nautilus", role="UTILITY", tier=2, win_rate=49.39, win_rate_rank=8, pick_rate=11.16, data_source="opgg_mcp"),
        ],
    }


@pytest.mark.asyncio
async def test_no_offrole_opgg_injection_even_with_high_mastery_and_recent_history(tmp_path) -> None:
    """Mid Annie, Top Malphite, Jgl Zac, and Top Sett must NEVER leak into Support candidates or tie.recent."""
    dd, opgg, agent = _make_agent(tmp_path)
    roles_data = _realistic_opgg_roles()

    async def _mock_all_roles():
        return roles_data

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]

    for recent_role in ("MIDDLE", "UTILITY"):
        profile = PlayerProfile(
            riot_id="AnnieMain#NA1",
            game_name="AnnieMain",
            tag_line="NA1",
            platform="na1",
            region="americas",
            puuid="annie-main-puuid",
            primary_role="UTILITY",
            total_recent_games=10,
            recent_win_rate=70.0,
            masteries=[_mastery(dd, "Annie", 500_000, lvl=35, days_ago=1)],
            recent_champions=[_recent(dd, "Annie", games=10, wins=7, role=recent_role)],
            comfort_pool=["Annie"],
            data_source="riot_api",
        )
        draft = _support_draft(turn_type="pick")
        prep = await agent._prepare_context(draft, profile, enrich_live_matchups=False)
        forbidden = {"annie", "malphite", "zac", "sett"}

        full_names = {m.champion_name.lower() for m in prep["full_lane_meta"]}
        ctx_names = {m["champion_name"].lower() for m in prep["context"]["lane_meta"]}
        assert full_names.isdisjoint(forbidden), f"Leaked into full_lane_meta: {full_names & forbidden}"
        assert ctx_names.isdisjoint(forbidden), f"Leaked into context lane_meta: {ctx_names & forbidden}"

        scored = agent._compute_scored_candidates(prep["context"])
        prompt_str = agent._build_user_prompt(prep["context"], profile, scored_candidates=scored)
        prompt_obj = json.loads(prompt_str)
        cand_names = {c["c"].lower() for c in prompt_obj["cands"]}
        assert cand_names.isdisjoint(forbidden), f"Leaked into prompt cands: {cand_names & forbidden}"
        tie_recent = prompt_obj.get("tie", {}).get("recent", [])
        assert not any("annie" in entry.lower() for entry in tie_recent), f"Leaked into tie.recent: {tie_recent}"

        rec = await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
        rec_names = {r.champion_name.lower() for r in rec.recommendations}
        assert rec_names.isdisjoint(forbidden), f"Recommended off-role champion: {rec_names & forbidden}"
        assert len(rec.recommendations) >= 3

        # Ensure prompt instructions remain compact and compliant
        schema_len = len(json.dumps(compact_llm_json_schema(), separators=(",", ":")))
        assert "Pick ONLY from cands" in DRAFT_SYSTEM_INSTRUCTION
        assert "COUNTERS, WIN RATE & COMP FIT OVER MASTERY" in DRAFT_SYSTEM_INSTRUCTION
        assert len(DRAFT_SYSTEM_INSTRUCTION) <= 850
        assert len(DRAFT_SYSTEM_INSTRUCTION) + len(prompt_str) + schema_len < 4700


@pytest.mark.asyncio
async def test_finalize_response_blocks_offrole_llm_pick_but_allows_cross_role_bans(tmp_path) -> None:
    """LLM hallucinating Annie Support on Pick is replaced by a valid OP.GG Support; cross-role Bans stay."""
    _dd, opgg, agent = _make_agent(tmp_path)
    roles_data = _realistic_opgg_roles()

    async def _mock_all_roles():
        return roles_data

    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    profile = PlayerProfile(
        riot_id="SupPlayer#NA1",
        game_name="SupPlayer",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="sup-puuid",
        primary_role="UTILITY",
        data_source="riot_api",
    )

    # 1. Pick turn: hallucinated Annie must be stripped and replaced from verified OP.GG UTILITY pool
    pick_draft = _support_draft(turn_type="pick")
    pick_payload = DraftRecommendationPayload(
        turn_type="pick",
        role="UTILITY",
        strategic_summary="Engage and AP balance for squad.",
        team_comp_gap="Need engage and frontline.",
        recommendations=[
            ChampionRecommendation(rank=1, champion_name="Annie", tag="Comp Fix", confidence_score=92, meta_win_rate=52.4, rationale="Point-and-click stun."),
            ChampionRecommendation(rank=2, champion_name="Braum", tag="Team Synergy", confidence_score=89, meta_win_rate=51.9, rationale="Strong peel vs dive."),
            ChampionRecommendation(rank=3, champion_name="Nami", tag="Top Win Rate", confidence_score=86, meta_win_rate=51.0, rationale="Great lane sustain."),
            ChampionRecommendation(rank=4, champion_name="Rell", tag="Hard Counter", confidence_score=84, meta_win_rate=51.7, rationale="AoE engage."),
        ],
    )
    agent.router.route_recommendation = AsyncMock(  # type: ignore[method-assign]
        return_value=(
            LLMCallResult(payload=pick_payload, provider_id="gemini_api", model_used="gemini-helium"),
            [],
        )
    )
    pick_resp = await agent.recommend(pick_draft, profile)
    pick_names = [r.champion_name for r in pick_resp.recommendations]
    assert "Annie" not in pick_names, f"Hallucinated off-role Annie slipped through: {pick_names}"
    assert {"Braum", "Nami", "Rell"}.issubset(set(pick_names))
    valid_supports = {m.champion_name for m in roles_data["UTILITY"]}
    assert set(pick_names).issubset(valid_supports)
    assert len(pick_names) == 4

    # 2. Ban turn: cross-role threats MUST remain allowed
    ban_draft = _support_draft(turn_type="ban")
    ban_payload = DraftRecommendationPayload(
        turn_type="ban",
        role="UTILITY",
        strategic_summary="Deny high-threat flexes and counters.",
        team_comp_gap="Ban top threats across lanes.",
        recommendations=[
            ChampionRecommendation(rank=1, champion_name="Syndra", tag="High Presence", confidence_score=91, meta_win_rate=50.5, rationale="Mid burst threat."),
            ChampionRecommendation(rank=2, champion_name="Nocturne", tag="High Presence", confidence_score=88, meta_win_rate=50.8, rationale="Global dive threat."),
            ChampionRecommendation(rank=3, champion_name="Draven", tag="Hard Counter", confidence_score=85, meta_win_rate=51.2, rationale="Bot snowball threat."),
            ChampionRecommendation(rank=4, champion_name="Thresh", tag="Hard Counter", confidence_score=82, meta_win_rate=51.0, rationale="Strong engage support."),
        ],
    )
    agent.router.route_recommendation = AsyncMock(  # type: ignore[method-assign]
        return_value=(
            LLMCallResult(payload=ban_payload, provider_id="gemini_api", model_used="gemini-helium"),
            [],
        )
    )
    ban_resp = await agent.recommend(ban_draft, profile)
    assert [r.champion_name for r in ban_resp.recommendations] == ["Syndra", "Nocturne", "Draven", "Thresh"]


def test_merge_live_lane_meta_drops_is_rip_and_preserves_tier_zero() -> None:
    """is_rip=true rows are excluded from parsed lane meta & total_plays; tier=0 (OP/S+) is preserved."""
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="tier", min_pick_rate=1.0)
    raw = {
        "data": {
            "positions": {
                "support": [
                    {"champion": "Braum", "is_rip": False, "play": 10000, "win": 5200, "tier": 1, "pick_rate": 0.10, "ban_rate": 0.02},
                    {"champion": "Nami", "is_rip": False, "play": 10000, "win": 5100, "tier": 2, "pick_rate": 0.10, "ban_rate": 0.01},
                    {"champion": "Annie", "is_rip": True, "play": 2000, "win": 1060, "tier": 5, "pick_rate": 0.02, "ban_rate": 0.01},
                ]
            }
        }
    }
    parsed_sup = opgg._merge_live_lane_meta("UTILITY", raw)
    names = [c.champion_name for c in parsed_sup]
    assert names == ["Braum", "Nami"]
    # Exact match volume excludes Annie's 2,000 plays: total_plays=20,000 -> total_matches=10,000 -> 100.0%
    assert parsed_sup[0].pick_rate == 100.0

    # Tier 0 (OP/S+) Jungle Sion with is_rip=False must keep tier == 0 and beat Tier 1 in tier-priority scoring
    raw_jgl = {
        "data": {
            "positions": {
                "jungle": [
                    {"champion": "Sion", "is_rip": False, "play": 20000, "win": 10400, "tier": 0, "pick_rate": 0.05, "ban_rate": 0.02},
                    {"champion": "Viego", "is_rip": False, "play": 20000, "win": 10400, "tier": 1, "pick_rate": 0.05, "ban_rate": 0.04},
                ]
            }
        }
    }
    parsed_jgl = opgg._merge_live_lane_meta("JUNGLE", raw_jgl)
    by_name = {c.champion_name: c for c in parsed_jgl}
    assert by_name["Sion"].tier == 0
    assert by_name["Viego"].tier == 1

    scored = StatisticalFallbackProvider.score_pick_candidates(
        {
            "role": "JUNGLE",
            "opgg_ranking_priority": "tier",
            "opgg_min_pick_rate": 1.0,
            "lane_meta": [c.model_dump() for c in parsed_jgl],
            "unavailable_champions": [],
            "enemy_champions": [],
            "ally_champions": [],
            "recent_champions": [],
            "masteries": [],
            "team_comp_needs": {},
            "enemy_comp_threats": {},
            "champion_traits": {},
        }
    )
    sion_scored = next(s for s in scored if s["name"] == "Sion")
    viego_scored = next(s for s in scored if s["name"] == "Viego")
    assert sion_scored["tier"] == 0
    assert sion_scored["score"] > viego_scored["score"]


@pytest.mark.asyncio
async def test_offline_snapshot_never_steals_cross_role_stats_or_recommends_annie_support(tmp_path) -> None:
    """Offline fallback mode must never copy cross-role stats or recommend Annie in Support."""
    dd, _, agent = _make_agent(tmp_path)
    profile = PlayerProfile(
        riot_id="OfflineUser#NA1",
        game_name="OfflineUser",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="offline-puuid",
        primary_role="UTILITY",
        masteries=[_mastery(dd, "Annie", 400_000, lvl=30, days_ago=1)],
        recent_champions=[_recent(dd, "Annie", games=12, wins=8, role="MIDDLE")],
        comfort_pool=["Annie"],
        data_source="riot_api",
    )
    draft = _support_draft(turn_type="pick")
    prep = await agent._prepare_context(draft, profile, enrich_live_matchups=False)
    assert prep["opgg_source"] == "offline_meta_snapshot"
    names = {m.champion_name.lower() for m in prep["full_lane_meta"]}
    assert "annie" not in names
    assert dd.get_by_name("Annie") is not None
    assert "UTILITY" not in dd.get_by_name("Annie").roles

    rec = await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    assert "Annie" not in [r.champion_name for r in rec.recommendations]
    assert len(rec.recommendations) >= 3
