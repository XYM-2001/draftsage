"""Regression & verification tests for DraftSage v0.4.9 Solo Queue Intelligence.

Covers:
1. Ban turn hover protection (`self_intent_champion` & `allies_hovered` never banned; hover hard counters prioritized).
2. Proactive comp-punisher ban intelligence (`COMP_PUNISHER` against armor/MR stackers & immobile carry assassins).
3. Pick-order awareness (`blind_pick` vs `counter_pick` — blind penalties strictly gated to unrevealed lane early picks).
4. Weighted AP carry pressure (`Ornn+Sejuani+Morgana+Jinx` is moderate, NOT critical; `Gwen+Lillia+Ahri+Jinx` is critical).
5. Hard CC deficit (`needs_cc`), Heavy Sustain/Healing, Heavy Shields, Heavy CC/Pick, Orianna/Sejuani/Mid+Jgl split, Sylas ult-theft, and `high_skill` profile gate.
6. OP.GG SQLite fast-path (`opgg_cached`) and `_parse_champion_analysis` sample-size delta shrinkage + inverted `weak_counters` guard.
7. `sanitize_live_unavailable` Ban-hover exclusion and `board_picks_considered` schema key integrity.
8. Live LCU manual role-swap override persistence, auto-clear on upstream role swap, and `_last_turn_key` sync via `POST /api/draft/role`.
9. Strict token budget (`< 4800` chars on worst-case Pick & Ban prompts) and warm instant recommendation latency (`< 40ms/call`).
"""

from __future__ import annotations

import json
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from draftsage.agent.draft_agent import (
    ARAM_SYSTEM_INSTRUCTION,
    DRAFT_SYSTEM_INSTRUCTION,
    DraftAdvisorAgent,
)
from draftsage.api.app import create_app
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    ChampionRecommendation,
    DraftRecommendationResponse,
    compact_llm_json_schema,
)
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import (
    DraftSlot,
    DraftState,
    LcuWatcher,
    _compute_auto_push_turn_key,
    compute_team_comp,
)
from draftsage.services.opgg_mcp import ChampionMetaStats, MatchupEdge, OpggMcpClient, SynergyEdge
from draftsage.services.riot_api import (
    ChampionMasterySummary,
    PlayerProfile,
    RecentChampionPerf,
    build_demo_player_profile,
)


def _slot(
    cell_id: int,
    role: str,
    champ: str = "",
    *,
    intent: str = "",
    is_self: bool = False,
    team: str = "Ally",
) -> DraftSlot:
    return DraftSlot(
        cell_id=cell_id,
        display_label="You" if is_self else f"{team} {cell_id + 1}",
        assigned_role=role,
        champion_name=champ,
        intent_champion_name=intent,
        is_self=is_self,
        is_acting_now=is_self,
        action_type="pick" if is_self else "",
        locked_in=bool(champ),
    )


def _meta(
    name: str,
    role: str = "MIDDLE",
    wr: float = 51.0,
    rank: int = 1,
    pr: float = 6.5,
    br: float = 5.0,
    strong: list[MatchupEdge] | None = None,
    weak: list[MatchupEdge] | None = None,
    syns: list[SynergyEdge] | None = None,
) -> dict[str, Any]:
    return ChampionMetaStats(
        champion_name=name,
        role=role,
        tier=1 if wr >= 52.0 else 2,
        win_rate=wr,
        win_rate_rank=rank,
        pick_rate=pr,
        ban_rate=br,
        strong_against=strong or [],
        weak_against=weak or [],
        synergies=syns or [],
    ).model_dump()


def _traits_map(dd: DataDragonService) -> dict[str, dict[str, Any]]:
    return {
        k: {"damage_type": v.damage_type, "traits": list(v.traits)}
        for k, v in dd._by_name.items()
    }


def _offline_agent(cache: SqliteCache | None = None) -> tuple[DataDragonService, OpggMcpClient, DraftAdvisorAgent]:
    dd = DataDragonService()
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    opgg = OpggMcpClient(cache=cache, mcp_url="http://127.0.0.1:1/offline")
    opgg._live_fail_until = 9999999999.0
    agent = DraftAdvisorAgent(dd, opgg, LLMRouter(cfg, SecretStore()))
    return dd, opgg, agent


@pytest.mark.asyncio
async def test_ban_never_bans_ally_or_self_hover_and_protects_hover() -> None:
    dd, opgg, agent = _offline_agent()
    profile = build_demo_player_profile(dd, preferred_role="MIDDLE")

    # Seed Yasuo counters (Renekton & Annie hard counter Yasuo)
    opgg._mem_champ_analysis["yasuo:MIDDLE:emerald_plus"] = (
        time.monotonic() + 300.0,
        ChampionMetaStats(
            champion_name="Yasuo",
            role="MIDDLE",
            tier=2,
            win_rate=50.4,
            pick_rate=8.5,
            ban_rate=12.0,
            weak_against=[
                MatchupEdge(opponent="Annie", win_rate=44.0, delta=-6.0, games=450),
                MatchupEdge(opponent="Renekton", win_rate=43.5, delta=-6.5, games=320),
            ],
        ),
    )

    draft = DraftState(
        source="lcu",
        lcu_connected=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=2,
        local_role="MIDDLE",
        is_my_turn=True,
        turn_action_type="ban",
        enemies_remaining_to_pick=5,
        my_team=[
            _slot(0, "TOP", "", intent="Malphite", team="Ally"),
            _slot(1, "JUNGLE", "", intent="Lee Sin", team="Ally"),
            _slot(2, "MIDDLE", "", intent="Yasuo", is_self=True),
            _slot(3, "BOTTOM", "", intent="Jinx", team="Ally"),
            _slot(4, "UTILITY", "", intent="Thresh", team="Ally"),
        ],
        their_team=[_slot(10 + i, r, "") for i, r in enumerate(["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"])],
    )

    prep = await agent._prepare_context(draft, profile, turn_override="ban", enrich_live_matchups=False)
    ctx = prep["context"]
    assert ctx["self_intent_champion"] == "Yasuo"
    assert prep["lane_matchup_read"]["self_intent_champion"] == "Yasuo"
    unavail_low = {u.lower() for u in prep["unavailable"]}
    assert "yasuo" in unavail_low
    assert "jinx" in unavail_low
    assert "malphite" in unavail_low

    rec = await agent.recommend_instant(draft, profile, turn_override="ban")
    rec_names = {r.champion_name.lower() for r in rec.recommendations}
    assert "yasuo" not in rec_names
    assert "jinx" not in rec_names
    assert "malphite" not in rec_names
    assert any(n in rec_names for n in {"annie", "renekton"})
    top_hover_rec = next(r for r in rec.recommendations if r.champion_name.lower() in {"annie", "renekton"})
    assert "Hover Counter" in top_hover_rec.signal_badges or "hover" in top_hover_rec.rationale.lower()


def test_ban_proactive_comp_punisher_for_heavy_ad_squad() -> None:
    dd = DataDragonService()
    ctx = {
        "role": "MIDDLE",
        "opgg_ranking_priority": "win_rate",
        "opgg_min_pick_rate": 1.0,
        "unavailable_champions": [],
        "ally_champions": ["Riven", "Lee Sin", "Jinx"],
        "self_intent_champion": "Zed",
        "self_intent_weaknesses": [],
        "enemy_champions": [],
        "comfort_pool": [],
        "lane_meta": [
            _meta("Malphite", role="TOP", wr=51.4, rank=4, pr=6.0, br=8.0),
            _meta("Ahri", role="MIDDLE", wr=51.4, rank=4, pr=6.0, br=8.0),
        ],
        "all_roles_meta": {},
        "team_comp_needs": {
            "ad_count": 3,
            "pure_ad_count": 3,
            "ap_count": 0,
            "pure_ap_count": 0,
            "peel_count": 0,
        },
        "champion_traits": _traits_map(dd),
    }
    ranked = StatisticalFallbackProvider.score_ban_candidates(ctx)
    malph = next(item for item in ranked if item["stat"]["champion_name"] == "Malphite")
    assert "COMP_PUNISHER" in malph["fit_tags"]
    assert malph["comp_denial"]
    assert ranked[0]["stat"]["champion_name"] == "Malphite"


def test_blind_pick_safety_vs_revealed_counter_pick() -> None:
    dd = DataDragonService()
    shared_meta = [
        _meta("Kayle", role="TOP", wr=51.5, rank=2, pr=5.0),
        _meta("Aatrox", role="TOP", wr=51.5, rank=2, pr=5.0),
    ]
    blind_ctx = {
        "role": "TOP",
        "opgg_ranking_priority": "win_rate",
        "opgg_min_pick_rate": 1.0,
        "lane_meta": shared_meta,
        "unavailable_champions": [],
        "enemy_champions": [],
        "ally_champions": ["Jinx"],
        "recent_champions": [],
        "masteries": [],
        "team_comp_needs": {
            "picked_count": 1,
            "ad_count": 1,
            "pure_ad_count": 1,
            "ap_count": 0,
            "damage_skew_severity": "",
        },
        "enemy_comp_threats": {"threat_tags": [], "tank_count": 0},
        "lane_matchup_read": {"pick_position_mode": "blind_pick"},
        "enemies_remaining_to_pick": 4,
        "champion_traits": _traits_map(dd),
    }
    blind_scored = StatisticalFallbackProvider.score_pick_candidates(blind_ctx)
    assert blind_scored[0]["name"] == "Aatrox"
    assert "BLIND_SAFE" in blind_scored[0]["fit_tags"]
    kayle_blind = next(item for item in blind_scored if item["name"] == "Kayle")
    assert "BLIND_RISK" in kayle_blind["fit_tags"]

    # When direct enemy lane opponent IS revealed (e.g. Darius), NO blind-pick risk should trigger
    counter_ctx = {
        **blind_ctx,
        "enemy_champions": ["Darius"],
        "lane_matchup_read": {
            "enemy_lane_opponent": "Darius",
            "enemy_lane_status": "revealed_assigned",
            "pick_position_mode": "counter_pick",
        },
        "enemies_remaining_to_pick": 1,
    }
    counter_scored = StatisticalFallbackProvider.score_pick_candidates(counter_ctx)
    kayle_ctr = next(item for item in counter_scored if item["name"] == "Kayle")
    assert "BLIND_RISK" not in kayle_ctr["fit_tags"]


def test_weighted_ap_carry_pressure_avoids_false_critical() -> None:
    dd = DataDragonService()
    # Tank + Tank + Support AP + ADC -> 3 Magic damage champions, AP carry weight = 2.3 < 2.5 => moderate, NOT critical
    tank_ap_slots = [
        _slot(0, "TOP", "Ornn"),
        _slot(1, "JUNGLE", "Sejuani"),
        _slot(3, "BOTTOM", "Jinx"),
        _slot(4, "UTILITY", "Morgana"),
    ]
    comp_tank_ap = compute_team_comp(tank_ap_slots, dd, is_enemy=False)
    assert comp_tank_ap.pure_ap_count == 3
    assert comp_tank_ap.ap_carry_weight < 2.5
    assert comp_tank_ap.damage_skew_severity == "moderate"

    # 3 pure AP carries -> AP carry weight == 3.0 >= 2.5 => critical
    triple_carry_slots = [
        _slot(0, "TOP", "Gwen"),
        _slot(1, "JUNGLE", "Lillia"),
        _slot(2, "MIDDLE", "Ahri"),
        _slot(3, "BOTTOM", "Jinx"),
    ]
    comp_crit = compute_team_comp(triple_carry_slots, dd, is_enemy=False)
    assert comp_crit.ap_carry_weight >= 2.5
    assert comp_crit.damage_skew_severity == "critical"


def test_solo_queue_cc_threats_synergies_sylas_and_skill_gate() -> None:
    dd = DataDragonService()
    traits = _traits_map(dd)

    # 1. Hard CC deficit + Orianna Ball delivery + Mid/Jgl damage split
    cc_ctx = {
        "role": "JUNGLE",
        "opgg_ranking_priority": "win_rate",
        "opgg_min_pick_rate": 1.0,
        "lane_meta": [
            _meta("Jarvan IV", role="JUNGLE", wr=51.2, rank=3),
            _meta("Master Yi", role="JUNGLE", wr=51.2, rank=3),
        ],
        "unavailable_champions": [],
        "enemy_champions": ["Soraka", "Aatrox", "Karma", "Leona", "Sylas"],
        "ally_champions": ["Akshan", "Orianna", "Ezreal"],
        "ally_roles": {"TOP": "Akshan", "MIDDLE": "Orianna", "BOTTOM": "Ezreal"},
        "recent_champions": [],
        "masteries": [],
        "team_comp_needs": {
            "picked_count": 3,
            "ad_count": 2,
            "pure_ad_count": 2,
            "ap_count": 1,
            "pure_ap_count": 1,
            "tank_count": 0,
            "hard_cc_count": 0,
            "needs_cc": True,
            "needs_engage": True,
            "damage_skew_severity": "",
        },
        "enemy_comp_threats": {
            "threat_tags": ["Heavy Sustain/Healing", "Heavy Shields"],
            "tank_count": 0,
        },
        "lane_matchup_read": {},
        "champion_traits": traits,
    }
    cc_scored = StatisticalFallbackProvider.score_pick_candidates(cc_ctx)
    j4 = next(item for item in cc_scored if item["name"] == "Jarvan IV")
    assert any("hard cc" in n.lower() for n in j4["synergy_notes"])
    assert "WOMBO" in j4["fit_tags"]
    assert cc_scored[0]["name"] == "Jarvan IV"

    cc_only_ctx = {
        **cc_ctx,
        "team_comp_needs": {**cc_ctx["team_comp_needs"], "tank_count": 1, "needs_engage": False},
    }
    j4_cc = next(
        item
        for item in StatisticalFallbackProvider.score_pick_candidates(cc_only_ctx)
        if item["name"] == "Jarvan IV"
    )
    assert "HARD_CC" in j4_cc["fit_tags"]

    # 2. Sustain/Shield/Anti-CC/Sylas threats
    threat_ctx = {
        "role": "UTILITY",
        "opgg_ranking_priority": "win_rate",
        "opgg_min_pick_rate": 1.0,
        "lane_meta": [
            _meta("Morgana", role="UTILITY", wr=51.0, rank=3),
            _meta("Blitzcrank", role="UTILITY", wr=51.0, rank=3),
            _meta("Malphite", role="UTILITY", wr=51.0, rank=3),
        ],
        "unavailable_champions": [],
        "enemy_champions": ["Sylas", "Leona", "Morgana", "Nautilus", "Janna", "Lulu"],
        "ally_champions": ["Jinx", "Viego", "Ahri"],
        "recent_champions": [],
        "masteries": [],
        "team_comp_needs": {
            "picked_count": 3,
            "ad_count": 2,
            "pure_ad_count": 2,
            "ap_count": 1,
            "damage_skew_severity": "",
        },
        "enemy_comp_threats": {
            "threat_tags": ["Heavy CC/Pick", "Heavy Shields", "Heavy Sustain/Healing"],
            "tank_count": 1,
        },
        "lane_matchup_read": {},
        "champion_traits": traits,
    }
    t_scored = StatisticalFallbackProvider.score_pick_candidates(threat_ctx)
    morg = next(item for item in t_scored if item["name"] == "Morgana")
    blitz = next(item for item in t_scored if item["name"] == "Blitzcrank")
    malph = next(item for item in t_scored if item["name"] == "Malphite")
    assert "ANTI_CC" in morg["fit_tags"]
    assert "ANTI_SHIELD" in blitz["fit_tags"]
    assert any("Sylas" in n for n in malph["counter_notes"])

    # 3. High-skill penalty (-2.5) gated to real Riot profile with 0 mastery/games
    skill_ctx_real = {
        **cc_ctx,
        "role": "JUNGLE",
        "ally_champions": [],
        "ally_roles": {},
        "enemy_champions": [],
        "has_real_riot_profile": True,
        "team_comp_needs": {"picked_count": 0, "ad_count": 0, "ap_count": 0, "damage_skew_severity": ""},
        "enemy_comp_threats": {"threat_tags": [], "tank_count": 0},
        "lane_meta": [
            _meta("Nidalee", role="JUNGLE", wr=51.0, rank=2),
            _meta("Amumu", role="JUNGLE", wr=51.0, rank=2),
        ],
    }
    s_real = StatisticalFallbackProvider.score_pick_candidates(skill_ctx_real)
    nid_real = next(item for item in s_real if item["name"] == "Nidalee")
    amumu_real = next(item for item in s_real if item["name"] == "Amumu")
    assert amumu_real["score"] > nid_real["score"]
    assert round(amumu_real["score"] - nid_real["score"], 1) == 2.5

    s_demo = StatisticalFallbackProvider.score_pick_candidates(
        {**skill_ctx_real, "has_real_riot_profile": False}
    )
    nid_demo = next(item for item in s_demo if item["name"] == "Nidalee")
    amumu_demo = next(item for item in s_demo if item["name"] == "Amumu")
    assert abs(amumu_demo["score"] - nid_demo["score"]) < 0.01


def test_opgg_sqlite_cache_fast_path_and_weak_counter_guard(tmp_path) -> None:
    cache = SqliteCache(tmp_path / "opgg_cache.db")
    opgg = OpggMcpClient(cache=cache, tier="emerald_plus", mcp_url="http://127.0.0.1:1/offline")

    stored_meta = ChampionMetaStats(
        champion_name="Ahri",
        role="MIDDLE",
        tier=1,
        win_rate=52.8,
        win_rate_rank=2,
        pick_rate=10.5,
        ban_rate=6.0,
        weak_against=[MatchupEdge(opponent="Galio", win_rate=46.0, delta=-4.0, games=300)],
        data_source="opgg_mcp",
    )
    cache.set(
        "opgg:champ:v4:ahri:MIDDLE:emerald_plus",
        stored_meta.model_dump(mode="json"),
        ttl_seconds=3600,
    )
    cache.set(
        "opgg:syn:v2:nautilus:UTILITY:BOTTOM",
        [SynergyEdge(ally="Samira", win_rate=54.2, synergy_delta=3.5, games=450).model_dump(mode="json")],
        ttl_seconds=3600,
    )
    opgg._mem_champ_analysis.clear()
    opgg._mem_synergies.clear()

    cached_meta = opgg.get_cached_champion_analysis("Ahri", "MIDDLE")
    assert cached_meta is not None
    assert cached_meta.data_source == "opgg_cached"
    assert cached_meta.win_rate == 52.8

    cached_syns = opgg.get_cached_champion_synergies("Nautilus", "UTILITY", "BOTTOM")
    assert cached_syns is not None
    assert len(cached_syns) == 1
    assert cached_syns[0].ally == "Samira"

    # Low sample shrinks ONLY delta, preserving win_rate; inverted weak_counters win/play flips cleanly
    parsed = opgg._parse_champion_analysis(
        "Ahri",
        "MIDDLE",
        {
            "strong_counters": [
                {"champion_name": "Kassadin", "play": 30, "win": 18},
            ],
            "weak_counters": [
                {"champion_name": "Galio", "play": 200, "win": 112, "my_win_rate": 44.0},
                {"champion_name": "Annie", "play": 60, "my_win_rate": 44.0},
            ],
        },
        None,
    )
    kass_edge = next(e for e in parsed.strong_against if e.opponent == "Kassadin")
    assert kass_edge.win_rate == 60.0
    assert kass_edge.delta == 2.5

    galio_edge = next(e for e in parsed.weak_against if e.opponent == "Galio")
    assert galio_edge.win_rate == 44.0

    annie_edge = next(e for e in parsed.weak_against if e.opponent == "Annie")
    assert annie_edge.win_rate == 44.0
    assert annie_edge.delta == -3.0


@pytest.mark.asyncio
async def test_sanitize_live_unavailable_ban_hover_and_schema_keys() -> None:
    dd, _, agent = _offline_agent()
    profile = build_demo_player_profile(dd, preferred_role="MIDDLE")

    live_draft = DraftState(
        source="lcu",
        lcu_connected=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=2,
        local_role="MIDDLE",
        is_my_turn=True,
        turn_action_type="ban",
        my_team=[
            _slot(0, "TOP", "Darius", team="Ally"),
            _slot(1, "JUNGLE", "", intent="Amumu", team="Ally"),
            _slot(2, "MIDDLE", "", is_self=True),
        ],
        their_team=[_slot(10, "TOP", "Jax", team="Enemy")],
    )
    rec = DraftRecommendationResponse(
        turn_type="ban",
        strategic_summary="Top bans.",
        team_comp_gap="Early ban phase.",
        role="MIDDLE",
        game_mode="draft",
        board_picks_considered={"allies": ["Darius"], "enemies": ["Jax"]},
        recommendations=[
            ChampionRecommendation(
                rank=1,
                champion_name="Amumu",
                tag="Top Win-Rate Ban",
                confidence_score=88,
                meta_win_rate=53.0,
                rationale="High win-rate jungle threat.",
                tradeoff="Leaves other threats open.",
            ),
            ChampionRecommendation(
                rank=2,
                champion_name="Zed",
                tag="High-Threat Ban",
                confidence_score=84,
                meta_win_rate=52.0,
                rationale="Strong assassin threat.",
                tradeoff="Leaves other threats open.",
            ),
            ChampionRecommendation(
                rank=3,
                champion_name="Yasuo",
                tag="High-Threat Ban",
                confidence_score=82,
                meta_win_rate=51.5,
                rationale="High-presence mid flex.",
                tradeoff="Leaves other threats open.",
            ),
            ChampionRecommendation(
                rank=4,
                champion_name="Ahri",
                tag="High-Threat Ban",
                confidence_score=80,
                meta_win_rate=51.2,
                rationale="Safe blind mage.",
                tradeoff="Leaves other threats open.",
            ),
        ],
    )
    sanitized = await agent.sanitize_live_unavailable(rec, live_draft, profile)
    assert all(r.champion_name.lower() != "amumu" for r in sanitized.recommendations)
    assert len(sanitized.recommendations) >= 3
    assert "allies" not in sanitized.board_picks_considered
    assert "enemies" not in sanitized.board_picks_considered
    assert "Darius" in sanitized.board_picks_considered["allies_locked"]
    assert "Amumu" in sanitized.board_picks_considered["allies_hovered"]
    assert "Jax" in sanitized.board_picks_considered["enemies_revealed"]


def test_live_lcu_role_override_persists_and_syncs_turn_key(tmp_path) -> None:
    cfg = AppConfig()
    cfg.lcu.enabled = False
    cfg.llm.provider_order = ["statistical_fallback"]
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "role_swap.db",
        start_lcu=False,
    )
    with TestClient(app) as client:
        st = app.state.container
        live_lcu = DraftState(
            source="lcu",
            lcu_connected=True,
            gameflow_phase="ChampSelect",
            game_mode="draft",
            phase="BAN_PICK",
            my_side="blue",
            local_cell_id=2,
            local_role="MIDDLE",
            is_my_turn=True,
            turn_action_type="pick",
            turn_action_id=42,
            my_team=[
                _slot(0, "TOP", "Ornn", team="Ally"),
                _slot(1, "JUNGLE", "Viego", team="Ally"),
                _slot(2, "MIDDLE", "", is_self=True),
            ],
            their_team=[_slot(10, "TOP", "Jax", team="Enemy")],
        )
        st.current_draft = live_lcu
        st.lcu_watcher._last_raw_lcu_role = "MIDDLE"

        resp = client.post("/api/draft/role", json={"role": "TOP", "auto_recommend": True})
        assert resp.status_code == 200
        body = resp.json()
        assert body["draft_state"]["local_role"] == "TOP"
        assert st.lcu_watcher._manual_role_override == "TOP"
        assert st.lcu_watcher._override_base_lcu_role == "MIDDLE"
        assert st.lcu_watcher._last_turn_key == _compute_auto_push_turn_key(
            DraftState.model_validate(body["draft_state"])
        )

    async def _noop_async(_draft: DraftState, _auto_push: bool) -> None:
        return None

    watcher = LcuWatcher(ddragon=DataDragonService(), on_draft_update=_noop_async, default_role="MIDDLE")
    watcher._last_raw_lcu_role = "MIDDLE"
    watcher.set_manual_role_override("TOP", base_lcu_role="MIDDLE")
    assert watcher._manual_role_override == "TOP"
    assert watcher._override_base_lcu_role == "MIDDLE"
    watcher.set_manual_role_override("JUNGLE", base_lcu_role="TOP")
    # Second switch keeps original LCU base ("MIDDLE"), NOT previously overridden "TOP"
    assert watcher._manual_role_override == "JUNGLE"
    assert watcher._override_base_lcu_role == "MIDDLE"
    watcher.clear_manual_role_override()
    assert watcher._manual_role_override == ""


@pytest.mark.asyncio
async def test_token_budget_and_warm_latency_v049() -> None:
    dd, _, agent = _offline_agent()
    ori = dd.get_by_name("Orianna")
    ahri = dd.get_by_name("Ahri")
    profile = PlayerProfile(
        riot_id="SoloQTest#NA1",
        game_name="SoloQTest",
        tag_line="NA1",
        platform="NA1",
        region="AMERICAS",
        puuid="anon-test-puuid",
        primary_role="MIDDLE",
        data_source="riot_api",
        comfort_pool=["Orianna", "Syndra", "Ahri"],
        masteries=[
            ChampionMasterySummary(
                champion_id=ori.champion_id if ori else 61,
                champion_name="Orianna",
                champion_key=ori.key if ori else "Orianna",
                icon_url=ori.icon_url if ori else "",
                mastery_level=7,
                mastery_points=120000,
            )
        ],
        recent_champions=[
            RecentChampionPerf(
                champion_id=ahri.champion_id if ahri else 103,
                champion_name="Ahri",
                champion_key=ahri.key if ahri else "Ahri",
                icon_url=ahri.icon_url if ahri else "",
                games=8,
                wins=5,
                losses=3,
                win_rate=62.5,
                avg_kills=6.1,
                avg_deaths=2.4,
                avg_assists=7.2,
                kda=5.54,
                avg_cs_per_min=7.8,
                primary_role="MIDDLE",
                recent_streak="W2",
            )
        ],
    )

    schema_len = len(json.dumps(compact_llm_json_schema(), separators=(",", ":")))
    assert "COUNTERS, WIN RATE & COMP FIT OVER MASTERY" in DRAFT_SYSTEM_INSTRUCTION
    assert len(ARAM_SYSTEM_INSTRUCTION) < 900

    # Worst-case full Pick turn (9 revealed picks, hover, cc:0, tempo, blind/counter)
    pick_draft = DraftState(
        source="lcu",
        lcu_connected=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=2,
        local_role="MIDDLE",
        is_my_turn=True,
        turn_action_type="pick",
        enemies_remaining_to_pick=0,
        my_team=[
            _slot(0, "TOP", "Akshan", team="Ally"),
            _slot(1, "JUNGLE", "Master Yi", team="Ally"),
            _slot(2, "MIDDLE", "", intent="Orianna", is_self=True),
            _slot(3, "BOTTOM", "Jinx", team="Ally"),
            _slot(4, "UTILITY", "Lulu", team="Ally"),
        ],
        their_team=[
            _slot(10, "TOP", "Aatrox", team="Enemy"),
            _slot(11, "JUNGLE", "Jarvan IV", team="Enemy"),
            _slot(12, "MIDDLE", "Zed", team="Enemy"),
            _slot(13, "BOTTOM", "Kai'Sa", team="Enemy"),
            _slot(14, "UTILITY", "Nautilus", team="Enemy"),
        ],
    )
    pick_prep = await agent._prepare_context(pick_draft, profile, enrich_live_matchups=False)
    pick_prompt = agent._build_user_prompt(pick_prep["context"], profile)
    pick_total = len(DRAFT_SYSTEM_INSTRUCTION) + len(pick_prompt) + schema_len
    assert pick_total < 4800, f"Pick budget too large: {pick_total}"

    # Worst-case Ban turn with hover + all-roles hovers
    ban_draft = DraftState(
        source="lcu",
        lcu_connected=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="red",
        local_cell_id=2,
        local_role="MIDDLE",
        is_my_turn=True,
        turn_action_type="ban",
        enemies_remaining_to_pick=5,
        my_team=[
            _slot(0, "TOP", "", intent="Riven", team="Ally"),
            _slot(1, "JUNGLE", "", intent="Lee Sin", team="Ally"),
            _slot(2, "MIDDLE", "", intent="Yasuo", is_self=True),
            _slot(3, "BOTTOM", "", intent="Jinx", team="Ally"),
            _slot(4, "UTILITY", "", intent="Thresh", team="Ally"),
        ],
        their_team=[
            _slot(10 + i, r, "") for i, r in enumerate(["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"])
        ],
    )
    ban_prep = await agent._prepare_context(
        ban_draft, profile, turn_override="ban", enrich_live_matchups=False
    )
    ban_prompt = agent._build_user_prompt(ban_prep["context"], profile)
    ban_total = len(DRAFT_SYSTEM_INSTRUCTION) + len(ban_prompt) + schema_len
    assert ban_total < 4800, f"Ban budget too large: {ban_total}"

    # Warm instant latency < 40ms/call
    await agent.recommend_instant(pick_draft, profile)  # warmup
    t0 = time.perf_counter()
    for _ in range(10):
        await agent.recommend_instant(pick_draft, profile)
    avg_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
    assert avg_ms < 40.0, f"Warm recommend_instant too slow: {avg_ms:.1f}ms/call"
