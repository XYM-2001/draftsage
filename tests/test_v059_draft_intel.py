"""Regression tests for DraftSage v0.5.9 draft/ARAM scoring, calibration, Ban EV, and prompt upgrades."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from draftsage.agent.draft_agent import (
    DRAFT_SYSTEM_INSTRUCTION,
    DraftAdvisorAgent,
    _trim_board_synergies,
)
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.heuristic import (
    StatisticalFallbackProvider,
    prioritize_fit_tags,
)
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import compact_llm_json_schema
from draftsage.services.ddragon import DataDragonService
from draftsage.services.draft_simulator import DraftSimulator
from draftsage.services.lcu_watcher import BanEntry, DraftSlot, DraftState
from draftsage.services.opgg_mcp import OpggMcpClient
from draftsage.services.riot_api import (
    ChampionMasterySummary,
    PlayerProfile,
    RecentChampionPerf,
    build_demo_player_profile,
)


def _meta(
    name: str,
    *,
    role: str = "MIDDLE",
    wr: float = 51.0,
    pr: float = 6.0,
    br: float = 4.0,
    tier: int = 2,
    rank: int = 5,
    strong: list[dict[str, Any]] | None = None,
    weak: list[dict[str, Any]] | None = None,
    synergies: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "champion_name": name,
        "role": role,
        "win_rate": wr,
        "pick_rate": pr,
        "ban_rate": br,
        "tier": tier,
        "win_rate_rank": rank,
        "strong_against": strong or [],
        "weak_against": weak or [],
        "synergies": synergies or [],
    }


def test_confidence_calibration_is_monotonic_and_differentiated() -> None:
    cal = StatisticalFallbackProvider._calibrate_confidence
    pick_vals = [cal(s, mode="pick") for s in (50.0, 80.0, 110.0, 140.0, 175.0)]
    assert pick_vals == sorted(pick_vals)
    assert pick_vals[-1] > pick_vals[0] + 20
    assert pick_vals[0] >= 60
    assert pick_vals[-1] <= 96

    ban_vals = [cal(s, mode="ban") for s in (25.0, 50.0, 75.0, 100.0, 130.0)]
    assert ban_vals == sorted(ban_vals)
    assert ban_vals[-1] > ban_vals[0] + 20
    assert 58 <= ban_vals[0] and ban_vals[-1] <= 96

    # Gap awareness separates high-scoring top-4 cards instead of saturating at 98/98/98/97
    scores = [168.0, 154.0, 140.0, 126.0]
    card_confs = [
        cal(sc, mode="pick", rank=idx, top_score=scores[0])
        for idx, sc in enumerate(scores, start=1)
    ]
    assert len(set(card_confs)) == 4
    assert card_confs == sorted(card_confs, reverse=True)
    assert card_confs[0] <= 96 and card_confs[-1] >= 60


def test_ban_ev_synergy_dedupe_cap_same_role_pr_gate_and_defaults() -> None:
    # 1. synergy_denial dedupes duplicate enemy edges across roles and caps bonus <= 18.0
    dup_syns = [
        {"ally": "Yasuo", "win_rate": 56.0, "synergy_delta": 3.5},
        {"ally": "Yasuo", "win_rate": 56.0, "synergy_delta": 3.5},
        {"ally": "Diana", "win_rate": 55.5, "synergy_delta": 3.0},
        {"ally": "Ornn", "win_rate": 55.0, "synergy_delta": 3.0},
    ]
    base_stat = _meta("Malphite", role="TOP", wr=51.0, pr=5.0, br=4.0, synergies=dup_syns)
    ctx_syn = {
        "role": "TOP",
        "lane_meta": [base_stat],
        "all_roles_meta": {"TOP": [base_stat], "JUNGLE": [dict(base_stat, role="JUNGLE")]},
        "enemy_champions": ["Yasuo", "Diana", "Ornn"],
        "ally_champions": [],
        "unavailable_champions": [],
        "champion_traits": {"malphite": {"damage_type": "AP", "traits": ["tank", "anti_ad"], "roles": ["TOP"]}},
    }
    res_syn = StatisticalFallbackProvider.score_ban_candidates(ctx_syn)
    malph = next(x for x in res_syn if x["stat"]["champion_name"] == "Malphite")
    assert len(malph["synergy_denial_seen"]) == 3
    assert len(malph["synergy_denial"]) == 3
    assert malph["synergy_denial_bonus"] == pytest.approx(18.0)

    # 2. ally_hover_weaknesses uses actual ally_roles for same_role (0.72 base for cross-role)
    unindexed_base = {
        "role": "MIDDLE",
        "lane_meta": [_meta("Ahri", role="MIDDLE", wr=51.0, pr=6.0, br=4.0)],
        "all_roles_meta": {},
        "enemy_champions": [],
        "ally_champions": ["Jinx"],
        "ally_hover_weaknesses": {"Jinx": [{"opponent": "Nilah", "win_rate": 46.0, "delta": -4.0}]},
        "unavailable_champions": [],
    }
    cross_res = StatisticalFallbackProvider.score_ban_candidates(
        {**unindexed_base, "ally_roles": {"BOTTOM": "Jinx"}}
    )
    same_res = StatisticalFallbackProvider.score_ban_candidates(
        {**unindexed_base, "ally_roles": {"MIDDLE": "Jinx"}}
    )
    nilah_cross = next(x for x in cross_res if x["stat"]["champion_name"] == "Nilah")
    nilah_same = next(x for x in same_res if x["stat"]["champion_name"] == "Nilah")
    assert nilah_cross["same_role"] is False
    assert nilah_same["same_role"] is True
    assert nilah_cross["score"] < nilah_same["score"]
    # Unindexed champ fallback uses realistic low br=1.5, pr=1.5 (presence=3.0)
    assert nilah_cross["stat"]["ban_rate"] == 1.5
    assert nilah_cross["stat"]["pick_rate"] == 1.5
    assert nilah_cross["presence"] == 3.0

    # 3. anti_ad/anti_ap comp-punisher ban gated on pr >= max(min_pick_rate, 2.0)
    ctx_pr_gate = {
        "role": "TOP",
        "opgg_min_pick_rate": 0.0,
        "lane_meta": [
            _meta("Rammus", role="TOP", wr=52.0, pr=1.4, br=2.0),
            _meta("Malphite", role="TOP", wr=52.0, pr=4.5, br=5.0),
        ],
        "all_roles_meta": {},
        "enemy_champions": [],
        "ally_champions": ["Darius", "Lee Sin", "Jinx"],
        "team_comp_needs": {"pure_ad_count": 3, "ad_count": 3, "ap_count": 0, "pure_ap_count": 0},
        "champion_traits": {
            "rammus": {"damage_type": "AP", "traits": ["tank", "anti_ad"], "roles": ["JUNGLE"]},
            "malphite": {"damage_type": "AP", "traits": ["tank", "anti_ad"], "roles": ["TOP"]},
        },
        "unavailable_champions": [],
    }
    res_pr = StatisticalFallbackProvider.score_ban_candidates(ctx_pr_gate)
    rammus = next(x for x in res_pr if x["stat"]["champion_name"] == "Rammus")
    malph_pr = next(x for x in res_pr if x["stat"]["champion_name"] == "Malphite")
    assert "COMP_PUNISHER" not in rammus["fit_tags"]
    assert "COMP_PUNISHER" in malph_pr["fit_tags"]


def test_pick_matchup_delta_mean_and_hard_counter_gate() -> None:
    ctx = {
        "role": "MIDDLE",
        "opgg_min_pick_rate": 1.0,
        "enemy_champions": ["Sylas", "Lee Sin"],
        "ally_champions": [],
        "unavailable_champions": [],
        "lane_meta": [
            _meta(
                "Galio",
                wr=51.0,
                pr=5.0,
                strong=[
                    {"opponent": "Sylas", "win_rate": 54.0, "delta": 4.0},
                    {"opponent": "Lee Sin", "win_rate": 52.0, "delta": 2.0},
                ],
            ),
            # High raw sum (+2.2 vs cross-role) but tiny pick rate cheese -> NOT Hard Counter
            _meta(
                "Ziggs",
                wr=52.0,
                pr=0.3,
                strong=[{"opponent": "Sylas", "win_rate": 55.0, "delta": 5.0}],
            ),
            # Negative weighted lane matchup (-1.0 * 1.55 = -1.55) offset by cross-role (+2.4) -> raw sum +1.4, weighted +0.85
            _meta(
                "Ahri",
                wr=50.5,
                pr=8.0,
                strong=[{"opponent": "Lee Sin", "win_rate": 52.4, "delta": 2.4}],
                weak=[{"opponent": "Sylas", "win_rate": 49.0, "delta": -1.0}],
            ),
        ],
        "lane_matchup_read": {
            "enemy_lane_opponent": "Sylas",
            "enemy_lane_status": "revealed_assigned",
        },
        "champion_traits": {
            "galio": {"damage_type": "AP", "traits": ["tank"]},
            "ziggs": {"damage_type": "AP", "traits": ["poke"]},
            "ahri": {"damage_type": "AP", "traits": ["mobility"]},
        },
    }
    scored = StatisticalFallbackProvider.score_pick_candidates(ctx)
    by_name = {s["name"]: s for s in scored}

    # Revealed 2-enemy mean: (4.0 + 2.0) / 2 = 3.0 (matching Stage-2 sum/len)
    assert by_name["Galio"]["counter_delta"] == 6.0
    assert by_name["Galio"]["matchup_delta_mean"] == 3.0
    assert by_name["Galio"]["matched_enemy_count"] == 2
    assert by_name["Galio"]["tag"] == "Hard Counter"
    card = StatisticalFallbackProvider.build_pick_recommendation(by_name["Galio"], rank=1, context=ctx)
    assert card.matchup_delta == 3.0
    assert "+3.0%" in card.rationale

    # Low-sample cheese and weak weighted counter are excluded from Hard Counter
    assert by_name["Ziggs"]["is_low_sample"] is True
    assert by_name["Ziggs"]["tag"] != "Hard Counter"
    assert by_name["Ahri"]["weighted_counter_pts"] < 1.5
    assert by_name["Ahri"]["tag"] != "Hard Counter"


def test_comp_bonus_bucket_caps_and_melee_vs_ranged_penalty() -> None:
    # 1. Anti-dive cap <= 12.0 (Poppy vs Heavy Dive + 3 dashes + Pick/Dive + stealth)
    dive_ctx = {
        "role": "TOP",
        "enemy_champions": ["Kha'Zix", "Rengar", "Akali", "Yone", "Rakan"],
        "ally_champions": ["Jinx"],
        "ally_comp_archetype": "",
        "enemy_comp_archetype": "Pick / Dive",
        "team_comp_needs": {"picked_count": 1, "tank_count": 1, "engage_count": 1, "hard_cc_count": 1, "hypercarry_count": 1},
        "enemy_comp_threats": {
            "threat_tags": ["Heavy Dive/Mobility", "Double Assassin"],
            "tank_count": 0,
            "melee_count": 5,
            "range_count": 0,
        },
        "lane_meta": [
            _meta("Poppy", role="TOP", wr=50.0, pr=5.0),
            _meta("Garen", role="TOP", wr=50.0, pr=5.0),
        ],
        "champion_traits": {
            "poppy": {"damage_type": "AD", "traits": ["tank", "anti_dash", "anti_dive", "peel"]},
            "garen": {"damage_type": "AD", "traits": ["bruiser"]},
        },
        "unavailable_champions": [],
    }
    poppy = next(x for x in StatisticalFallbackProvider.score_pick_candidates(dive_ctx) if x["name"] == "Poppy")
    # Previously 10.5 + 4.0 + 5.0 + 3.5 = 23.0; now strictly capped <= 12.0
    assert poppy["comp_bonus"] == pytest.approx(12.0)

    # 2. Anti-AD cap <= 15.0 (Malphite vs Heavy AD + Heavy AA)
    ad_ctx = {
        **dive_ctx,
        "enemy_champions": ["Yasuo", "Yone", "Jinx", "Viego", "Tryndamere"],
        "enemy_comp_archetype": "",
        "enemy_comp_threats": {"threat_tags": ["Heavy AD", "Heavy AA"], "tank_count": 0, "melee_count": 4, "range_count": 1},
        "lane_meta": [_meta("Malphite", role="TOP", wr=50.0, pr=6.0)],
        "champion_traits": {"malphite": {"damage_type": "AP", "traits": ["tank", "anti_ad"]}},
    }
    malph = StatisticalFallbackProvider.score_pick_candidates(ad_ctx)[0]
    # Previously 13.0 + 6.5 = 19.5; now capped at 15.0
    assert malph["comp_bonus"] == pytest.approx(15.0)

    # 3. Wombo cap <= 12.0 (Malphite with Yasuo + Orianna + Teamfight/Wombo)
    wombo_ctx = {
        "role": "TOP",
        "enemy_champions": [],
        "ally_champions": ["Yasuo", "Orianna"],
        "ally_comp_archetype": "Teamfight / Wombo",
        "enemy_comp_archetype": "",
        "team_comp_needs": {"picked_count": 2, "tank_count": 1, "engage_count": 1, "hard_cc_count": 1},
        "enemy_comp_threats": {"threat_tags": [], "tank_count": 0, "melee_count": 0, "range_count": 0},
        "lane_meta": [_meta("Malphite", role="TOP", wr=50.0, pr=6.0)],
        "champion_traits": {"malphite": {"damage_type": "AP", "traits": ["tank", "knockup", "engage", "teamfight"]}},
        "unavailable_champions": [],
    }
    malph_w = StatisticalFallbackProvider.score_pick_candidates(wombo_ctx)[0]
    # Previously 9.0 + 6.5 + 5.5 = 21.0; now capped at 12.0
    assert malph_w["comp_bonus"] == pytest.approx(12.0)

    # 4. Melee-vs-4+-ranged penalty (-4.5) applies to immobile bruiser Darius, not mobile Camille
    ranged_ctx = {
        "role": "TOP",
        "enemy_champions": ["Quinn", "Kindred", "Orianna", "Caitlyn", "Karma"],
        "ally_champions": [],
        "team_comp_needs": {"picked_count": 0, "tank_count": 0, "engage_count": 0, "hard_cc_count": 1},
        "enemy_comp_threats": {"threat_tags": [], "tank_count": 0, "melee_count": 0, "range_count": 5},
        "lane_meta": [
            _meta("Darius", role="TOP", wr=50.0, pr=6.0),
            _meta("Camille", role="TOP", wr=50.0, pr=6.0),
        ],
        "champion_traits": {
            "darius": {"damage_type": "AD", "traits": ["bruiser", "frontline"]},
            "camille": {"damage_type": "AD", "traits": ["diver", "mobility"]},
        },
        "unavailable_champions": [],
    }
    r_scored = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates(ranged_ctx)}
    assert r_scored["Darius"]["comp_bonus"] == pytest.approx(-4.5)
    assert any("kited" in n.lower() for n in r_scored["Darius"]["counter_notes"])
    assert r_scored["Camille"]["comp_bonus"] == pytest.approx(0.0)


def test_red_flags_prioritized_and_anti_synergies_retained() -> None:
    tags = ["ANTI_DIVE", "FRONTLINE", "ENGAGE", "COLD_FORM", "WARN_4AP"]
    assert prioritize_fit_tags(tags)[:3] == ["WARN_4AP", "COLD_FORM", "ANTI_DIVE"]

    # End-to-end inside score_pick_candidates: cold-form pick with 3+ positive tags keeps COLD_FORM in fit_tags[:3]
    ctx = {
        "role": "MIDDLE",
        "enemy_champions": ["Zed", "Katarina"],
        "ally_champions": ["Yasuo", "Ornn"],
        "team_comp_needs": {"picked_count": 2, "tank_count": 1, "engage_count": 1, "hard_cc_count": 1},
        "enemy_comp_threats": {"threat_tags": ["Heavy Dive/Mobility"], "tank_count": 0, "melee_count": 2, "range_count": 0},
        "lane_meta": [_meta("Galio", wr=51.5, pr=5.0)],
        "recent_champions": [{"champion_name": "Galio", "games": 8, "win_rate": 25.0, "kda": 1.3, "primary_role": "MIDDLE", "recent_streak": "L4"}],
        "masteries": [{"champion_name": "Galio", "mastery_points": 80_000, "mastery_level": 9}],
        "champion_traits": {"galio": {"damage_type": "AP", "traits": ["tank", "anti_dive", "engage", "knockup"]}},
        "unavailable_champions": [],
    }
    galio = StatisticalFallbackProvider.score_pick_candidates(ctx)[0]
    assert galio["is_cold_form"] is True
    assert "COLD_FORM" in galio["fit_tags"]

    # _trim_board_synergies preserves top 16 positive + bottom 8 negative anti-synergies deduped
    syns = [
        {"ally": f"Champ{i}", "win_rate": 60.0 - i * 0.5, "synergy_delta": 10.0 - i * 0.5}
        for i in range(30)
    ]
    syns.append({"ally": "Champ29", "win_rate": 45.5, "synergy_delta": -4.5})  # dup worst
    trimmed = _trim_board_synergies(syns)
    assert len(trimmed) == 24
    names = {e["ally"] for e in trimmed}
    assert "Champ0" in names and "Champ15" in names
    assert "Champ29" in names and "Champ22" in names
    assert "Champ18" not in names


def test_aram_comp_depth_mayhem_gate_swap_delta_and_prompt() -> None:
    provider = StatisticalFallbackProvider()
    aram_ctx = {
        "game_mode": "aram_mayhem",
        "turn_type": "pick",
        "current_champion": "Zed",
        "bench_champions": ["Seraphine", "Malphite", "Vayne"],
        "pool_status_map": {
            "zed": "current",
            "seraphine": "bench",
            "malphite": "bench",
            "vayne": "bench",
            "lux": "trade_target",
        },
        "ally_champions": ["Corki", "Shyvana", "Jhin"],
        "team_comp_needs": {
            "picked_count": 3,
            "ad_count": 3,
            "ap_count": 2,
            "pure_ad_count": 1,  # 2 allies are MIXED -> must NOT trigger 4-AD penalty!
            "pure_ap_count": 0,
            "tank_count": 0,
            "engage_count": 0,
            "poke_count": 3,
            "waveclear_count": 0,
            "healing_count": 0,
            "hard_cc_count": 0,
            "assassin_count": 0,
            "gap_summary": "Need frontline, hard CC, waveclear.",
        },
        "enemy_comp_threats": {"threat_tags": ["Multi-Tank", "Heavy Sustain/Healing"], "tank_count": 2, "healing_count": 2},
        "lane_meta": [
            {
                "champion_name": "Zed",
                "win_rate": 50.0,
                "pick_rate": 5.0,
                "tier": 2,
                "win_rate_rank": 10,
                "top_augments": [{"id": 1, "name": "Weak Aug", "tier": 3, "rarity": "silver", "description": "Minor bonus"}],
            },
            {
                "champion_name": "Seraphine",
                "win_rate": 51.0,
                "pick_rate": 6.0,
                "tier": 1,
                "win_rate_rank": 3,
                "top_augments": [{"id": 2, "name": "Archangel Flow", "tier": 0, "rarity": "prismatic", "description": "Grants huge shield and healing"}],
            },
            {
                "champion_name": "Malphite",
                "win_rate": 50.5,
                "pick_rate": 6.0,
                "tier": 2,
                "win_rate_rank": 6,
                "top_augments": [{"id": 3, "name": "Filler B", "tier": 3, "rarity": "gold", "description": "Minor armor"}],
            },
            {
                "champion_name": "Vayne",
                "win_rate": 50.0,
                "pick_rate": 4.0,
                "tier": 2,
                "win_rate_rank": 12,
            },
            {
                "champion_name": "Lux",
                "win_rate": 52.0,
                "pick_rate": 8.0,
                "tier": 1,
                "win_rate_rank": 2,
            },
        ],
        "champion_traits": {
            "zed": {"damage_type": "AD", "traits": ["assassin"]},
            "seraphine": {"damage_type": "AP", "traits": ["waveclear", "healing", "hard_cc", "enchanter"]},
            "malphite": {"damage_type": "AP", "traits": ["tank", "frontline", "engage", "hard_cc"]},
            "vayne": {"damage_type": "AD", "traits": ["anti_tank", "hypercarry"]},
            "lux": {"damage_type": "AP", "traits": ["poke", "waveclear"]},
        },
        "masteries": [],
        "recent_champions": [],
    }
    scored = {x["name"]: x for x in StatisticalFallbackProvider.score_aram_candidates(aram_ctx)}
    # pure_ad_count=1 -> Vayne does NOT get WARN_4AD penalty!
    assert "WARN_4AD" not in scored["Vayne"]["fit_tags"]
    assert "ANTI_TANK" in scored["Vayne"]["fit_tags"]
    # Seraphine gets waveclear + sustain + hard_cc
    assert scored["Seraphine"]["comp_bonus"] >= 15.5
    # Lux gets poke saturation penalty (-3.5) offset by waveclear (+5.5) => +2.0
    assert scored["Lux"]["comp_bonus"] == pytest.approx(2.0)

    # Melee Mayhem +2.0 gated on real S+/S augments (tier <= 1)
    malph_weak = scored["Malphite"]["score"]
    ctx_strong_aug = {
        **aram_ctx,
        "lane_meta": [
            {**m, "top_augments": [{"id": 99, "name": "Goliath", "tier": 0, "rarity": "prismatic", "description": "Huge health"}]}
            if m["champion_name"] == "Malphite"
            else m
            for m in aram_ctx["lane_meta"]
        ],
    }
    malph_strong = next(
        x["score"]
        for x in StatisticalFallbackProvider.score_aram_candidates(ctx_strong_aug)
        if x["name"] == "Malphite"
    )
    # S+ adds +2.5 + melee gate adds +2.0 = +4.5 delta
    assert malph_strong - malph_weak == pytest.approx(4.5)

    # Bench swap delta appears in tradeoff
    payload = provider._recommend_aram_picks(aram_ctx)
    sera_card = next(r for r in payload.recommendations if r.champion_name == "Seraphine")
    assert "vs keeping Zed" in sera_card.tradeoff

    # ARAM prompt preserves trade_target, includes comp counts, delta/fit hints, and augment rarity/effect tag
    dd = DataDragonService()
    prof = build_demo_player_profile(dd, preferred_role="MIDDLE")
    prompt_obj = json.loads(DraftAdvisorAgent._build_user_prompt(aram_ctx, prof))
    by_c = {row["c"]: row for row in prompt_obj["pool"]}
    assert by_c["Lux"]["p"] == "trade_target"
    assert by_c["Zed"]["p"] == "cur"
    assert by_c["Seraphine"]["p"] == "bench"
    assert "comp" in prompt_obj and prompt_obj["comp"]["wc"] == 0
    assert by_c["Seraphine"]["delta"] > 0
    assert by_c["Seraphine"]["fit"]
    assert by_c["Seraphine"]["augs"][0] == "Archangel Flow(T0,pris,shd)"

    # Pin cur + ALL bench champs even when lane_meta has >14 entries
    big_meta = [
        {"champion_name": f"Filler{i}", "win_rate": 58.0 - i * 0.2, "pick_rate": 5.0, "tier": 1, "win_rate_rank": i + 1}
        for i in range(15)
    ] + [aram_ctx["lane_meta"][0], aram_ctx["lane_meta"][1]]
    big_ctx = {**aram_ctx, "lane_meta": big_meta, "pool_status_map": {**aram_ctx["pool_status_map"], **{f"filler{i}": "trade_target" for i in range(15)}}}
    big_prompt = json.loads(DraftAdvisorAgent._build_user_prompt(big_ctx, prof))
    big_names = {row["c"] for row in big_prompt["pool"]}
    assert "Zed" in big_names and "Seraphine" in big_names


@pytest.mark.asyncio
async def test_draft_prompt_traits_threat_counts_and_strict_budget() -> None:
    dd = DataDragonService()
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    agent = DraftAdvisorAgent(dd, opgg, router)
    schema_len = len(json.dumps(compact_llm_json_schema(), separators=(",", ":")))

    assert "COUNTERS, WIN RATE & COMP FIT OVER MASTERY" in DRAFT_SYSTEM_INSTRUCTION
    assert len(DRAFT_SYSTEM_INSTRUCTION) <= 850

    now_ms = int(time.time() * 1000)
    mids = [
        "Ahri", "Orianna", "Syndra", "Galio", "Vex", "Viktor", "Hwei", "Malzahar",
        "Lux", "Swain", "Anivia", "Brand", "Aurelion Sol", "Taliyah", "Akali", "Sylas",
    ]
    masteries = [
        ChampionMasterySummary(
            champion_id=info.champion_id,
            champion_name=info.name,
            champion_key=info.key,
            icon_url=info.icon_url,
            mastery_level=12,
            mastery_points=120_000 - i * 4_000,
            last_play_time=now_ms - 2 * 86_400_000,
        )
        for i, n in enumerate(mids)
        if (info := dd.get_by_name(n)) is not None
    ]
    recents = [
        RecentChampionPerf(
            champion_id=info.champion_id,
            champion_name=info.name,
            champion_key=info.key,
            icon_url=info.icon_url,
            games=10,
            wins=6,
            losses=4,
            win_rate=60.0,
            avg_kills=6,
            avg_deaths=3,
            avg_assists=5,
            kda=3.5,
            avg_cs_per_min=7.5,
            primary_role="MIDDLE",
            recent_streak="W3",
        )
        for n in mids
        if (info := dd.get_by_name(n)) is not None
    ]
    prof = PlayerProfile(
        riot_id="Stress#NA1",
        game_name="Stress",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="p",
        primary_role="MIDDLE",
        masteries=masteries,
        recent_champions=recents,
        comfort_pool=mids[:12],
        data_source="riot_api",
    )
    roles = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
    allies = [("TOP", "Ornn"), ("JUNGLE", "Jarvan IV"), ("BOTTOM", "Jinx"), ("UTILITY", "Thresh")]
    enemies = [("TOP", "K'Sante"), ("JUNGLE", "Kha'Zix"), ("MIDDLE", "Katarina"), ("BOTTOM", "Miss Fortune"), ("UTILITY", "Rakan")]
    bans = ["Zed", "Yasuo", "Yone", "LeBlanc", "Fizz", "Caitlyn", "Draven", "Nautilus", "Leona", "Darius"]
    st = DraftState(
        source="lcu",
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="red",
        local_cell_id=2,
        local_role="MIDDLE",
        is_my_turn=True,
        turn_action_type="pick",
        my_team=[
            DraftSlot(cell_id=i, assigned_role=r, is_self=(r == "MIDDLE"), display_label=f"A{i}", champion_name=dict(allies).get(r, ""), locked_in=(r != "MIDDLE"))
            for i, r in enumerate(roles)
        ],
        their_team=[
            DraftSlot(cell_id=5 + i, assigned_role=r, display_label=f"E{i}", champion_name=dict(enemies)[r], locked_in=True)
            for i, r in enumerate(roles)
        ],
        my_bans=[BanEntry(champion_name=b) for b in bans[:5]],
        their_bans=[BanEntry(champion_name=b) for b in bans[5:]],
    )

    for turn in ("pick", "ban"):
        prep = await agent._prepare_context(st, prof, turn_override=turn, enrich_live_matchups=False)
        scored = agent._compute_scored_candidates(prep["context"])
        prompt_str = agent._build_user_prompt(prep["context"], prof, scored_candidates=scored)
        total = len(DRAFT_SYSTEM_INSTRUCTION) + len(prompt_str) + schema_len
        assert total < 4700, f"{turn} prompt budget {total} >= 4700"
        obj = json.loads(prompt_str)
        board = obj["board"]
        assert board["chan"] >= 1 and board["dash"] >= 1 and board["proj"] >= 1 and board["stl"] >= 1
        assert any(len(c.get("t", [])) == 3 for c in obj["cands"])
        all_traits = {t for c in obj["cands"] for t in c.get("t", [])}
        assert all_traits.intersection({"early", "scaling", "splitpush", "diver", "assassin", "mobility", "counter_vulnerable", "global"})

    # Also verify simulator scenarios stay under 4700 chars
    sim = DraftSimulator(dd)
    for scen in sim.list_scenarios():
        if scen["game_mode"] != "draft":
            continue
        for step in range(scen["step_count"]):
            sst = sim.select_scenario(scen["scenario_id"], step)
            sprof = build_demo_player_profile(dd, preferred_role=sst.local_role or "MIDDLE")
            prep = await agent._prepare_context(sst, sprof, enrich_live_matchups=False)
            scored = agent._compute_scored_candidates(prep["context"])
            prompt_str = agent._build_user_prompt(prep["context"], sprof, scored_candidates=scored)
            assert len(DRAFT_SYSTEM_INSTRUCTION) + len(prompt_str) + schema_len < 4700

    await opgg.aclose()
    await router.aclose()
