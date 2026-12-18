"""Comprehensive regression & intelligence tests for DraftSage v0.5.0 Challenger Draft Intelligence.

Covers:
1. 5v5 Comp Archetype classification (`Teamfight / Wombo`, `Protect Carry`, `Poke / Siege`,
   `Pick / Dive`, `Splitpush`, `Balanced`), `melee_count` / `range_count`, and `Heavy Melee`.
2. Cross-Role Mechanic Counters (`CHANNEL_STOP`, multi-dash `ANTI_DIVE`, `PROJ_DENY`,
   `ANTI_MELEE`, `ANTI_SPLIT`).
3. 5v5 Win-Con Coherence (`WINCON_FIT`, `COMP_CTR`), Solo-Lane Gank Safety (`GANK_SAFE` vs
   `gank_warn`), Jungle Gank Synergy (`GANK_SYNERGY` vs zero-CC jungler penalty), and
   Blind-Pick Multi-Role Flex Deception (`FLEX_PICK`).
4. Remaining-Pick Urgency (`allies_remaining_to_pick=0` amplification + `last:1` prompt flag,
   and `allies_remaining_to_pick=2` without Bot softening moderate AP skew).
5. Challenger Ban Intelligence (OTP discount, live deduped `ally_hover_weaknesses` ban shield,
   Red-side B1 `FIRST_PICK_DENY`, multi-role `FLEX_THREAT`, and Ban `matchup_delta` hydration).
6. Signal D Enemy Comp-Need & Yasuo Knockup Combo Inference in `DraftAdvisorAgent`.
7. Stage 2 Anti-Trap Rank-1 Guard promoting clean alternatives over flagged LLM trap picks.
8. Prompt token budget (`< 4700`), `DRAFT_SYSTEM_INSTRUCTION` invariants, and `< 40ms` warm latency.
"""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from draftsage.agent.draft_agent import (
    DRAFT_SYSTEM_INSTRUCTION,
    DraftAdvisorAgent,
)
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.base import LLMCallResult, LLMProvider
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    ChampionRecommendation,
    DraftRecommendationPayload,
    TokenUsage,
    compact_llm_json_schema,
)
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import (
    DraftSlot,
    DraftState,
    compute_team_comp,
)
from draftsage.services.opgg_mcp import ChampionMetaStats, MatchupEdge, OpggMcpClient
from draftsage.services.riot_api import build_demo_player_profile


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
    tier: int | None = None,
    strong: list[MatchupEdge] | None = None,
    weak: list[MatchupEdge] | None = None,
) -> dict[str, Any]:
    return ChampionMetaStats(
        champion_name=name,
        role=role,
        tier=tier if tier is not None else (1 if wr >= 52.0 else 2),
        win_rate=wr,
        win_rate_rank=rank,
        pick_rate=pr,
        ban_rate=br,
        strong_against=strong or [],
        weak_against=weak or [],
        synergies=[],
    ).model_dump()


def _traits_map(dd: DataDragonService) -> dict[str, dict[str, Any]]:
    return {
        k: {
            "damage_type": v.damage_type,
            "traits": list(v.traits),
            "roles": list(v.roles),
        }
        for k, v in dd._by_name.items()
    }


def _offline_agent(
    *,
    extra_providers: list[LLMProvider] | None = None,
    provider_order: list[str] | None = None,
) -> tuple[DataDragonService, OpggMcpClient, DraftAdvisorAgent]:
    dd = DataDragonService()
    cfg = AppConfig()
    cfg.llm.provider_order = provider_order or ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore(), enable_response_cache=False)
    for prov in extra_providers or []:
        router.register_provider(prov)
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", ranking_priority="win_rate")
    opgg._live_fail_until = 9999999999.0
    agent = DraftAdvisorAgent(dd, opgg, router)
    return dd, opgg, agent


# ---------------------------------------------------------------------------
# 1. Comp Archetype Classification & Melee/Range Analysis
# ---------------------------------------------------------------------------


def test_comp_archetype_and_melee_range_classification() -> None:
    dd = DataDragonService()

    wombo = compute_team_comp(
        [_slot(0, "TOP", "Malphite"), _slot(1, "JUNGLE", "Jarvan IV"), _slot(2, "MIDDLE", "Orianna")],
        dd,
        is_enemy=False,
    )
    assert wombo.comp_archetype == "Teamfight / Wombo"
    assert wombo.melee_count == 2
    assert wombo.range_count == 1

    protect = compute_team_comp(
        [_slot(0, "BOTTOM", "Jinx"), _slot(1, "UTILITY", "Lulu"), _slot(2, "TOP", "Shen")],
        dd,
        is_enemy=False,
    )
    assert protect.comp_archetype == "Protect Carry"
    assert protect.melee_count == 1
    assert protect.range_count == 2

    poke = compute_team_comp(
        [_slot(0, "MIDDLE", "Xerath"), _slot(1, "TOP", "Jayce"), _slot(2, "BOTTOM", "Ezreal")],
        dd,
        is_enemy=False,
    )
    assert poke.comp_archetype == "Poke / Siege"

    dive = compute_team_comp(
        [_slot(0, "TOP", "Camille"), _slot(1, "JUNGLE", "Nocturne"), _slot(2, "MIDDLE", "LeBlanc")],
        dd,
        is_enemy=True,
    )
    assert dive.comp_archetype == "Pick / Dive"

    split = compute_team_comp(
        [_slot(0, "TOP", "Fiora"), _slot(1, "JUNGLE", "Trundle"), _slot(2, "BOTTOM", "Tristana")],
        dd,
        is_enemy=False,
    )
    assert split.comp_archetype == "Splitpush"

    balanced = compute_team_comp(
        [_slot(0, "TOP", "Darius"), _slot(1, "MIDDLE", "Ahri"), _slot(2, "BOTTOM", "Jhin")],
        dd,
        is_enemy=False,
    )
    assert balanced.comp_archetype == "Balanced"

    heavy_melee_enemy = compute_team_comp(
        [
            _slot(10, "TOP", "Darius", team="Enemy"),
            _slot(11, "JUNGLE", "Lee Sin", team="Enemy"),
            _slot(12, "MIDDLE", "Yasuo", team="Enemy"),
            _slot(13, "UTILITY", "Leona", team="Enemy"),
        ],
        dd,
        is_enemy=True,
    )
    assert heavy_melee_enemy.melee_count == 4
    assert heavy_melee_enemy.range_count == 0
    assert "Heavy Melee" in heavy_melee_enemy.threat_tags


# ---------------------------------------------------------------------------
# 2. Cross-Role Mechanic Counter Matrix
# ---------------------------------------------------------------------------


def test_cross_role_mechanic_counter_matrix() -> None:
    dd = DataDragonService()
    tmap = _traits_map(dd)

    # Channel Interrupt vs Katarina + Samira
    ch_ctx = {
        "role": "UTILITY",
        "ally_champions": ["Garen", "Lee Sin", "Orianna", "Jinx"],
        "enemy_champions": ["Darius", "Katarina", "Samira"],
        "lane_meta": [_meta("Alistar", "UTILITY", 51.0, 1), _meta("Karma", "UTILITY", 51.0, 2)],
        "champion_traits": tmap,
        "team_comp_needs": {"picked_count": 4, "tank_count": 1},
        "enemy_comp_threats": {"tank_count": 0, "melee_count": 2},
    }
    ch_scored = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates(ch_ctx)}
    assert "CHANNEL_STOP" in ch_scored["Alistar"]["fit_tags"]
    assert "CHANNEL_STOP" not in ch_scored["Karma"]["fit_tags"]

    # Multi-dash Lockdown vs Yasuo + Lee Sin + Irelia
    dash_ctx = {
        "role": "MIDDLE",
        "ally_champions": ["Ornn", "Jinx", "Lulu"],
        "enemy_champions": ["Irelia", "Lee Sin", "Yasuo"],
        "lane_meta": [_meta("Vex", "MIDDLE", 51.0, 1), _meta("Xerath", "MIDDLE", 51.0, 2)],
        "champion_traits": tmap,
        "team_comp_needs": {"picked_count": 3, "tank_count": 1, "peel_count": 1},
        "enemy_comp_threats": {"tank_count": 0, "melee_count": 3, "threat_tags": ["Heavy Melee"]},
    }
    dash_scored = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates(dash_ctx)}
    assert "ANTI_DIVE" in dash_scored["Vex"]["fit_tags"]
    assert dash_scored["Vex"]["score"] > dash_scored["Xerath"]["score"] + 5.0

    # Projectile Denial vs Miss Fortune + Ezreal + Nami
    proj_ctx = {
        "role": "UTILITY",
        "ally_champions": ["Gnar", "Viego", "Orianna", "Ashe"],
        "enemy_champions": ["Ezreal", "Nami", "Miss Fortune"],
        "lane_meta": [_meta("Braum", "UTILITY", 51.0, 1), _meta("Soraka", "UTILITY", 51.0, 2)],
        "champion_traits": tmap,
        "team_comp_needs": {"picked_count": 4, "tank_count": 1},
        "enemy_comp_threats": {"tank_count": 0, "melee_count": 0},
    }
    proj_scored = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates(proj_ctx)}
    assert "PROJ_DENY" in proj_scored["Braum"]["fit_tags"]
    assert "PROJ_DENY" not in proj_scored["Soraka"]["fit_tags"]

    # Anti-Melee vs 4 Melee enemies
    melee_ctx = {
        "role": "TOP",
        "ally_champions": ["Sejuani", "Orianna", "Jinx", "Lulu"],
        "enemy_champions": ["Aatrox", "Jarvan IV", "Sylas", "Leona"],
        "lane_meta": [_meta("Illaoi", "TOP", 51.0, 1), _meta("Quinn", "TOP", 51.0, 2)],
        "champion_traits": tmap,
        "team_comp_needs": {"picked_count": 4, "tank_count": 1, "peel_count": 1},
        "enemy_comp_threats": {"tank_count": 1, "melee_count": 4, "threat_tags": ["Heavy Melee"]},
    }
    melee_scored = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates(melee_ctx)}
    assert "ANTI_MELEE" in melee_scored["Illaoi"]["fit_tags"]

    # Anti-Split vs Fiora
    split_ctx = {
        "role": "TOP",
        "ally_champions": ["Vi", "Syndra", "Jinx", "Nautilus"],
        "enemy_champions": ["Fiora", "Elise"],
        "lane_meta": [_meta("Jax", "TOP", 51.0, 1), _meta("Sion", "TOP", 51.0, 2)],
        "champion_traits": tmap,
        "team_comp_needs": {"picked_count": 4, "tank_count": 1},
        "enemy_comp_threats": {"tank_count": 0, "threat_tags": ["Splitpush Threat"]},
    }
    split_scored = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates(split_ctx)}
    assert "ANTI_SPLIT" in split_scored["Jax"]["fit_tags"]


# ---------------------------------------------------------------------------
# 3. Win-Con Coherence, Solo-Lane Gank Safety, Jungle Setup & Blind Flex
# ---------------------------------------------------------------------------


def test_wincon_coherence_gank_safety_jungle_synergy_and_flex() -> None:
    dd = DataDragonService()
    tmap = _traits_map(dd)

    # Win-con coherence + enemy archetype counter
    arch_ctx = {
        "role": "UTILITY",
        "ally_champions": ["Malphite", "Orianna", "Miss Fortune"],
        "enemy_champions": ["Amumu", "Kennen", "Yasuo"],
        "ally_comp_archetype": "Teamfight / Wombo",
        "enemy_comp_archetype": "Teamfight / Wombo",
        "lane_meta": [
            _meta("Alistar", "UTILITY", 51.0, 1),
            _meta("Janna", "UTILITY", 51.0, 2),
            _meta("Sona", "UTILITY", 51.0, 3),
        ],
        "champion_traits": tmap,
        "team_comp_needs": {"picked_count": 3, "tank_count": 1, "comp_archetype": "Teamfight / Wombo"},
        "enemy_comp_threats": {"tank_count": 1, "melee_count": 2, "comp_archetype": "Teamfight / Wombo"},
    }
    arch_scored = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates(arch_ctx)}
    assert "WINCON_FIT" in arch_scored["Alistar"]["fit_tags"] or "COMP_CTR" in arch_scored["Alistar"]["fit_tags"]
    assert "COMP_CTR" in arch_scored["Janna"]["fit_tags"]

    # Solo-lane gank safety vs enemy Elise (Ahri GANK_SAFE vs Xerath gank_warn)
    gank_ctx = {
        "role": "MIDDLE",
        "ally_champions": ["Garen", "Viego", "Jinx", "Thresh"],
        "enemy_champions": ["Elise", "Darius"],
        "lane_meta": [_meta("Ahri", "MIDDLE", 51.0, 1), _meta("Xerath", "MIDDLE", 51.0, 2)],
        "champion_traits": tmap,
        "team_comp_needs": {"picked_count": 4, "tank_count": 1},
        "enemy_comp_threats": {"tank_count": 0},
    }
    gank_scored = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates(gank_ctx)}
    assert "GANK_SAFE" in gank_scored["Ahri"]["fit_tags"]
    assert gank_scored["Xerath"]["gank_warn"] is True
    assert gank_scored["Ahri"]["score"] > gank_scored["Xerath"]["score"] + 5.0

    # Jungle Gank-Setup Synergy (with 2 hard-CC lanes vs 0 hard-CC lanes)
    jgl_cc_lanes = {
        "role": "JUNGLE",
        "ally_champions": ["Twisted Fate", "Leona"],
        "enemy_champions": ["Vi"],
        "lane_meta": [_meta("Elise", "JUNGLE", 51.0, 1), _meta("Karthus", "JUNGLE", 51.0, 2)],
        "champion_traits": tmap,
        "team_comp_needs": {"picked_count": 2, "tank_count": 1, "ad_count": 1, "ap_count": 1},
        "enemy_comp_threats": {},
    }
    jgl_res = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates(jgl_cc_lanes)}
    assert "GANK_SYNERGY" in jgl_res["Elise"]["fit_tags"]

    jgl_no_cc_lanes = {
        "role": "JUNGLE",
        "ally_champions": ["Dr. Mundo", "Corki", "Yuumi"],
        "enemy_champions": ["Viego"],
        "lane_meta": [_meta("Sejuani", "JUNGLE", 51.0, 1), _meta("Master Yi", "JUNGLE", 51.0, 2)],
        "champion_traits": tmap,
        "team_comp_needs": {"picked_count": 3, "tank_count": 1, "ad_count": 1, "ap_count": 1, "hard_cc_count": 0},
        "enemy_comp_threats": {},
    }
    jgl_nocc = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates(jgl_no_cc_lanes)}
    assert "HARD_CC" in jgl_nocc["Sejuani"]["fit_tags"]
    assert any("zero hard-cc" in n.lower() for n in jgl_nocc["Master Yi"]["counter_notes"])

    # Blind-pick multi-role FLEX_PICK deception
    flex_ctx = {
        "role": "MIDDLE",
        "ally_champions": ["Jarvan IV"],
        "enemy_champions": [],
        "enemies_remaining_to_pick": 4,
        "lane_matchup_read": {"pick_position_mode": "blind_pick"},
        "lane_meta": [_meta("Karma", "MIDDLE", 51.0, 1), _meta("Lux", "MIDDLE", 51.0, 2)],
        "champion_traits": tmap,
        "team_comp_needs": {"picked_count": 1, "tank_count": 0},
        "enemy_comp_threats": {},
    }
    flex_res = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates(flex_ctx)}
    assert "FLEX_PICK" in flex_res["Karma"]["fit_tags"]


# ---------------------------------------------------------------------------
# 4. Remaining-Pick Urgency & Softened Moderate AP Skew
# ---------------------------------------------------------------------------


def test_remaining_pick_urgency_and_moderate_ap_softening() -> None:
    dd = DataDragonService()
    tmap = _traits_map(dd)

    # Same 0-frontline 0-engage comp, comparing last pick (allies_remaining=0) vs early (allies_remaining=2)
    base_ctx = {
        "role": "TOP",
        "ally_champions": ["Ahri", "Jinx", "Soraka"],
        "enemy_champions": ["Garen", "Viego"],
        "ally_roles": {"MIDDLE": "Ahri", "BOTTOM": "Jinx", "UTILITY": "Soraka"},
        "lane_meta": [_meta("Ornn", "TOP", 51.0, 1), _meta("Quinn", "TOP", 51.0, 2)],
        "champion_traits": tmap,
        "team_comp_needs": {
            "picked_count": 3,
            "tank_count": 0,
            "engage_count": 0,
            "needs_engage": True,
            "needs_cc": True,
            "hard_cc_count": 0,
        },
        "enemy_comp_threats": {},
    }
    early = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates({**base_ctx, "allies_remaining_to_pick": 1})}
    last_p = {x["name"]: x for x in StatisticalFallbackProvider.score_pick_candidates({**base_ctx, "allies_remaining_to_pick": 0})}
    # On last pick, Ornn gains 1.28x on frontline+engage+CC while Quinn gains 0 (and takes -3.5 0-engage risk)
    gap_early = early["Ornn"]["score"] - early["Quinn"]["score"]
    gap_last = last_p["Ornn"]["score"] - last_p["Quinn"]["score"]
    assert gap_last >= gap_early + 10.0

    # Moderate AP skew in MID is softened (-9 vs -14) when Bot is still unpicked and >=2 allies remain
    mod_ap_base = {
        "role": "MIDDLE",
        "ally_champions": ["Evelynn"],
        "enemy_champions": ["Garen"],
        "lane_meta": [_meta("Syndra", "MIDDLE", 51.0, 1)],
        "champion_traits": tmap,
        "team_comp_needs": {
            "picked_count": 2,
            "ad_count": 0,
            "ap_count": 2,
            "pure_ad_count": 0,
            "pure_ap_count": 2,
            "ap_carry_weight": 2.0,
            "needed_damage_type": "AD",
            "damage_skew_severity": "moderate",
        },
        "enemy_comp_threats": {},
    }
    bot_open = StatisticalFallbackProvider.score_pick_candidates(
        {**mod_ap_base, "ally_roles": {"JUNGLE": "Evelynn"}, "allies_remaining_to_pick": 3}
    )[0]["score"]
    bot_locked_other = StatisticalFallbackProvider.score_pick_candidates(
        {**mod_ap_base, "ally_roles": {"JUNGLE": "Evelynn", "BOTTOM": "Seraphine"}, "allies_remaining_to_pick": 0}
    )[0]["score"]
    assert round(bot_open - bot_locked_other, 1) == 5.0


# ---------------------------------------------------------------------------
# 5. Ban Upgrades: OTP Discount, Ally Shield Dedup, Red B1, Flex, Delta Hydration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_challenger_ban_upgrades_and_delta_hydration() -> None:
    dd = DataDragonService()
    tmap = _traits_map(dd)

    # Low-presence OTP discount + Red-side B1 FIRST_PICK_DENY + Multi-role FLEX_THREAT
    ban_ctx = {
        "role": "MIDDLE",
        "my_side": "red",
        "ally_champions": ["Jinx"],
        "enemy_champions": [],
        "ally_hover_weaknesses": {
            "Jinx": [{"opponent": "Draven", "win_rate": 45.0, "delta": -4.5}],
        },
        "all_roles_meta": {
            "BOTTOM": [
                {
                    **_meta("Draven", "BOTTOM", 51.5, 3, 7.0, 12.0),
                    # Duplicate edge on all_roles_meta must be deduped against ally_hover_weaknesses!
                    "strong_against": [{"opponent": "Jinx", "win_rate": 55.0, "delta": 4.5, "games": 1000}],
                }
            ]
        },
        "lane_meta": [
            _meta("Mainstream", "MIDDLE", 52.0, 2, pr=8.5, br=14.0, tier=2),
            _meta("OtpCheeser", "MIDDLE", 52.0, 2, pr=1.2, br=2.0, tier=2),
            _meta("Karma", "MIDDLE", 51.0, 8, pr=6.0, br=5.0, tier=2),
            _meta("Syndra", "MIDDLE", 53.0, 1, pr=9.0, br=20.0, tier=1),
        ],
        "champion_traits": tmap,
        "team_comp_needs": {},
    }
    ban_scored = {item["stat"]["champion_name"]: item for item in StatisticalFallbackProvider.score_ban_candidates(ban_ctx)}
    assert ban_scored["Mainstream"]["score"] >= ban_scored["OtpCheeser"]["score"] + 10.0
    assert "FIRST_PICK_DENY" in ban_scored["Syndra"]["fit_tags"]
    assert "FLEX_THREAT" in ban_scored["Karma"]["fit_tags"]
    # Deduped Draven ally shield: exactly 1 Jinx entry and capped/single 4.5 * 5.2 = 23.4 boost (not 46.8)
    assert len(ban_scored["Draven"]["ally_threats"]) == 1
    assert ban_scored["Draven"]["ally_shield_bonus"] == pytest.approx(23.4, abs=0.2)

    # Full pipeline Ban matchup_delta hydration when mocked LLM leaves matchup_delta=0.0
    class _ZeroBanMockLlm(LLMProvider):
        provider_id = "gemini_api"
        display_name = "Zero Ban Mock"

        async def check_availability(self) -> tuple[bool, str]:
            return (True, "ready")

        async def generate_recommendations(
            self, system_instruction: str, user_prompt: str, context: dict[str, Any]
        ) -> LLMCallResult:
            return LLMCallResult(
                payload=DraftRecommendationPayload(
                    turn_type="ban",
                    strategic_summary="Protect your Jinx hover.",
                    team_comp_gap="Early ban phase.",
                    recommendations=[
                        ChampionRecommendation(
                            rank=1, champion_name="Draven", tag="Team Counter Ban", confidence_score=91,
                            meta_win_rate=51.5, matchup_delta=0.0, rationale="Counters ally Jinx.",
                            counter_notes=["Beats Jinx"], synergy_notes=["Protects Jinx"], tradeoff="Leaves Zed open.",
                        ),
                        ChampionRecommendation(
                            rank=2, champion_name="Syndra", tag="First-Pick Power Ban", confidence_score=87,
                            meta_win_rate=53.0, matchup_delta=0.0, rationale="Denies B1 blind.",
                            counter_notes=["High WR"], synergy_notes=["Protects squad"], tradeoff="Leaves Ahri open.",
                        ),
                        ChampionRecommendation(
                            rank=3, champion_name="Karma", tag="Flex Threat Ban", confidence_score=83,
                            meta_win_rate=51.0, matchup_delta=0.0, rationale="Flex threat.",
                            counter_notes=["3-role flex"], synergy_notes=["Protects draft"], tradeoff="Leaves Orianna open.",
                        ),
                    ],
                ),
                provider_id="gemini_api",
                model_used="mock",
                usage=TokenUsage(),
            )

    dd2, opgg2, agent2 = _offline_agent(
        extra_providers=[_ZeroBanMockLlm()],
        provider_order=["gemini_api", "statistical_fallback"],
    )
    mid_meta = [
        ChampionMetaStats(champion_name="Syndra", role="MIDDLE", tier=1, win_rate=53.0, win_rate_rank=1, pick_rate=9.0, ban_rate=20.0),
        ChampionMetaStats(champion_name="Karma", role="MIDDLE", tier=2, win_rate=51.0, win_rate_rank=8, pick_rate=6.0, ban_rate=5.0),
        ChampionMetaStats(champion_name="Orianna", role="MIDDLE", tier=2, win_rate=50.5, win_rate_rank=10, pick_rate=5.0, ban_rate=3.0),
    ]
    bot_meta = [
        ChampionMetaStats(
            champion_name="Draven",
            role="BOTTOM",
            tier=1,
            win_rate=51.5,
            win_rate_rank=3,
            pick_rate=7.0,
            ban_rate=12.0,
            strong_against=[MatchupEdge(opponent="Jinx", win_rate=55.0, delta=4.5, games=900)],
        ),
    ]
    jinx_analysis = ChampionMetaStats(
        champion_name="Jinx",
        role="BOTTOM",
        win_rate=51.0,
        weak_against=[MatchupEdge(opponent="Draven", win_rate=45.0, delta=-4.5, games=900)],
    )
    opgg2._mem_champ_analysis["jinx:BOTTOM:emerald_plus"] = (time.monotonic() + 300.0, jinx_analysis)

    async def _mock_all() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": mid_meta, "BOTTOM": bot_meta, "UTILITY": []}

    opgg2.get_all_roles_meta = _mock_all  # type: ignore[method-assign]
    profile = build_demo_player_profile(dd2, preferred_role="MIDDLE")
    draft = DraftState(
        source="lcu", lcu_connected=True, gameflow_phase="ChampSelect", game_mode="draft", phase="BAN_PICK",
        my_side="red", local_cell_id=2, local_role="MIDDLE", is_my_turn=True, turn_action_type="ban",
        enemies_remaining_to_pick=5,
        my_team=[
            _slot(0, "TOP", "", intent="Garen"),
            _slot(1, "JUNGLE", "", intent="Viego"),
            _slot(2, "MIDDLE", "", is_self=True),
            _slot(3, "BOTTOM", "", intent="Jinx"),
            _slot(4, "UTILITY", "", intent="Lulu"),
        ],
        their_team=[_slot(10 + i, r, "", team="Enemy") for i, r in enumerate(["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"])],
    )
    resp = await agent2.recommend(draft, profile, turn_override="ban")
    by_name = {r.champion_name: r for r in resp.recommendations}
    assert by_name["Draven"].matchup_delta == 4.5


# ---------------------------------------------------------------------------
# 6. Signal D Enemy Comp-Need & Yasuo Combo Inference
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_signal_d_enemy_comp_need_and_yasuo_knockup_inference() -> None:
    dd, opgg, agent = _offline_agent()
    profile = build_demo_player_profile(dd, preferred_role="JUNGLE")

    jgl_meta = [
        ChampionMetaStats(champion_name="Graves", role="JUNGLE", tier=1, win_rate=51.5, win_rate_rank=2, pick_rate=9.0),
        ChampionMetaStats(champion_name="Gragas", role="JUNGLE", tier=1, win_rate=51.6, win_rate_rank=1, pick_rate=7.5),
        ChampionMetaStats(champion_name="Lee Sin", role="JUNGLE", tier=2, win_rate=50.5, win_rate_rank=5, pick_rate=10.0),
    ]

    async def _mock_all() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": jgl_meta, "MIDDLE": [], "BOTTOM": [], "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all  # type: ignore[method-assign]

    # Enemy has 2 AD champs + Yasuo Mid (and no AP/frontline/knockup Jungler yet) -> Gragas predicted via Signal D!
    draft = DraftState(
        source="lcu", lcu_connected=True, gameflow_phase="ChampSelect", game_mode="draft", phase="BAN_PICK",
        my_side="blue", local_cell_id=1, local_role="JUNGLE", is_my_turn=True, turn_action_type="pick",
        enemies_remaining_to_pick=3,
        my_team=[_slot(0, "TOP", "Garen"), _slot(1, "JUNGLE", "", is_self=True), _slot(2, "MIDDLE"), _slot(3, "BOTTOM"), _slot(4, "UTILITY")],
        their_team=[
            _slot(10, "TOP", "Fiora", team="Enemy"),
            _slot(11, "JUNGLE", "", team="Enemy"),
            _slot(12, "MIDDLE", "Yasuo", team="Enemy"),
            _slot(13, "BOTTOM", "Caitlyn", team="Enemy"),
            _slot(14, "UTILITY", "", team="Enemy"),
        ],
    )
    prep = await agent._prepare_context(draft, profile, enrich_live_matchups=False)
    preds = prep["context"]["lane_matchup_read"]["predicted_lane_opponents"]
    assert any(p["champion"] == "Gragas" and p["signal"] == "comp_need" for p in preds), f"Expected Gragas Signal D prediction, got {preds}"


# ---------------------------------------------------------------------------
# 7. Stage 2 Anti-Trap Rank-1 Guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage2_antitrap_guard_promotes_clean_pick_over_trap() -> None:
    # Stubborn LLM puts Malphite (BLIND_RISK with 4 enemies remaining) at Rank 1 while Ornn (BLIND_SAFE) is Rank 2
    class _BlindTrapMockLlm(LLMProvider):
        provider_id = "gemini_api"
        display_name = "Trap Mock"

        async def check_availability(self) -> tuple[bool, str]:
            return (True, "ready")

        async def generate_recommendations(
            self, system_instruction: str, user_prompt: str, context: dict[str, Any]
        ) -> LLMCallResult:
            return LLMCallResult(
                payload=DraftRecommendationPayload(
                    turn_type="pick",
                    strategic_summary="Pick Malphite first.",
                    team_comp_gap="Need frontline.",
                    recommendations=[
                        ChampionRecommendation(
                            rank=1, champion_name="Malphite", tag="Armor Tank", confidence_score=91,
                            meta_win_rate=50.5, matchup_delta=0.0, rationale="Armor engage.",
                            counter_notes=["Strong engage"], synergy_notes=["Frontline"], tradeoff="Countered by Sylas.",
                        ),
                        ChampionRecommendation(
                            rank=2, champion_name="Gnar", tag="Blind-Safe Pick", confidence_score=85,
                            meta_win_rate=52.2, matchup_delta=0.0, rationale="Safe blind top.",
                            counter_notes=["Blind safe"], synergy_notes=["Teamfight engage"], tradeoff="Rage timing.",
                        ),
                        ChampionRecommendation(
                            rank=3, champion_name="Shen", tag="Global Frontline", confidence_score=83,
                            meta_win_rate=51.8, matchup_delta=0.0, rationale="Global ult.",
                            counter_notes=["Safe lane"], synergy_notes=["Peel"], tradeoff="Lower split DPS.",
                        ),
                    ],
                ),
                provider_id="gemini_api",
                model_used="mock",
                usage=TokenUsage(),
            )

    dd, opgg, agent = _offline_agent(
        extra_providers=[_BlindTrapMockLlm()],
        provider_order=["gemini_api", "statistical_fallback"],
    )
    top_meta = [
        ChampionMetaStats(champion_name="Gnar", role="TOP", tier=1, win_rate=52.2, win_rate_rank=1, pick_rate=7.0),
        ChampionMetaStats(champion_name="Shen", role="TOP", tier=1, win_rate=51.8, win_rate_rank=2, pick_rate=6.0),
        ChampionMetaStats(champion_name="Malphite", role="TOP", tier=2, win_rate=50.5, win_rate_rank=12, pick_rate=5.0),
    ]

    async def _mock_all() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": top_meta, "JUNGLE": [], "MIDDLE": [], "BOTTOM": [], "UTILITY": []}

    opgg.get_all_roles_meta = _mock_all  # type: ignore[method-assign]
    profile = build_demo_player_profile(dd, preferred_role="TOP")
    # Blind pick B1 Top (enemies_remaining=5, no enemy picks yet) -> Malphite has BLIND_RISK!
    draft = DraftState(
        source="lcu", lcu_connected=True, gameflow_phase="ChampSelect", game_mode="draft", phase="BAN_PICK",
        my_side="blue", local_cell_id=0, local_role="TOP", is_my_turn=True, turn_action_type="pick",
        enemies_remaining_to_pick=5,
        my_team=[_slot(0, "TOP", "", is_self=True), _slot(1, "JUNGLE"), _slot(2, "MIDDLE"), _slot(3, "BOTTOM"), _slot(4, "UTILITY")],
        their_team=[_slot(10 + i, r, "", team="Enemy") for i, r in enumerate(["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"])],
    )
    resp = await agent.recommend(draft, profile)
    assert resp.recommendations[0].champion_name == "Gnar"
    assert any("Guardrail: promoted" in n for n in resp.compliance_notes)


# ---------------------------------------------------------------------------
# 8. Token Budget Invariant & Warm Latency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_arch_last_melee_budget_and_warm_latency() -> None:
    dd, _, agent = _offline_agent()
    profile = build_demo_player_profile(dd, preferred_role="MIDDLE")
    schema_len = len(json.dumps(compact_llm_json_schema(), separators=(",", ":")))

    assert "COUNTERS, WIN RATE & COMP FIT OVER MASTERY" in DRAFT_SYSTEM_INSTRUCTION
    assert len(DRAFT_SYSTEM_INSTRUCTION) <= 850

    draft = DraftState(
        source="lcu", lcu_connected=True, gameflow_phase="ChampSelect", game_mode="draft", phase="BAN_PICK",
        my_side="red", local_cell_id=7, local_role="MIDDLE", is_my_turn=True, turn_action_type="pick",
        enemies_remaining_to_pick=0,
        my_team=[
            _slot(5, "TOP", "Malphite"),
            _slot(6, "JUNGLE", "Jarvan IV"),
            _slot(7, "MIDDLE", "", is_self=True),
            _slot(8, "BOTTOM", "Miss Fortune"),
            _slot(9, "UTILITY", "Leona"),
        ],
        their_team=[
            _slot(0, "TOP", "Darius", team="Enemy"),
            _slot(1, "JUNGLE", "Lee Sin", team="Enemy"),
            _slot(2, "MIDDLE", "Yasuo", team="Enemy"),
            _slot(3, "BOTTOM", "Nilah", team="Enemy"),
            _slot(4, "UTILITY", "Nautilus", team="Enemy"),
        ],
    )
    prep = await agent._prepare_context(draft, profile, enrich_live_matchups=False)
    prompt = agent._build_user_prompt(prep["context"], profile)
    prompt_obj = json.loads(prompt)
    assert prompt_obj["board"]["comp"]["last"] == 1
    assert "arch" in prompt_obj["board"]
    assert prompt_obj["board"]["melee"] == 5

    total = len(DRAFT_SYSTEM_INSTRUCTION) + schema_len + len(prompt)
    assert total < 4700, f"Prompt budget {total} exceeded 4700 chars"

    # Measure warm instant recommendation latency (< 40ms/call)
    await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    t0 = time.perf_counter()
    for _ in range(5):
        await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    avg_ms = ((time.perf_counter() - t0) / 5) * 1000.0
    assert avg_ms < 40.0, f"Warm recommend_non_llm took {avg_ms:.2f}ms/call"
