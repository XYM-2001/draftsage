"""AI Draft, ARAM & ARAM: Mayhem Advisor Agent combining Riot personal history, win-rate-first OP.GG MCP meta, enemy lane prediction, live counters/synergies, and Riot-compliant Mayhem augments."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Awaitable, Callable

from draftsage.compliance.policy import (
    MIN_RECOMMENDATION_CHOICES,
    validate_recommendation_bundle,
)
from draftsage.llm.providers.base import LLMCallResult
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    AramAugmentRecommendation,
    DraftRecommendationResponse,
    FailoverEvent,
)
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import (
    DraftState,
    champion_role_affinity,
    infer_team_role_assignments,
)
from draftsage.services.opgg_mcp import (
    AramAugmentInfo,
    ChampionMetaStats,
    OpggMcpClient,
    sort_meta_stats,
)
from draftsage.services.riot_api import PlayerProfile

logger = logging.getLogger(__name__)

PreliminaryCallback = Callable[[DraftRecommendationResponse], Awaitable[None]]

_ROLES = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")
_DUO_PARTNER_ROLE: dict[str, str] = {
    "BOTTOM": "UTILITY",
    "UTILITY": "BOTTOM",
    "MIDDLE": "JUNGLE",
    "JUNGLE": "MIDDLE",
    "TOP": "JUNGLE",
}

DRAFT_SYSTEM_INSTRUCTION = """You are DraftSage, a Riot-compliant LoL Ban/Pick analyst.
RULES:
1. Return 3 distinct, diverse options (never 1) with an explicit `tradeoff` each. Never recommend banned/picked champs.
2. PRIORITY — COUNTERS, WIN RATE & COMP FIT OVER MASTERY:
   - #1 COMP BALANCE (HARD): Use `board.comp` & candidate `d`/`t`. NEVER stack 4+ AP or 4+ AD when viable balancing picks exist (`need` critical -> pick AD/MIXED vs 3+ AP; AP/MIXED vs 3+ AD). Fix 0 tank/engage, dive (avoid immobile 0-peel ADC), multi-tank (`anti_tank`), poke, waveclear.
   - #2 MATCHUPS & META: Direct/guessed `lane` counters + enemy `threats` + OP.GG `wr`/`rk` (over tier) + duo/team synergy.
   - #3 (tie-breaker): Mastery/recent form; freely pick 0-mastery comp fixes/counters.
3. Ground advice in exact stats across all allies, enemies & bans.
4. Riot compliance: no teammate IDs, MMR/ELO, augment WRs, or dodge advice.
5. SPEED/BREVITY (STRICT): `strategic_summary` <=14 words, `team_comp_gap` <=12 words, `rationale` <=15 words, `tradeoff` <=10 words, <=1 short phrase each in `synergy_notes`/`counter_notes`."""

ARAM_SYSTEM_INSTRUCTION = """You are DraftSage, a Riot-compliant ARAM & ARAM: Mayhem analyst.
RULES:
1. Return 3 distinct options strictly from `cur` + `bench` (advise KEEP vs SWAP FROM BENCH) with a `tradeoff` each. Never pick teammates' held champs.
2. PRIORITY: #1 5v5 ARAM comp (avoid 4+ AP/AD if pool has balance; fix 0 tank/engage, enchanter+carry, waveclear) -> #2 OP.GG ARAM `wr`/`rk` (over tier) -> #2B (Mayhem) high-tier `augs` -> #3 mastery tie-breaker.
3. Riot compliance: NEVER mention "augment win rate", MMR/ELO, teammate IDs, or dodging.
4. SPEED/BREVITY (STRICT): `strategic_summary` <=14 words, `team_comp_gap` <=12 words, `rationale` <=15 words, `tradeoff` <=10 words, <=1 short phrase per notes list."""


def _infer_team_role_assignments(
    slots: list[Any],
    all_roles_meta: dict[str, list[ChampionMetaStats]],
    ddragon: DataDragonService,
    include_unpicked: bool = False,
) -> dict[str, dict[str, Any]]:
    """Infer optimal 1-to-1 role assignments using picks, hovers, AND per-player bans.

    Handles live LCU sessions where enemy `assignedPosition` is blank, solving the
    joint 5-slot assignment across TOP/JUNGLE/MIDDLE/BOTTOM/UTILITY.
    """
    full = infer_team_role_assignments(slots, ddragon, all_roles_meta)
    if include_unpicked:
        return full
    return {role: info for role, info in full.items() if info.get("champion")}


class DraftAdvisorAgent:
    """Orchestrates Riot personal data + win-rate-first OP.GG MCP meta + configurable LLMRouter."""

    def __init__(
        self,
        ddragon: DataDragonService,
        opgg: OpggMcpClient,
        router: LLMRouter,
    ) -> None:
        self.ddragon = ddragon
        self.opgg = opgg
        self.router = router
        self._fallback_engine = StatisticalFallbackProvider()

    async def _prepare_aram_context(
        self,
        draft: DraftState,
        profile: PlayerProfile,
        enrich_live_matchups: bool = True,
    ) -> dict[str, Any]:
        """Build complete ARAM or ARAM: Mayhem context from current roll, bench pool, allies, and OP.GG."""
        is_mayhem = draft.game_mode == "aram_mayhem"
        mode_label = "ARAM: Mayhem" if is_mayhem else "ARAM"

        self_slot = next((s for s in draft.my_team if s.is_self), None)
        current_champ = (
            (self_slot.champion_name or self_slot.intent_champion_name) if self_slot else ""
        )
        allies_locked = [
            s.champion_name for s in draft.my_team if not s.is_self and s.champion_name
        ]
        allies_hovered = [
            s.intent_champion_name
            for s in draft.my_team
            if not s.is_self and not s.champion_name and s.intent_champion_name
        ]
        ally_champs = list(dict.fromkeys([*allies_locked, *allies_hovered]))
        bench_champs = list(
            dict.fromkeys([b.champion_name for b in draft.bench_champions if b.champion_name])
        )

        # Teammates' held champions are unavailable; your own current roll + bench ARE available!
        unavailable = {a for a in allies_locked}
        unavailable_low = {u.lower() for u in unavailable}

        pool_status_map: dict[str, str] = {}
        pool_ordered: list[str] = []
        if current_champ and current_champ.lower() not in unavailable_low:
            pool_status_map[current_champ.lower()] = "current"
            pool_ordered.append(current_champ)
        for bname in bench_champs:
            low = bname.lower()
            if low in unavailable_low or low in pool_status_map:
                continue
            pool_status_map[low] = "bench"
            pool_ordered.append(bname)

        # Collect tuples for live OP.GG ARAM stats (+ Mayhem augments) concurrent fetch
        extra_tuples: list[tuple[str, int, list[str], str]] = []
        for cname in pool_ordered:
            info = self.ddragon.get_by_name(cname)
            extra_tuples.append(
                (
                    info.name if info else cname,
                    info.champion_id if info else 0,
                    list(info.traits) if info else [],
                    info.damage_type if info else "",
                )
            )

        aram_meta_all = await self.opgg.get_aram_meta(
            mayhem=is_mayhem,
            extra_champions=extra_tuples,
            fetch_live=enrich_live_matchups,
        )
        aram_lookup = {m.champion_name.lower(): m for m in aram_meta_all}
        opgg_source = next(
            (
                m.data_source
                for m in aram_meta_all
                if m.champion_name.lower() in pool_status_map and m.data_source in {"opgg_mcp", "opgg_cached"}
            ),
            aram_meta_all[0].data_source if aram_meta_all else "offline_meta_snapshot",
        )

        # Build candidate pool: strictly your current roll + bench when >= 3 options exist;
        # pad with top unpicked Howling Abyss trade/reroll targets only if fewer than 3 exist yet.
        candidate_stats: list[ChampionMetaStats] = []
        seen_cands: set[str] = set()
        for cname in pool_ordered:
            low = cname.lower()
            seen_cands.add(low)
            if low in aram_lookup:
                candidate_stats.append(aram_lookup[low])
            else:
                info = self.ddragon.get_by_name(cname)
                candidate_stats.append(
                    ChampionMetaStats(
                        champion_name=info.name if info else cname,
                        role="ARAM",
                        tier=3,
                        win_rate=50.0,
                        pick_rate=3.0,
                        ban_rate=0.0,
                        data_source=opgg_source,
                    )
                )

        if len(candidate_stats) < MIN_RECOMMENDATION_CHOICES:
            for m in aram_meta_all:
                low = m.champion_name.lower()
                if low in seen_cands or low in unavailable_low:
                    continue
                pool_status_map[low] = "trade_target"
                candidate_stats.append(m)
                seen_cands.add(low)
                if len(candidate_stats) >= max(5, MIN_RECOMMENDATION_CHOICES):
                    break

        full_lane_meta = sort_meta_stats(
            candidate_stats,
            ranking_priority=self.opgg.ranking_priority,
            min_pick_rate=0.0,
        )

        trait_map: dict[str, dict[str, Any]] = {}
        for cname in {m.champion_name for m in full_lane_meta} | set(ally_champs):
            info = self.ddragon.get_by_name(cname)
            if info:
                trait_map[cname.lower()] = {
                    "damage_type": info.damage_type,
                    "traits": list(info.traits),
                    "roles": list(info.roles),
                }

        # Recompute allied comp excluding self so we know what the OTHER 4 allies actually need
        ally_only_slots = [s for s in draft.my_team if not s.is_self]
        from draftsage.services.lcu_watcher import compute_team_comp

        allies_comp = compute_team_comp(ally_only_slots, self.ddragon, is_enemy=False)

        augment_lookup: dict[str, list[AramAugmentInfo]] = {
            m.champion_name.lower(): list(m.top_augments)
            for m in full_lane_meta
            if m.top_augments
        }

        context: dict[str, Any] = {
            "game_mode": draft.game_mode,
            "mode_label": mode_label,
            "turn_type": "pick",
            "role": "ARAM",
            "my_side": draft.my_side,
            "current_champion": current_champ,
            "bench_champions": bench_champs,
            "pool_status_map": pool_status_map,
            "opgg_ranking_priority": self.opgg.ranking_priority,
            "opgg_min_pick_rate": 0.0,
            "ally_champions": ally_champs,
            "allies_locked": allies_locked,
            "allies_hovered": allies_hovered,
            "ally_board_slots": [
                {
                    "label": s.display_label,
                    "role": "ARAM",
                    "champion": s.champion_name or s.intent_champion_name,
                    "status": "locked" if s.champion_name else "hovered",
                    "damage_type": (self.ddragon.get_by_name(s.champion_name or s.intent_champion_name).damage_type)
                    if self.ddragon.get_by_name(s.champion_name or s.intent_champion_name)
                    else "UNKNOWN",
                    "traits": list(self.ddragon.get_by_name(s.champion_name or s.intent_champion_name).traits)
                    if self.ddragon.get_by_name(s.champion_name or s.intent_champion_name)
                    else [],
                }
                for s in ally_only_slots
                if (s.champion_name or s.intent_champion_name)
            ],
            "enemy_champions": [],
            "enemy_board_slots": [],
            "banned_champions": [],
            "unavailable_champions": sorted(unavailable),
            "comfort_pool": profile.comfort_pool,
            "masteries": [m.model_dump(mode="json") for m in profile.masteries],
            "recent_champions": [c.model_dump(mode="json") for c in profile.recent_champions],
            "lane_meta": [m.model_dump(mode="json") for m in full_lane_meta],
            "all_roles_meta": {"ARAM": [m.model_dump(mode="json") for m in full_lane_meta]},
            "enemy_board_weaknesses": {},
            "enemy_board_strengths": {},
            "predicted_enemy_weaknesses": {},
            "predicted_enemy_strengths": {},
            "ally_board_synergies": {},
            "lane_matchup_read": {
                "game_mode": draft.game_mode,
                "mode_label": mode_label,
                "current_champion": current_champ,
                "bench_count": len(bench_champs),
                "bench_champions": bench_champs,
                "ally_comp_gap": allies_comp.gap_summary,
            },
            "team_comp_needs": allies_comp.model_dump(mode="json"),
            "enemy_comp_threats": draft.enemy_comp.model_dump(mode="json"),
            "team_comp_gap": allies_comp.gap_summary,
            "champion_traits": trait_map,
        }

        return {
            "game_mode": draft.game_mode,
            "role": "ARAM",
            "turn_type": "pick",
            "opgg_source": opgg_source,
            "full_lane_meta": full_lane_meta,
            "unavailable": unavailable,
            "evaluated_count": len(full_lane_meta),
            "allies_locked": allies_locked,
            "allies_hovered": allies_hovered,
            "ally_champs": ally_champs,
            "enemy_champs": [],
            "banned_champs": [],
            "bench_champs": bench_champs,
            "pool_status_map": pool_status_map,
            "augment_lookup": augment_lookup,
            "lane_matchup_read": context["lane_matchup_read"],
            "system_instruction": ARAM_SYSTEM_INSTRUCTION,
            "context": context,
        }

    async def _prepare_context(
        self,
        draft: DraftState,
        profile: PlayerProfile,
        turn_override: str | None = None,
        enrich_live_matchups: bool = True,
    ) -> dict[str, Any]:
        if draft.game_mode in {"aram", "aram_mayhem"}:
            return await self._prepare_aram_context(
                draft, profile, enrich_live_matchups=enrich_live_matchups
            )

        role = (draft.local_role or profile.primary_role or "MIDDLE").upper()
        if role not in _ROLES:
            role = "MIDDLE"
        turn_type = turn_override or draft.turn_action_type or "pick"
        if turn_type not in {"ban", "pick"}:
            turn_type = "pick"

        # 1. Gather OP.GG meta across ALL 5 roles (win-rate-first, zero tier truncation; pre-warmed in cache)
        all_roles_meta = await self.opgg.get_all_roles_meta()
        role_meta_raw = list(all_roles_meta.get(role, []))
        opgg_source = role_meta_raw[0].data_source if role_meta_raw else "offline_meta_snapshot"

        # 2. Build the COMPLETE candidate universe:
        #    ALL OP.GG role champions + ALL user Riot masteries/recent picks + ALL Data Dragon role picks
        candidate_map: dict[str, ChampionMetaStats] = {
            m.champion_name.lower(): m.model_copy() for m in role_meta_raw
        }

        cross_role_lookup: dict[str, ChampionMetaStats] = {}
        for r_stats in all_roles_meta.values():
            for entry in r_stats:
                key = entry.champion_name.lower()
                if key not in cross_role_lookup or entry.pick_rate > cross_role_lookup[key].pick_rate:
                    cross_role_lookup[key] = entry

        user_champ_names = {m.champion_name for m in profile.masteries} | {
            c.champion_name for c in profile.recent_champions
        }
        for cname in user_champ_names:
            low = cname.lower()
            if low in candidate_map:
                continue
            info = self.ddragon.get_by_name(cname)
            played_in_role = any(
                c.champion_name.lower() == low and c.primary_role.upper() == role
                for c in profile.recent_champions
            )
            eligible = (info is not None and (not info.roles or role in info.roles)) or played_in_role
            if not eligible:
                continue
            if low in cross_role_lookup:
                candidate_map[low] = cross_role_lookup[low].model_copy(update={"role": role})
            else:
                candidate_map[low] = ChampionMetaStats(
                    champion_name=info.name if info else cname,
                    role=role,
                    tier=3,
                    win_rate=50.0,
                    pick_rate=1.5,
                    ban_rate=1.0,
                    data_source=opgg_source,
                )

        for info in self.ddragon.list_by_role(role):
            low = info.name.lower()
            if low not in candidate_map:
                if low in cross_role_lookup:
                    candidate_map[low] = cross_role_lookup[low].model_copy(update={"role": role})
                else:
                    candidate_map[low] = ChampionMetaStats(
                        champion_name=info.name,
                        role=role,
                        tier=3,
                        win_rate=50.0,
                        pick_rate=1.5,
                        ban_rate=1.0,
                        data_source=opgg_source,
                    )

        full_lane_meta = sort_meta_stats(
            list(candidate_map.values()),
            ranking_priority=self.opgg.ranking_priority,
            min_pick_rate=self.opgg.min_pick_rate,
        )

        # 3. Collect ALL 10 board slots (allies locked + hovered, enemies locked + hovered, all bans)
        allies_locked = [
            s.champion_name for s in draft.my_team if not s.is_self and s.champion_name
        ]
        allies_hovered = [
            s.intent_champion_name
            for s in draft.my_team
            if not s.is_self and not s.champion_name and s.intent_champion_name
        ]
        ally_champs = list(dict.fromkeys([*allies_locked, *allies_hovered]))

        enemies_locked = [s.champion_name for s in draft.their_team if s.champion_name]
        enemies_hovered = [
            s.intent_champion_name
            for s in draft.their_team
            if not s.champion_name and s.intent_champion_name
        ]
        enemy_champs = list(dict.fromkeys([*enemies_locked, *enemies_hovered]))

        banned_champs = list(
            dict.fromkeys(
                [b.champion_name for b in (*draft.my_bans, *draft.their_bans) if b.champion_name]
            )
        )
        unavailable = set(banned_champs) | {
            s.champion_name for s in (*draft.my_team, *draft.their_team) if s.champion_name
        }
        unavailable_low = {u.lower() for u in unavailable}

        # 4. Optimal Joint 5-Slot Role Inference for BOTH teams using picks, hovers, AND per-player bans!
        # (Critical for live LCU where enemy assignedPosition is blank: e.g., an enemy banning Darius is likely TOP!)
        enemy_slot_inferences = _infer_team_role_assignments(
            draft.their_team, all_roles_meta, self.ddragon, include_unpicked=True
        )
        enemy_role_assignments = {
            r: v for r, v in enemy_slot_inferences.items() if v.get("champion")
        }
        ally_non_self_slots = [s for s in draft.my_team if not s.is_self]
        ally_role_assignments = _infer_team_role_assignments(
            ally_non_self_slots, all_roles_meta, self.ddragon, include_unpicked=False
        )

        partner_role = _DUO_PARTNER_ROLE.get(role, "")
        is_bot_duo = role in {"BOTTOM", "UTILITY"}
        ally_lane_partner_entry = ally_role_assignments.get(partner_role) if partner_role else None
        ally_lane_partner = ally_lane_partner_entry["champion"] if ally_lane_partner_entry else ""
        enemy_lane_partner_entry = enemy_role_assignments.get(partner_role) if partner_role else None
        enemy_lane_partner = enemy_lane_partner_entry["champion"] if enemy_lane_partner_entry else ""

        # 5. Identify direct enemy lane opponent OR intelligently GUESS their most likely pick in your lane!
        direct_enemy_entry = enemy_role_assignments.get(role)
        inferred_role_slot = enemy_slot_inferences.get(role)
        predicted_lane_opponents: list[dict[str, Any]] = []
        enemy_lane_opponent = ""
        enemy_lane_status = "none"
        enemy_lane_reason = ""
        enemy_lane_ban_clue: dict[str, Any] = {}

        if direct_enemy_entry:
            enemy_lane_opponent = direct_enemy_entry["champion"]
            src = str(direct_enemy_entry.get("source", "") or "")
            enemy_lane_status = "revealed_assigned" if src == "assigned" else "revealed_inferred"
            banned_by_opp = str(direct_enemy_entry.get("banned_champion", "") or "")
            if src == "inferred_pick_and_ban" and banned_by_opp:
                enemy_lane_reason = (
                    f"Enemy locked {enemy_lane_opponent} (inferred {role} via pick + {banned_by_opp} ban)"
                )
            elif enemy_lane_status == "revealed_inferred":
                enemy_lane_reason = f"Enemy locked {enemy_lane_opponent} (inferred {role} lane opponent)"
            else:
                enemy_lane_reason = f"Enemy locked {enemy_lane_opponent} in {role}"
            if banned_by_opp:
                enemy_lane_ban_clue = {
                    "slot_label": direct_enemy_entry.get("display_label", ""),
                    "banned_champion": banned_by_opp,
                    "inferred_role": role,
                    "reason": direct_enemy_entry.get("reason", ""),
                }
        else:
            # Enemy has NOT picked your lane yet — combine:
            #   Signal A: Enemy duo partner synergy (BOT <-> SUP when enemy partner is revealed)
            #   Signal B: Enemy laner's own ban counter-clue (e.g., enemy TOP banned Malphite -> likely wants Jax/Fiora/Jayce!)
            #   Signal C: Top unbanned meta pick-rate & win-rate threats
            role_valid_names = {m.champion_name.lower(): m for m in full_lane_meta}
            min_pred_pr = max(self.opgg.min_pick_rate, 1.5)

            # Determine if our inferred enemy lane slot banned a champion belonging to our role
            enemy_lane_ban = ""
            enemy_lane_ban_per_slot = False
            if (
                inferred_role_slot
                and not inferred_role_slot.get("champion")
                and inferred_role_slot.get("banned_champion")
                and float(inferred_role_slot.get("ban_role_affinity", 0.0) or 0.0) >= 0.35
            ):
                enemy_lane_ban = str(inferred_role_slot["banned_champion"])
                enemy_lane_ban_per_slot = True
                enemy_lane_ban_clue = {
                    "slot_label": inferred_role_slot.get("display_label", ""),
                    "banned_champion": enemy_lane_ban,
                    "inferred_role": role,
                    "reason": inferred_role_slot.get("reason", f"Banned {enemy_lane_ban} ({role})"),
                }
            elif not any(s.banned_champion_name for s in draft.their_team) and draft.their_bans:
                # Flat-ban fallback ONLY when LCU session lacked per-cell ban actions
                opgg_pr_ban: dict[str, dict[str, float]] = {}
                for r_name, r_stats in all_roles_meta.items():
                    for st in r_stats:
                        opgg_pr_ban.setdefault(st.champion_name.lower(), {})[r_name.upper()] = float(st.pick_rate)
                best_flat_ban = ""
                best_flat_aff = 0.0
                for b_entry in draft.their_bans:
                    if not b_entry.champion_name:
                        continue
                    aff, _ = champion_role_affinity(b_entry.champion_name, role, self.ddragon, opgg_pr_ban)
                    if aff >= 0.75 and aff > best_flat_aff:
                        best_flat_aff = aff
                        best_flat_ban = b_entry.champion_name
                if best_flat_ban:
                    enemy_lane_ban = best_flat_ban
                    enemy_lane_ban_clue = {
                        "slot_label": f"Enemy {role}",
                        "banned_champion": enemy_lane_ban,
                        "inferred_role": role,
                        "reason": f"Enemy team banned {role} staple {enemy_lane_ban}",
                    }

            # Pre-fetch uncached Signal A (enemy duo partner) + Signal B (enemy lane ban) IN PARALLEL (<=0.65s!)
            partner_syns: list[Any] = (
                self.opgg.get_cached_champion_synergies(enemy_lane_partner, partner_role, role) or []
                if (is_bot_duo and enemy_lane_partner)
                else []
            )
            ban_meta: ChampionMetaStats | None = (
                self.opgg.get_cached_champion_analysis(enemy_lane_ban, role)
                if enemy_lane_ban
                else None
            )
            if enrich_live_matchups:
                pre_coros: list[Awaitable[tuple[str, Any]]] = []
                if is_bot_duo and enemy_lane_partner and not partner_syns:
                    async def _fetch_partner_syns() -> tuple[str, Any]:
                        return ("partner", await self.opgg.get_champion_synergies(enemy_lane_partner, partner_role, role))

                    pre_coros.append(_fetch_partner_syns())
                if enemy_lane_ban and ban_meta is None:
                    async def _fetch_ban_meta() -> tuple[str, Any]:
                        return ("ban", await self.opgg.get_champion_analysis(enemy_lane_ban, role))

                    pre_coros.append(_fetch_ban_meta())
                if pre_coros:
                    try:
                        pre_results = await asyncio.wait_for(
                            asyncio.gather(*pre_coros, return_exceptions=True),
                            timeout=0.65,
                        )
                        for item in pre_results:
                            if not isinstance(item, tuple):
                                continue
                            if item[0] == "partner" and isinstance(item[1], list):
                                partner_syns = item[1]
                            elif item[0] == "ban" and isinstance(item[1], ChampionMetaStats):
                                ban_meta = item[1]
                    except asyncio.TimeoutError:
                        pass

            # Signal A: Duo synergy candidates (BOT <-> SUP)
            duo_scores: dict[str, tuple[float, str, float, float, str]] = {}
            if is_bot_duo and enemy_lane_partner:
                if not partner_syns:
                    p_meta = cross_role_lookup.get(enemy_lane_partner.lower())
                    if p_meta:
                        partner_syns = list(p_meta.synergies)

                for rank_i, syn in enumerate(partner_syns[:10]):
                    cand_low = syn.ally.lower()
                    if cand_low in unavailable_low or cand_low in duo_scores:
                        continue
                    cm = role_valid_names.get(cand_low)
                    if cm is not None:
                        if cm.pick_rate < min_pred_pr:
                            continue
                        pred_name = cm.champion_name
                        pred_wr = cm.win_rate
                        pred_pr = cm.pick_rate
                    else:
                        d_info = self.ddragon.get_by_name(syn.ally)
                        if not d_info or (d_info.roles and role not in d_info.roles):
                            continue
                        if syn.win_rate < 49.0:
                            continue
                        pred_name = d_info.name
                        pred_wr = syn.win_rate
                        pred_pr = 4.0
                    duo_pts = 42.0 + max(0.0, float(syn.win_rate) - 49.0) * 2.5 - rank_i * 1.5
                    duo_scores[cand_low] = (
                        duo_pts,
                        pred_name,
                        pred_wr,
                        pred_pr,
                        f"High-synergy {role} pairing with enemy {enemy_lane_partner} ({syn.win_rate:.1f}% duo WR)",
                    )

            # Signal B: Ban-counter clue — players ban champions that counter the pick they want!
            ban_clue_scores: dict[str, tuple[float, str, float, float, str]] = {}
            if enemy_lane_ban:
                if not ban_meta:
                    ban_meta = cross_role_lookup.get(enemy_lane_ban.lower())

                ban_victim_severity: dict[str, float] = {}
                if ban_meta and ban_meta.strong_against:
                    for edge in ban_meta.strong_against[:10]:
                        v_low = edge.opponent.lower()
                        if v_low in unavailable_low:
                            continue
                        sev = max(1.0, abs(float(edge.delta or (edge.win_rate - 50.0))))
                        ban_victim_severity[v_low] = max(ban_victim_severity.get(v_low, 0.0), sev)

                # Reverse lookup from lane meta: champions whose weak_against lists enemy_lane_ban
                ban_low = enemy_lane_ban.lower()
                for m in full_lane_meta:
                    m_low = m.champion_name.lower()
                    if m_low in unavailable_low or m.pick_rate < min_pred_pr:
                        continue
                    for w_edge in m.weak_against:
                        if w_edge.opponent.lower() == ban_low:
                            sev = max(1.0, abs(float(w_edge.delta or (50.0 - w_edge.win_rate))))
                            ban_victim_severity[m_low] = max(ban_victim_severity.get(m_low, 0.0), sev)
                            break

                ban_base = 30.0 if enemy_lane_ban_per_slot else 18.0
                for v_low, sev in ban_victim_severity.items():
                    cm = role_valid_names.get(v_low)
                    if cm is None or cm.pick_rate < min_pred_pr:
                        continue
                    # Blend counter severity with mainstream pick rate so we favor realistic lane picks
                    ban_pts = ban_base + min(sev, 6.0) * 2.8 + min(cm.pick_rate, 18.0) * 0.65 + max(0.0, cm.win_rate - 49.0) * 0.8
                    ban_clue_scores[v_low] = (
                        ban_pts,
                        cm.champion_name,
                        cm.win_rate,
                        cm.pick_rate,
                        f"Enemy {role} banned {enemy_lane_ban} (counters {cm.champion_name} · {cm.pick_rate:.1f}% PR)",
                    )

            # Merge Signal A (duo synergy) + Signal B (ban counter clue) so dual-confirmed picks rank #1!
            merged_candidates: list[tuple[float, dict[str, Any]]] = []
            for cand_low in set(duo_scores.keys()) | set(ban_clue_scores.keys()):
                d_entry = duo_scores.get(cand_low)
                b_entry = ban_clue_scores.get(cand_low)
                if d_entry and b_entry:
                    total_pts = d_entry[0] + b_entry[0] + 10.0
                    _, pred_name, pred_wr, pred_pr, _ = d_entry
                    reason = (
                        f"Pairs with enemy {enemy_lane_partner} + enemy {role} banned {enemy_lane_ban} "
                        f"(counters {pred_name})"
                    )
                    signal = "duo+ban"
                elif d_entry:
                    total_pts, pred_name, pred_wr, pred_pr, reason = d_entry
                    signal = "duo"
                else:
                    assert b_entry is not None
                    total_pts, pred_name, pred_wr, pred_pr, reason = b_entry
                    signal = "ban"
                merged_candidates.append(
                    (
                        total_pts,
                        {
                            "champion": pred_name,
                            "role": role,
                            "win_rate": pred_wr,
                            "pick_rate": pred_pr,
                            "signal": signal,
                            "reason": reason,
                        },
                    )
                )

            merged_candidates.sort(key=lambda pair: (pair[0], pair[1]["pick_rate"]), reverse=True)
            for _, entry in merged_candidates[:3]:
                predicted_lane_opponents.append(entry)

            # Signal C: Fill remaining slots (up to 3) with top unbanned meta threats in your lane
            seen_pred = {p["champion"].lower() for p in predicted_lane_opponents}
            meta_threats = sorted(
                [
                    m
                    for m in full_lane_meta
                    if m.champion_name.lower() not in unavailable_low
                    and m.champion_name.lower() not in seen_pred
                    and m.pick_rate >= min_pred_pr
                ],
                key=lambda m: (m.pick_rate * 0.7 + max(0.0, m.win_rate - 48.0) * 1.4, m.win_rate),
                reverse=True,
            )
            for m in meta_threats:
                if len(predicted_lane_opponents) >= 3:
                    break
                predicted_lane_opponents.append(
                    {
                        "champion": m.champion_name,
                        "role": role,
                        "win_rate": m.win_rate,
                        "pick_rate": m.pick_rate,
                        "signal": "meta",
                        "reason": f"Top unbanned {role} meta threat ({m.pick_rate:.1f}% PR · {m.win_rate:.1f}% WR)",
                    }
                )

            if predicted_lane_opponents:
                enemy_lane_opponent = predicted_lane_opponents[0]["champion"]
                enemy_lane_status = "predicted"
                enemy_lane_reason = predicted_lane_opponents[0]["reason"]

        # 6. Dynamic Live OP.GG Counter & Duo-Synergy Enrichment (0ms cache seed + parallel live fetch!)
        enemy_board_weaknesses: dict[str, list[dict[str, Any]]] = {}
        enemy_board_strengths: dict[str, list[dict[str, Any]]] = {}
        predicted_enemy_weaknesses: dict[str, list[dict[str, Any]]] = {}
        predicted_enemy_strengths: dict[str, list[dict[str, Any]]] = {}
        ally_board_synergies: dict[str, list[dict[str, Any]]] = {}

        # Seed from 0ms cached live OP.GG data & lane snapshots first so Stage 1 non-LLM push is instant!
        enemy_role_by_name = {
            info_dict["champion"].lower(): r_key
            for r_key, info_dict in enemy_role_assignments.items()
        }
        for enemy_name in enemy_champs:
            erole = enemy_role_by_name.get(enemy_name.lower(), role)
            cached_live = self.opgg.get_cached_champion_analysis(enemy_name, erole)
            e_meta = cached_live or cross_role_lookup.get(enemy_name.lower())
            if e_meta:
                if e_meta.weak_against:
                    enemy_board_weaknesses[enemy_name] = [
                        w.model_dump(mode="json") for w in e_meta.weak_against[:10]
                    ]
                if e_meta.strong_against:
                    enemy_board_strengths[enemy_name] = [
                        s.model_dump(mode="json") for s in e_meta.strong_against[:10]
                    ]

        for pred in predicted_lane_opponents:
            pname = pred["champion"]
            cached_live = self.opgg.get_cached_champion_analysis(pname, role)
            p_meta = cached_live or cross_role_lookup.get(pname.lower())
            if p_meta:
                if p_meta.weak_against:
                    predicted_enemy_weaknesses[pname] = [
                        w.model_dump(mode="json") for w in p_meta.weak_against[:10]
                    ]
                if p_meta.strong_against:
                    predicted_enemy_strengths[pname] = [
                        s.model_dump(mode="json") for s in p_meta.strong_against[:10]
                    ]

        ally_role_by_name = {
            info_dict["champion"].lower(): r_key
            for r_key, info_dict in ally_role_assignments.items()
        }
        for ally_name in ally_champs:
            arole = ally_role_by_name.get(ally_name.lower(), "")
            cached_syns = (
                self.opgg.get_cached_champion_synergies(ally_name, arole, role)
                if arole and arole != role
                else None
            )
            merged_map: dict[str, dict[str, Any]] = {}
            a_meta = cross_role_lookup.get(ally_name.lower())
            if a_meta and a_meta.synergies:
                for edge in a_meta.synergies[:10]:
                    merged_map[edge.ally.lower()] = edge.model_dump(mode="json")
            if cached_syns:
                for edge in cached_syns[:16]:
                    merged_map[edge.ally.lower()] = edge.model_dump(mode="json")
            if merged_map:
                ally_board_synergies[ally_name] = sorted(
                    merged_map.values(),
                    key=lambda x: (float(x.get("win_rate", 50.0)), float(x.get("synergy_delta", 0.0))),
                    reverse=True,
                )[:16]

        # Live OP.GG MCP parallel enrichment for revealed/guessed lane opponents + ally Support/allies!
        if enrich_live_matchups:
            fetch_coros: list[Awaitable[tuple[str, str, Any]]] = []

            async def _fetch_enemy_counters(kind: str, cname: str, erole: str) -> tuple[str, str, Any]:
                res = await self.opgg.get_champion_analysis(cname, erole)
                return (kind, cname, res)

            async def _fetch_ally_syn(cname: str, arole: str) -> tuple[str, str, Any]:
                res = await self.opgg.get_champion_synergies(cname, arole, role)
                return ("ally_syn", cname, res)

            # Enrich direct enemy lane opponent + enemy partner + up to 2 other revealed enemies
            enemy_targets: list[tuple[str, str]] = []
            if direct_enemy_entry:
                enemy_targets.append((direct_enemy_entry["champion"], role))
            if is_bot_duo and enemy_lane_partner and enemy_lane_partner != enemy_lane_opponent:
                enemy_targets.append((enemy_lane_partner, partner_role))
            for r_key, info_dict in enemy_role_assignments.items():
                cname = info_dict["champion"]
                if not any(cname.lower() == existing.lower() for existing, _ in enemy_targets):
                    enemy_targets.append((cname, r_key))
                if len(enemy_targets) >= 4:
                    break
            for cname, erole in enemy_targets:
                if self.opgg.get_cached_champion_analysis(cname, erole) is None:
                    fetch_coros.append(_fetch_enemy_counters("enemy", cname, erole))

            # Enrich top 2 predicted (guessed) enemy lane opponents if enemy hasn't revealed our lane yet
            if not direct_enemy_entry:
                for pred in predicted_lane_opponents[:2]:
                    if self.opgg.get_cached_champion_analysis(pred["champion"], role) is None:
                        fetch_coros.append(_fetch_enemy_counters("predicted", pred["champion"], role))

            # Enrich ally duo partner FIRST (e.g. your Support -> Bot!) + other revealed/hovered allies
            ally_targets: list[tuple[str, str]] = []
            if ally_lane_partner:
                ally_targets.append((ally_lane_partner, partner_role))
            for r_key, info_dict in ally_role_assignments.items():
                cname = info_dict["champion"]
                if r_key != role and not any(cname.lower() == existing.lower() for existing, _ in ally_targets):
                    ally_targets.append((cname, r_key))
                if len(ally_targets) >= 4:
                    break
            for cname, arole in ally_targets:
                if self.opgg.get_cached_champion_synergies(cname, arole, role) is None:
                    fetch_coros.append(_fetch_ally_syn(cname, arole))

            if fetch_coros:
                try:
                    results = await asyncio.wait_for(
                        asyncio.gather(*fetch_coros, return_exceptions=True),
                        timeout=0.85,
                    )
                    for item in results:
                        if not isinstance(item, tuple):
                            continue
                        kind, cname, data = item
                        if kind == "enemy" and isinstance(data, ChampionMetaStats):
                            if data.weak_against:
                                enemy_board_weaknesses[cname] = [
                                    w.model_dump(mode="json") for w in data.weak_against[:10]
                                ]
                            if data.strong_against:
                                enemy_board_strengths[cname] = [
                                    s.model_dump(mode="json") for s in data.strong_against[:10]
                                ]
                        elif kind == "predicted" and isinstance(data, ChampionMetaStats):
                            if data.weak_against:
                                predicted_enemy_weaknesses[cname] = [
                                    w.model_dump(mode="json") for w in data.weak_against[:10]
                                ]
                            if data.strong_against:
                                predicted_enemy_strengths[cname] = [
                                    s.model_dump(mode="json") for s in data.strong_against[:10]
                                ]
                        elif kind == "ally_syn" and isinstance(data, list) and data:
                            existing = {
                                e["ally"].lower(): e for e in ally_board_synergies.get(cname, [])
                            }
                            for edge in data:
                                existing[edge.ally.lower()] = edge.model_dump(mode="json")
                            merged_syn = sorted(
                                existing.values(),
                                key=lambda x: (float(x.get("win_rate", 50.0)), float(x.get("synergy_delta", 0.0))),
                                reverse=True,
                            )
                            ally_board_synergies[cname] = merged_syn[:16]
                except asyncio.TimeoutError:
                    logger.debug("Live OP.GG counter/synergy enrichment hit 0.85s cap; using cached/baseline edges.")

        trait_map: dict[str, dict[str, Any]] = {}
        all_relevant_names = (
            {m.champion_name for m in full_lane_meta}
            | set(ally_champs)
            | set(enemy_champs)
            | {p["champion"] for p in predicted_lane_opponents}
        )
        for cname in all_relevant_names:
            info = self.ddragon.get_by_name(cname)
            if info:
                trait_map[cname.lower()] = {
                    "damage_type": info.damage_type,
                    "traits": list(info.traits),
                    "roles": list(info.roles),
                }

        # Map inferred roles back onto slot descriptions so LLM sees inferred enemy roles cleanly
        enemy_inferred_by_champ = {
            v["champion"].lower(): r for r, v in enemy_role_assignments.items()
        }
        ally_inferred_by_champ = {
            v["champion"].lower(): r for r, v in ally_role_assignments.items()
        }

        def _describe_slots(slots: list[Any], inferred_map: dict[str, str]) -> list[dict[str, Any]]:
            out = []
            for s in slots:
                cname = s.champion_name or s.intent_champion_name
                if not cname:
                    continue
                info = self.ddragon.get_by_name(cname)
                resolved_role = s.assigned_role or inferred_map.get(cname.lower(), "FLEX")
                out.append(
                    {
                        "label": s.display_label,
                        "role": resolved_role,
                        "champion": cname,
                        "status": "locked" if s.champion_name else "hovered",
                        "damage_type": info.damage_type if info else "UNKNOWN",
                        "traits": list(info.traits) if info else [],
                    }
                )
            return out

        available_candidates = [
            m for m in full_lane_meta if m.champion_name.lower() not in unavailable_low
        ]

        all_cross_role_available = {
            m.champion_name.lower()
            for stats in all_roles_meta.values()
            for m in stats
            if m.champion_name.lower() not in unavailable_low
        } | {m.champion_name.lower() for m in available_candidates}

        evaluated_count = (
            len(all_cross_role_available) if turn_type == "ban" else len(available_candidates)
        )

        lane_matchup_read: dict[str, Any] = {
            "game_mode": "draft",
            "my_role": role,
            "partner_role": partner_role,
            "is_bot_duo": is_bot_duo,
            "ally_lane_partner": ally_lane_partner,
            "enemy_lane_partner": enemy_lane_partner,
            "enemy_lane_opponent": enemy_lane_opponent,
            "enemy_lane_status": enemy_lane_status,
            "enemy_lane_reason": enemy_lane_reason,
            "enemy_lane_ban_clue": enemy_lane_ban_clue,
            "predicted_lane_opponents": predicted_lane_opponents,
            "enemy_role_assignments": {
                r: v["champion"] for r, v in enemy_role_assignments.items()
            },
            "enemy_slot_inferences": {
                str(v["cell_id"]): {
                    "role": r,
                    "champion": v.get("champion", ""),
                    "banned_champion": v.get("banned_champion", ""),
                    "source": v.get("source", ""),
                    "reason": v.get("reason", ""),
                }
                for r, v in enemy_slot_inferences.items()
            },
        }

        from draftsage.services.lcu_watcher import compute_team_comp

        # Compute allied comp strictly over OTHER 4 allies so the player's own hover never masks a 3-AP/3-AD skew!
        allies_comp = compute_team_comp(ally_non_self_slots, self.ddragon, is_enemy=False)
        enemies_comp = compute_team_comp(draft.their_team, self.ddragon, is_enemy=True)

        context: dict[str, Any] = {
            "game_mode": "draft",
            "turn_type": turn_type,
            "role": role,
            "my_side": draft.my_side,
            "opgg_ranking_priority": self.opgg.ranking_priority,
            "opgg_min_pick_rate": self.opgg.min_pick_rate,
            "ally_champions": ally_champs,
            "allies_locked": allies_locked,
            "allies_hovered": allies_hovered,
            "ally_board_slots": _describe_slots(ally_non_self_slots, ally_inferred_by_champ),
            "enemy_champions": enemy_champs,
            "enemy_board_slots": _describe_slots(draft.their_team, enemy_inferred_by_champ),
            "banned_champions": banned_champs,
            "unavailable_champions": sorted(unavailable),
            "comfort_pool": profile.comfort_pool,
            "masteries": [m.model_dump() for m in profile.masteries],
            "recent_champions": [c.model_dump() for c in profile.recent_champions],
            "lane_meta": [m.model_dump() for m in full_lane_meta],
            "all_roles_meta": (
                {
                    r: [m.model_dump() for m in stats]
                    for r, stats in all_roles_meta.items()
                }
                if turn_type == "ban" or len(available_candidates) < 6
                else {}
            ),
            "enemy_board_weaknesses": enemy_board_weaknesses,
            "enemy_board_strengths": enemy_board_strengths,
            "predicted_enemy_weaknesses": predicted_enemy_weaknesses,
            "predicted_enemy_strengths": predicted_enemy_strengths,
            "ally_board_synergies": ally_board_synergies,
            "lane_matchup_read": lane_matchup_read,
            "team_comp_needs": allies_comp.model_dump(),
            "enemy_comp_threats": enemies_comp.model_dump(),
            "team_comp_gap": (
                f"{allies_comp.gap_summary} {enemies_comp.gap_summary}".strip()
            ),
            "champion_traits": trait_map,
        }

        return {
            "game_mode": "draft",
            "role": role,
            "turn_type": turn_type,
            "opgg_source": opgg_source,
            "full_lane_meta": full_lane_meta,
            "unavailable": unavailable,
            "evaluated_count": evaluated_count,
            "allies_locked": allies_locked,
            "allies_hovered": allies_hovered,
            "ally_champs": ally_champs,
            "enemy_champs": enemy_champs,
            "banned_champs": banned_champs,
            "bench_champs": [],
            "pool_status_map": {},
            "augment_lookup": {},
            "lane_matchup_read": lane_matchup_read,
            "system_instruction": DRAFT_SYSTEM_INSTRUCTION,
            "context": context,
        }

    async def _finalize_response(
        self,
        llm_result: LLMCallResult,
        failovers: list[FailoverEvent],
        prep: dict[str, Any],
        draft: DraftState,
        profile: PlayerProfile,
        user_prompt: str,
        t0: float,
        auto_pushed: bool,
        is_preliminary: bool = False,
        provider_override: str | None = None,
    ) -> DraftRecommendationResponse:
        game_mode: str = prep.get("game_mode", "draft")
        role: str = prep["role"]
        turn_type: str = prep["turn_type"]
        opgg_source: str = prep["opgg_source"]
        full_lane_meta: list[ChampionMetaStats] = prep["full_lane_meta"]
        unavailable: set[str] = prep["unavailable"]
        evaluated_count: int = prep["evaluated_count"]
        allies_locked: list[str] = prep["allies_locked"]
        allies_hovered: list[str] = prep["allies_hovered"]
        ally_champs: list[str] = prep["ally_champs"]
        enemy_champs: list[str] = prep["enemy_champs"]
        banned_champs: list[str] = prep["banned_champs"]
        bench_champs: list[str] = prep.get("bench_champs", [])
        pool_status_map: dict[str, str] = prep.get("pool_status_map", {})
        augment_lookup: dict[str, list[AramAugmentInfo]] = prep.get("augment_lookup", {})
        lane_matchup_read: dict[str, Any] = prep.get("lane_matchup_read", {})
        system_instruction: str = prep.get("system_instruction", DRAFT_SYSTEM_INSTRUCTION)
        context: dict[str, Any] = prep["context"]

        payload = llm_result.payload.model_copy(deep=True)
        payload.turn_type = turn_type  # type: ignore[assignment]

        # Enforce Riot Compliance validation (no banned/picked champs, >= 3 diverse options, no augment WR)
        violations = validate_recommendation_bundle(
            recommendations=[r.model_dump() for r in payload.recommendations],
            unavailable_champion_names=unavailable,
            narrative_text=f"{payload.strategic_summary} {payload.team_comp_gap}",
        )
        # In ARAM / Mayhem, ensure LLM recommendations stick strictly to the available pool when >= 3 exist
        if game_mode in {"aram", "aram_mayhem"} and len(pool_status_map) >= MIN_RECOMMENDATION_CHOICES:
            pool_allowed = set(pool_status_map.keys())
            if any(r.champion_name.lower() not in pool_allowed for r in payload.recommendations):
                violations.append("ARAM recommendation included a champion outside your current/bench pool.")

        compliance_notes: list[str] = []
        if violations:
            logger.warning("LLM output failed compliance post-check (%s); sanitizing via statistical engine.", violations)
            compliance_notes.append("Filtered & re-verified options to enforce Riot decision-diversity and draft legality.")
            fallback = await self._fallback_engine.generate_recommendations(
                system_instruction, user_prompt, context
            )
            allowed_pool = set(pool_status_map.keys()) if (game_mode in {"aram", "aram_mayhem"} and pool_status_map) else None
            unavailable_low_set = {u.lower() for u in unavailable}
            clean_recs = []
            seen: set[str] = set()
            for r in payload.recommendations:
                cname = (r.champion_name or "").strip()
                low = cname.lower()
                if not cname or low in unavailable_low_set or low in seen:
                    continue
                if allowed_pool is not None and low not in allowed_pool:
                    continue
                # Drop individual recs whose text violates forbidden Riot policy patterns
                rec_violations = validate_recommendation_bundle(
                    recommendations=[r.model_dump(), {"champion_name": "__pad1__"}, {"champion_name": "__pad2__"}],
                    unavailable_champion_names=set(),
                    narrative_text="",
                )
                if rec_violations:
                    continue
                clean_recs.append(r)
                seen.add(low)
            for fb_rec in fallback.payload.recommendations:
                if len(clean_recs) >= 4:
                    break
                if fb_rec.champion_name.lower() not in seen:
                    clean_recs.append(fb_rec)
                    seen.add(fb_rec.champion_name.lower())
            for i, rec in enumerate(clean_recs[:5], start=1):
                rec.rank = i
            payload.recommendations = clean_recs[:5]

            # If the LLM narrative itself contained prohibited policy text, replace it with the compliant engine summary
            narrative_violations = validate_recommendation_bundle(
                recommendations=[{"champion_name": "__p1__"}, {"champion_name": "__p2__"}, {"champion_name": "__p3__"}],
                unavailable_champion_names=set(),
                narrative_text=f"{payload.strategic_summary} {payload.team_comp_gap}",
            )
            if narrative_violations:
                payload.strategic_summary = fallback.payload.strategic_summary
                payload.team_comp_gap = fallback.payload.team_comp_gap

        # Critical Team-Comp Sanity Guard (Draft Pick turns):
        # Prevent a remote LLM from ignoring critical 3+ AP or 3+ AD team skews and stacking a 4th same-damage pick.
        if game_mode == "draft" and turn_type == "pick" and not is_preliminary:
            comp_needs = context.get("team_comp_needs") or {}
            needed_dmg = str(comp_needs.get("needed_damage_type", "") or "")
            skew_sev = str(comp_needs.get("damage_skew_severity", "") or "")
            pure_ap_cnt = int(comp_needs.get("pure_ap_count", comp_needs.get("ap_count", 0)) or 0)
            pure_ad_cnt = int(comp_needs.get("pure_ad_count", comp_needs.get("ad_count", 0)) or 0)
            unavailable_low_chk = {u.lower() for u in unavailable}

            def _dmg_of(cname: str) -> str:
                d_info = self.ddragon.get_by_name(cname)
                return d_info.damage_type if d_info else ""

            bad_dmg_type = ""
            if needed_dmg == "AD" and (skew_sev == "critical" or pure_ap_cnt >= 3):
                avail_good = [
                    m for m in full_lane_meta
                    if m.champion_name.lower() not in unavailable_low_chk
                    and _dmg_of(m.champion_name) in {"AD", "MIXED"}
                ]
                if len(avail_good) >= 3 and any(_dmg_of(r.champion_name) == "AP" for r in payload.recommendations):
                    bad_dmg_type = "AP"
            elif needed_dmg == "AP" and (skew_sev == "critical" or pure_ad_cnt >= 3) and role in {"MIDDLE", "JUNGLE", "TOP"}:
                avail_good = [
                    m for m in full_lane_meta
                    if m.champion_name.lower() not in unavailable_low_chk
                    and _dmg_of(m.champion_name) in {"AP", "MIXED"}
                ]
                if len(avail_good) >= 3 and any(_dmg_of(r.champion_name) == "AD" for r in payload.recommendations):
                    bad_dmg_type = "AD"

            if bad_dmg_type:
                logger.info(
                    "LLM recommended %s pick(s) despite critical %s damage need; enforcing team-comp balance.",
                    bad_dmg_type,
                    needed_dmg,
                )
                comp_fb = await self._fallback_engine.generate_recommendations(
                    system_instruction, user_prompt, context
                )
                kept = [r for r in payload.recommendations if _dmg_of(r.champion_name) != bad_dmg_type]
                seen_names = {r.champion_name.lower() for r in kept}
                for fb_rec in comp_fb.payload.recommendations:
                    if len(kept) >= 4:
                        break
                    if fb_rec.champion_name.lower() not in seen_names and _dmg_of(fb_rec.champion_name) != bad_dmg_type:
                        kept.append(fb_rec)
                        seen_names.add(fb_rec.champion_name.lower())
                if len(kept) >= MIN_RECOMMENDATION_CHOICES:
                    for i, rec in enumerate(kept[:4], start=1):
                        rec.rank = i
                    payload.recommendations = kept[:4]
                    compliance_notes.append(
                        f"Enforced {needed_dmg} team-comp balance to avoid stacking 4+ {bad_dmg_type} champions."
                    )

        # Enrich recommendations with Data Dragon portraits, verified OP.GG stats, pool status & Mayhem augments
        recent_lookup = {c.champion_name.lower(): c for c in profile.recent_champions}
        mastery_lookup = {m.champion_name.lower(): m for m in profile.masteries}
        meta_lookup = {m.champion_name.lower(): m for m in full_lane_meta}
        enemy_set_low = {e.lower() for e in enemy_champs}
        pred_enemies_low = {
            str(p.get("champion", "")).lower()
            for p in lane_matchup_read.get("predicted_lane_opponents", [])
            if isinstance(p, dict) and p.get("champion")
        }
        all_target_enemies_low = enemy_set_low | pred_enemies_low
        enemy_weak_delta_by_champ: dict[str, list[float]] = {}
        for weak_map in (
            context.get("enemy_board_weaknesses", {}),
            context.get("predicted_enemy_weaknesses", {}),
        ):
            for edges in weak_map.values():
                for edge in edges:
                    opp = str(edge.get("opponent", "")).lower()
                    if opp:
                        raw_d = float(edge.get("delta", 0.0) or 0.0)
                        # Enemy's weak_against delta is negative from the enemy's perspective -> positive counter edge for us
                        adv = abs(raw_d) if raw_d != 0.0 else max(0.0, 50.0 - float(edge.get("win_rate", 50.0)))
                        if adv > 0.0:
                            enemy_weak_delta_by_champ.setdefault(opp, []).append(adv)

        for rec in payload.recommendations:
            info = self.ddragon.get_by_name(rec.champion_name)
            if info:
                rec.champion_name = info.name
                rec.champion_key = info.key
                rec.icon_url = info.icon_url
            low = rec.champion_name.lower()
            if low in pool_status_map and not rec.pool_status:
                rec.pool_status = pool_status_map[low]
            if low in recent_lookup and rec.personal_games == 0:
                rc = recent_lookup[low]
                rec.personal_win_rate = rc.win_rate
                rec.personal_games = rc.games
            if low in mastery_lookup and rec.mastery_points == 0:
                rec.mastery_points = mastery_lookup[low].mastery_points
            if low in meta_lookup:
                ms = meta_lookup[low]
                if rec.meta_win_rate == 50.0:
                    rec.meta_win_rate = ms.win_rate
                if rec.win_rate_rank == 0:
                    rec.win_rate_rank = ms.win_rate_rank
                if rec.opgg_tier == 0:
                    rec.opgg_tier = ms.tier
                if rec.matchup_delta == 0.0 and game_mode == "draft" and all_target_enemies_low:
                    deltas: list[float] = list(enemy_weak_delta_by_champ.get(low, []))
                    for edge in ms.strong_against:
                        if edge.opponent.lower() in all_target_enemies_low:
                            deltas.append(float(edge.delta or (edge.win_rate - 50.0)))
                    for edge in ms.weak_against:
                        if edge.opponent.lower() in all_target_enemies_low:
                            deltas.append(float(edge.delta or (edge.win_rate - 50.0)))
                    if deltas:
                        rec.matchup_delta = round(sum(deltas) / len(deltas), 1)
            if game_mode == "aram_mayhem" and not rec.recommended_augments:
                augs = augment_lookup.get(low, [])
                rec.recommended_augments = [
                    AramAugmentRecommendation(
                        id=a.id,
                        name=a.name,
                        tier=a.tier,
                        grade=a.grade,
                        description=a.description,
                    )
                    for a in augs[:4]
                ]

        final_violations = validate_recommendation_bundle(
            recommendations=[r.model_dump() for r in payload.recommendations],
            unavailable_champion_names=unavailable,
            narrative_text=f"{payload.strategic_summary} {payload.team_comp_gap}",
        )
        if not final_violations:
            if game_mode in {"aram", "aram_mayhem"}:
                mode_str = "ARAM: Mayhem (tier/synergy augments only)" if game_mode == "aram_mayhem" else "ARAM"
                compliance_notes.append(
                    f"Verified {mode_str}: {len(payload.recommendations)} diverse choices (>= {MIN_RECOMMENDATION_CHOICES}), "
                    f"bench pool & all {len(ally_champs)} allies evaluated, lobby anonymized."
                )
            else:
                compliance_notes.append(
                    f"Verified: {len(payload.recommendations)} diverse choices (>= {MIN_RECOMMENDATION_CHOICES}), "
                    f"all {len(ally_champs) + len(enemy_champs)} board picks evaluated, lobby anonymized."
                )

        latency_ms = int((time.perf_counter() - t0) * 1000)
        board_considered: dict[str, list[str]] = {
            "allies_locked": allies_locked,
            "allies_hovered": allies_hovered,
            "enemies_revealed": enemy_champs,
            "bans": banned_champs,
        }
        if bench_champs:
            board_considered["bench"] = bench_champs

        return DraftRecommendationResponse(
            turn_type=payload.turn_type,
            strategic_summary=payload.strategic_summary,
            team_comp_gap=payload.team_comp_gap,
            recommendations=payload.recommendations,
            role=role,
            game_mode=game_mode,
            provider_used=provider_override or llm_result.provider_id,
            model_used=llm_result.model_used,
            usage=llm_result.usage,
            failover_events=failovers,
            data_sources={
                "riot_profile": profile.data_source,
                "opgg_stats": opgg_source,
                "ddragon_patch": self.ddragon.patch,
                "draft_source": draft.source,
                "game_mode": game_mode,
            },
            opgg_ranking_priority=self.opgg.ranking_priority,
            evaluated_candidates_count=evaluated_count,
            board_picks_considered=board_considered,
            lane_matchup_read=lane_matchup_read,
            compliance_verified=len(final_violations) == 0,
            compliance_notes=compliance_notes,
            latency_ms=latency_ms,
            auto_pushed=auto_pushed,
            is_preliminary=is_preliminary,
        )

    def has_remote_llm_enabled(self) -> bool:
        for pid in self.router.config.llm.provider_order:
            pcfg = self.router.config.llm.providers.get(pid)
            if pcfg and pcfg.enabled and pid != "statistical_fallback":
                return True
        return False

    async def prewarm_draft_matchups(self, draft: DraftState) -> None:
        """Silently pre-warm OP.GG counters & duo synergies while waiting in Champ Select.

        Runs in the background with ZERO recommendations pushed and ZERO LLM tokens spent,
        so when the player's Ban or Pick turn actually starts, Stage 1 and Stage 2 both
        have 0ms OP.GG lookup latency.
        """
        if draft.game_mode != "draft":
            return
        role = (draft.local_role or "MIDDLE").upper()
        if role not in {"TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"}:
            role = "MIDDLE"

        try:
            all_roles_meta = await self.opgg.get_all_roles_meta()
        except Exception:
            return

        enemy_inferences = infer_team_role_assignments(draft.their_team, self.ddragon, all_roles_meta)
        ally_non_self_slots = [s for s in draft.my_team if not s.is_self]
        ally_inferences = infer_team_role_assignments(ally_non_self_slots, self.ddragon, all_roles_meta)

        is_bot_duo = role in {"BOTTOM", "UTILITY"}
        partner_role = "UTILITY" if role == "BOTTOM" else ("BOTTOM" if role == "UTILITY" else "")

        coros: list[Awaitable[Any]] = []
        seen_analysis: set[tuple[str, str]] = set()
        seen_syn: set[tuple[str, str, str]] = set()

        def _queue_analysis(cname: str, erole: str) -> None:
            if not cname or not erole:
                return
            key = (cname.lower(), erole.upper())
            if key in seen_analysis or len(seen_analysis) >= 5:
                return
            seen_analysis.add(key)
            if self.opgg.get_cached_champion_analysis(cname, erole) is None:
                coros.append(self.opgg.get_champion_analysis(cname, erole))

        def _queue_syn(cname: str, arole: str, target_role: str) -> None:
            if not cname or not arole or not target_role or arole.upper() == target_role.upper():
                return
            key = (cname.lower(), arole.upper(), target_role.upper())
            if key in seen_syn or len(seen_syn) >= 4:
                return
            seen_syn.add(key)
            if self.opgg.get_cached_champion_synergies(cname, arole, target_role) is None:
                coros.append(self.opgg.get_champion_synergies(cname, arole, target_role))

        # 1. Revealed enemy lane opponent + enemy partner + up to 3 other revealed enemies
        direct_enemy = enemy_inferences.get(role)
        if direct_enemy and direct_enemy.get("champion"):
            _queue_analysis(str(direct_enemy["champion"]), role)
        elif direct_enemy and direct_enemy.get("banned_champion"):
            # Pre-warm enemy lane ban-counter clue BEFORE our turn begins!
            _queue_analysis(str(direct_enemy["banned_champion"]), role)

        if is_bot_duo and partner_role:
            enemy_partner = enemy_inferences.get(partner_role)
            if enemy_partner and enemy_partner.get("champion"):
                ep_name = str(enemy_partner["champion"])
                _queue_analysis(ep_name, partner_role)
                _queue_syn(ep_name, partner_role, role)

        for r_key, info_dict in enemy_inferences.items():
            cname = str(info_dict.get("champion", "") or "")
            if cname:
                _queue_analysis(cname, r_key)

        # 2. Ally duo partner FIRST + revealed/hovered allies
        if is_bot_duo and partner_role:
            ally_partner = ally_inferences.get(partner_role)
            if ally_partner and ally_partner.get("champion"):
                _queue_syn(str(ally_partner["champion"]), partner_role, role)
        for r_key, info_dict in ally_inferences.items():
            cname = str(info_dict.get("champion", "") or "")
            if cname and r_key != role:
                _queue_syn(cname, r_key, role)

        if not coros:
            return
        try:
            await asyncio.wait_for(asyncio.gather(*coros, return_exceptions=True), timeout=1.2)
        except asyncio.TimeoutError:
            pass

    async def sanitize_live_unavailable(
        self,
        rec: DraftRecommendationResponse,
        live_draft: DraftState,
        profile: PlayerProfile,
    ) -> DraftRecommendationResponse:
        """Re-check finished background AI recommendations against live bans/locks in <10ms.

        Because we avoid canceling an in-flight ban LLM when teammates lock simultaneous bans,
        this guard ensures a champion banned 1 second ago is swapped out cleanly while keeping
        all remaining AI recommendations intact.
        """
        if live_draft.game_mode != "draft":
            return rec

        live_unavailable: set[str] = set()
        for b in (*live_draft.my_bans, *live_draft.their_bans):
            if b.champion_name:
                live_unavailable.add(b.champion_name.lower())
        for s in (*live_draft.my_team, *live_draft.their_team):
            if s.champion_name:
                live_unavailable.add(s.champion_name.lower())

        if not live_unavailable:
            return rec

        if not any(r.champion_name.lower() in live_unavailable for r in rec.recommendations):
            return rec

        updated = rec.model_copy(deep=True)
        kept = [r for r in updated.recommendations if r.champion_name.lower() not in live_unavailable]
        seen = {r.champion_name.lower() for r in kept}

        # Backfill only the dropped slot(s) from the cached instant engine (<10ms)
        if len(kept) < max(MIN_RECOMMENDATION_CHOICES, len(rec.recommendations)):
            fallback_resp = await self.recommend_non_llm(
                draft=live_draft,
                profile=profile,
                turn_override=rec.turn_type,
                auto_pushed=rec.auto_pushed,
                refining_with_ai=True,
            )
            target_len = min(4, max(MIN_RECOMMENDATION_CHOICES, len(rec.recommendations)))
            for fb_item in fallback_resp.recommendations:
                if len(kept) >= target_len:
                    break
                low = fb_item.champion_name.lower()
                if low not in seen and low not in live_unavailable:
                    kept.append(fb_item)
                    seen.add(low)

        for idx, item in enumerate(kept[:5], start=1):
            item.rank = idx
        updated.recommendations = kept[:5]
        updated.board_picks_considered["bans"] = sorted(
            {b.champion_name for b in (*live_draft.my_bans, *live_draft.their_bans) if b.champion_name}
        )
        updated.compliance_notes.append(
            "Updated live after simultaneous ban/pick so all options remain 100% available."
        )
        return updated

    async def recommend_non_llm(
        self,
        draft: DraftState,
        profile: PlayerProfile,
        turn_override: str | None = None,
        auto_pushed: bool = False,
        refining_with_ai: bool = False,
    ) -> DraftRecommendationResponse:
        """Compute an instant (0-token) non-LLM recommendation using ALL draft/ARAM & OP.GG info.

        When `refining_with_ai=True` (Stage 1 of two-stage push), uses 0ms cached OP.GG meta,
        counters, duo synergies & augments so the instant recommendation lands in <30ms while
        Stage 2 enriches fresh live OP.GG matchups and runs the LLM in the background.
        """
        t0 = time.perf_counter()
        prep = await self._prepare_context(
            draft,
            profile,
            turn_override=turn_override,
            enrich_live_matchups=not refining_with_ai,
        )
        instant_result = await self._fallback_engine.generate_recommendations(
            prep["system_instruction"], "", prep["context"]
        )
        return await self._finalize_response(
            llm_result=instant_result,
            failovers=[],
            prep=prep,
            draft=draft,
            profile=profile,
            user_prompt="",
            t0=t0,
            auto_pushed=auto_pushed,
            is_preliminary=refining_with_ai,
            provider_override="instant_opgg_engine",
        )

    async def recommend_instant(
        self,
        draft: DraftState,
        profile: PlayerProfile,
        turn_override: str | None = None,
        auto_pushed: bool = False,
    ) -> DraftRecommendationResponse:
        """Alias for `recommend_non_llm(..., refining_with_ai=False)`."""
        return await self.recommend_non_llm(
            draft=draft,
            profile=profile,
            turn_override=turn_override,
            auto_pushed=auto_pushed,
            refining_with_ai=False,
        )

    async def recommend_with_llm(
        self,
        draft: DraftState,
        profile: PlayerProfile,
        turn_override: str | None = None,
        auto_pushed: bool = False,
    ) -> DraftRecommendationResponse:
        """Run the configured LLM provider chain in the background with ALL draft/ARAM information."""
        t0 = time.perf_counter()
        prep = await self._prepare_context(
            draft, profile, turn_override=turn_override, enrich_live_matchups=True
        )
        context = prep["context"]
        user_prompt = self._build_user_prompt(context, profile)

        llm_result, failovers = await self.router.route_recommendation(
            system_instruction=prep["system_instruction"],
            user_prompt=user_prompt,
            context=context,
        )

        return await self._finalize_response(
            llm_result=llm_result,
            failovers=failovers,
            prep=prep,
            draft=draft,
            profile=profile,
            user_prompt=user_prompt,
            t0=t0,
            auto_pushed=auto_pushed,
            is_preliminary=False,
        )

    async def recommend(
        self,
        draft: DraftState,
        profile: PlayerProfile,
        turn_override: str | None = None,
        auto_pushed: bool = False,
        on_preliminary: PreliminaryCallback | None = None,
    ) -> DraftRecommendationResponse:
        """Generate Riot-compliant Ban, Pick, ARAM, or ARAM: Mayhem recommendations."""
        t0 = time.perf_counter()
        prep = await self._prepare_context(
            draft, profile, turn_override=turn_override, enrich_live_matchups=True
        )
        context = prep["context"]

        if on_preliminary is not None and self.has_remote_llm_enabled():
            instant_result = await self._fallback_engine.generate_recommendations(
                prep["system_instruction"], "", context
            )
            prelim_resp = await self._finalize_response(
                llm_result=instant_result,
                failovers=[],
                prep=prep,
                draft=draft,
                profile=profile,
                user_prompt="",
                t0=t0,
                auto_pushed=auto_pushed,
                is_preliminary=True,
                provider_override="instant_opgg_engine",
            )
            try:
                await on_preliminary(prelim_resp)
            except Exception as exc:
                logger.debug("Preliminary recommendation callback failed: %s", exc)

        user_prompt = self._build_user_prompt(context, profile)
        llm_result, failovers = await self.router.route_recommendation(
            system_instruction=prep["system_instruction"],
            user_prompt=user_prompt,
            context=context,
        )

        return await self._finalize_response(
            llm_result=llm_result,
            failovers=failovers,
            prep=prep,
            draft=draft,
            profile=profile,
            user_prompt=user_prompt,
            t0=t0,
            auto_pushed=auto_pushed,
            is_preliminary=False,
        )

    @staticmethod
    def _shortlist_draft_candidates(
        available_meta: list[dict[str, Any]],
        context: dict[str, Any],
        target_enemies_low: set[str],
        allies_low: set[str],
        max_candidates: int = 11,
    ) -> list[dict[str, Any]]:
        """Select the highest-signal 11 candidates across counters, WR, synergies, bans, and comfort.

        Evaluates the entire lane pool locally first so the LLM receives 100% strategic coverage
        without burning thousands of tokens on irrelevant bottom-tier champions.
        """
        if len(available_meta) <= max_candidates:
            return available_meta

        turn_type = context.get("turn_type", "pick")
        by_low: dict[str, dict[str, Any]] = {
            m["champion_name"].lower(): m for m in available_meta
        }

        # Score each available champion by board-relevant counter/synergy/threat signal
        counter_bonus: dict[str, float] = {}
        for weak_map, weight in (
            (context.get("enemy_board_weaknesses", {}), 2.2),
            (context.get("predicted_enemy_weaknesses", {}), 1.5),
        ):
            for edges in weak_map.values():
                for edge in edges:
                    opp = str(edge.get("opponent", "")).lower()
                    if opp in by_low:
                        raw_d = float(edge.get("delta", 0.0) or 0.0)
                        adv = abs(raw_d) if raw_d != 0.0 else max(0.0, 50.0 - float(edge.get("win_rate", 50.0)))
                        if adv > 0.0:
                            counter_bonus[opp] = counter_bonus.get(opp, 0.0) + adv * weight

        synergy_bonus: dict[str, float] = {}
        for edges in context.get("ally_board_synergies", {}).values():
            for edge in edges:
                ally = str(edge.get("ally", "")).lower()
                if ally in by_low:
                    delta = float(edge.get("synergy_delta", 0.0) or (float(edge.get("win_rate", 50.0)) - 50.0))
                    if delta > 0:
                        synergy_bonus[ally] = synergy_bonus.get(ally, 0.0) + delta

        personal_lows = {
            c["champion_name"].lower() for c in context.get("recent_champions", [])[:6]
        } | {
            m["champion_name"].lower() for m in context.get("masteries", [])[:6]
        }

        champ_traits: dict[str, dict[str, Any]] = context.get("champion_traits", {})
        comp_needs: dict[str, Any] = context.get("team_comp_needs", {})
        enemy_comp: dict[str, Any] = context.get("enemy_comp_threats", {})
        enemy_threats = set(enemy_comp.get("threat_tags", []))
        needed_dmg = str(comp_needs.get("needed_damage_type", "") or "")
        skew_sev = str(comp_needs.get("damage_skew_severity", "") or "")
        pure_ap_cnt = int(comp_needs.get("pure_ap_count", comp_needs.get("ap_count", 0)) or 0)
        pure_ad_cnt = int(comp_needs.get("pure_ad_count", comp_needs.get("ad_count", 0)) or 0)
        needs_frontline = int(comp_needs.get("picked_count", 0)) >= 2 and int(comp_needs.get("tank_count", 0)) == 0
        needs_engage = bool(comp_needs.get("needs_engage", False))
        role = str(context.get("role", "MIDDLE") or "MIDDLE").upper()

        def _cand_dmg(low: str) -> str:
            return str(champ_traits.get(low, {}).get("damage_type", ""))

        def _cand_traits(low: str) -> set[str]:
            return set(champ_traits.get(low, {}).get("traits", []))

        # Avoid flooding shortlist with 4th-AP / 4th-AD picks when critical comp skew exists
        critical_avoid_dmg = ""
        if turn_type == "pick":
            if needed_dmg == "AD" and (skew_sev == "critical" or pure_ap_cnt >= 3):
                non_ap_avail = [m for m in available_meta if _cand_dmg(m["champion_name"].lower()) != "AP"]
                if len(non_ap_avail) >= 6:
                    critical_avoid_dmg = "AP"
            elif needed_dmg == "AP" and (skew_sev == "critical" or pure_ad_cnt >= 3) and role in {"MIDDLE", "JUNGLE", "TOP"}:
                non_ad_avail = [m for m in available_meta if _cand_dmg(m["champion_name"].lower()) != "AD"]
                if len(non_ad_avail) >= 6:
                    critical_avoid_dmg = "AD"

        picked_order: list[str] = []

        def _add(low: str, allow_avoided: bool = False) -> None:
            if low not in by_low or low in picked_order or len(picked_order) >= max_candidates:
                return
            if critical_avoid_dmg and not allow_avoided and _cand_dmg(low) == critical_avoid_dmg:
                return
            picked_order.append(low)

        def _board_score(m: dict[str, Any]) -> float:
            low = m["champion_name"].lower()
            s = (
                (float(m.get("win_rate", 50.0)) - 50.0) * 2.0
                + counter_bonus.get(low, 0.0)
                + synergy_bonus.get(low, 0.0)
            )
            if target_enemies_low:
                for e in m.get("strong_against", []):
                    if str(e.get("opponent", "")).lower() in target_enemies_low:
                        s += max(0.0, float(e.get("win_rate", 50.0)) - 50.0) * 1.4
            if allies_low:
                for syn in m.get("synergies", []):
                    if str(syn.get("ally", "")).lower() in allies_low:
                        s += max(0.0, float(syn.get("win_rate", 50.0)) - 50.0)
            return s

        if turn_type == "ban":
            # Top WR + ban-rate threats in role
            by_ban_threat = sorted(
                available_meta,
                key=lambda m: (float(m.get("win_rate", 50.0)) - 50.0) * 1.4 + float(m.get("ban_rate", 0.0)) * 0.25 + float(m.get("pick_rate", 0.0)) * 0.15,
                reverse=True,
            )
            for m in by_ban_threat[:7]:
                _add(m["champion_name"].lower(), allow_avoided=True)
            # Top raw WR in role
            for m in available_meta[:5]:
                _add(m["champion_name"].lower(), allow_avoided=True)
            # Threat counters against our comfort/allies
            for low, _ in sorted(counter_bonus.items(), key=lambda kv: kv[1], reverse=True)[:4]:
                _add(low, allow_avoided=True)
        else:
            # 1. CRITICAL TEAM-COMP FIXES FIRST (Damage Balance, Frontline/Engage, Anti-Tank, Anti-Dive)
            if needed_dmg == "AD":
                ad_cands = sorted(
                    [m for m in available_meta if _cand_dmg(m["champion_name"].lower()) in {"AD", "MIXED"}],
                    key=lambda m: (_cand_dmg(m["champion_name"].lower()) == "AD", _board_score(m)),
                    reverse=True,
                )
                for m in ad_cands[:6]:
                    _add(m["champion_name"].lower())
            elif needed_dmg == "AP":
                ap_cands = sorted(
                    [m for m in available_meta if _cand_dmg(m["champion_name"].lower()) in {"AP", "MIXED"}],
                    key=lambda m: (_cand_dmg(m["champion_name"].lower()) == "AP", _board_score(m)),
                    reverse=True,
                )
                for m in ap_cands[:6]:
                    _add(m["champion_name"].lower())

            if (needs_frontline or needs_engage) and role in {"TOP", "JUNGLE", "UTILITY"}:
                front_cands = sorted(
                    [
                        m
                        for m in available_meta
                        if _cand_traits(m["champion_name"].lower()).intersection({"tank", "frontline", "engage"})
                    ],
                    key=_board_score,
                    reverse=True,
                )
                for m in front_cands[:3]:
                    _add(m["champion_name"].lower())

            if "Multi-Tank" in enemy_threats or int(enemy_comp.get("tank_count", 0)) >= 2:
                shred_cands = sorted(
                    [m for m in available_meta if "anti_tank" in _cand_traits(m["champion_name"].lower())],
                    key=_board_score,
                    reverse=True,
                )
                for m in shred_cands[:2]:
                    _add(m["champion_name"].lower())

            if enemy_threats.intersection({"Heavy Dive/Mobility", "Assassin Threat", "Double Assassin"}):
                anti_dive_cands = sorted(
                    [
                        m
                        for m in available_meta
                        if _cand_traits(m["champion_name"].lower()).intersection(
                            {"anti_dive", "anti_dash", "anti_assassin", "peel"}
                        )
                    ],
                    key=_board_score,
                    reverse=True,
                )
                for m in anti_dive_cands[:2]:
                    _add(m["champion_name"].lower())

            # 2. Best direct/predicted enemy counters (respecting critical damage balance)
            for low, _ in sorted(counter_bonus.items(), key=lambda kv: kv[1], reverse=True)[:4]:
                _add(low)
            # 3. Best ally duo/team synergies
            for low, _ in sorted(synergy_bonus.items(), key=lambda kv: kv[1], reverse=True)[:3]:
                _add(low)
            # 4. Top raw OP.GG win rate in role
            for m in available_meta[:5]:
                _add(m["champion_name"].lower())
            # 5. Personal comfort/mastery champions available in role (tie-breakers)
            comfort_cands = sorted(
                [m for m in available_meta if m["champion_name"].lower() in personal_lows],
                key=lambda m: float(m.get("win_rate", 50.0)),
                reverse=True,
            )
            for m in comfort_cands[:2]:
                _add(m["champion_name"].lower())

        # Fill remaining slots by composite board fit (counters + synergy + OP.GG WR)
        if len(picked_order) < max_candidates:
            for m in sorted(available_meta, key=_board_score, reverse=True):
                _add(m["champion_name"].lower())
                if len(picked_order) >= max_candidates:
                    break
        if len(picked_order) < max_candidates:
            for m in sorted(available_meta, key=_board_score, reverse=True):
                _add(m["champion_name"].lower(), allow_avoided=True)
                if len(picked_order) >= max_candidates:
                    break

        return [by_low[low] for low in picked_order]

    @staticmethod
    def _build_user_prompt(
        context: dict[str, Any],
        profile: PlayerProfile,
    ) -> str:
        """Build a token-efficient, high-signal JSON prompt for Draft, ARAM, or ARAM: Mayhem."""
        game_mode = context.get("game_mode", "draft")
        if game_mode in {"aram", "aram_mayhem"}:
            pool_status_map = context.get("pool_status_map", {})
            pool_lows = set(pool_status_map.keys())
            compact_pool = []
            for m in context["lane_meta"][:12]:
                low = m["champion_name"].lower()
                row: dict[str, Any] = {
                    "c": m["champion_name"],
                    "p": "cur" if pool_status_map.get(low) == "current" else "bench",
                    "wr": round(float(m["win_rate"]), 1),
                    "rk": m.get("win_rate_rank", 0),
                }
                traits_info = context.get("champion_traits", {}).get(low, {})
                if traits_info:
                    row["d"] = traits_info.get("damage_type", "")
                    tags = traits_info.get("traits", [])[:3]
                    if tags:
                        row["tags"] = tags
                if game_mode == "aram_mayhem" and m.get("top_augments"):
                    row["augs"] = [
                        f"{a['name']}(T{a.get('tier', 3)})" for a in m["top_augments"][:3]
                    ]
                compact_pool.append(row)

            # Only include mastery entries for champions actually in the ARAM pool
            pool_mastery = [
                f"{m['champion_name']}:{m['mastery_points'] // 1000}k"
                for m in context["masteries"]
                if m["champion_name"].lower() in pool_lows
            ][:5]

            prompt_obj: dict[str, Any] = {
                "mode": game_mode,
                "cur": context.get("current_champion", ""),
                "allies": [
                    f"{s['champion']}({s['damage_type']},{','.join(s['traits'][:2])})"
                    for s in context.get("ally_board_slots", [])
                ],
                "gap": context["team_comp_needs"]["gap_summary"],
                "pool": compact_pool,
            }
            if pool_mastery:
                prompt_obj["mastery"] = pool_mastery
            return json.dumps(prompt_obj, separators=(",", ":"))

        unavailable_low = {u.lower() for u in context["unavailable_champions"]}
        available_meta = [
            m for m in context["lane_meta"] if m["champion_name"].lower() not in unavailable_low
        ]

        lane_read = context.get("lane_matchup_read", {})
        allies_low = {a.lower() for a in context.get("ally_champions", [])}
        enemies_low = {e.lower() for e in context.get("enemy_champions", [])}
        pred_enemies_low = {
            str(p.get("champion", "")).lower()
            for p in lane_read.get("predicted_lane_opponents", [])
            if isinstance(p, dict) and p.get("champion")
        }
        target_enemies_low = enemies_low | pred_enemies_low

        shortlisted = DraftAdvisorAgent._shortlist_draft_candidates(
            available_meta=available_meta,
            context=context,
            target_enemies_low=target_enemies_low,
            allies_low=allies_low,
            max_candidates=11,
        )
        shortlisted_lows = {m["champion_name"].lower() for m in shortlisted}
        champ_traits_map: dict[str, dict[str, Any]] = context.get("champion_traits", {})

        compact_meta = []
        for m in shortlisted:
            low = m["champion_name"].lower()
            t_info = champ_traits_map.get(low, {})
            row: dict[str, Any] = {
                "c": m["champion_name"],
                "d": t_info.get("damage_type", ""),
                "wr": round(float(m["win_rate"]), 1),
                "rk": m.get("win_rate_rank", 0),
                "pr": round(float(m["pick_rate"]), 1),
            }
            cand_tags = [
                t
                for t in t_info.get("traits", [])
                if t in {"tank", "frontline", "engage", "peel", "anti_tank", "anti_dive", "anti_dash", "anti_assassin", "anti_ad", "anti_ap", "hypercarry", "immobile", "waveclear", "enchanter", "sustain", "knockup", "poke"}
            ][:2]
            if cand_tags:
                row["t"] = cand_tags
            if context.get("turn_type") == "ban":
                row["br"] = round(float(m.get("ban_rate", 0.0)), 1)
            # Emit ONLY edges relevant to actual/predicted enemies & allies (zero unrelated noise)
            if target_enemies_low:
                rel_strong = [
                    f"{e['opponent']}({e['win_rate']}%)"
                    for e in m.get("strong_against", [])
                    if str(e.get("opponent", "")).lower() in target_enemies_low
                ][:3]
                if rel_strong:
                    row["vs+"] = rel_strong
                rel_weak = [
                    f"{e['opponent']}({e['win_rate']}%)"
                    for e in m.get("weak_against", [])
                    if str(e.get("opponent", "")).lower() in target_enemies_low
                ][:2]
                if rel_weak:
                    row["vs-"] = rel_weak
            if allies_low:
                rel_syn = [
                    f"{s['ally']}({s['win_rate']}%)"
                    for s in m.get("synergies", [])
                    if str(s.get("ally", "")).lower() in allies_low
                ][:2]
                if rel_syn:
                    row["syn"] = rel_syn
            compact_meta.append(row)

        # Keep compact lane_read with only populated tactical fields
        compact_lane: dict[str, Any] = {}
        if lane_read.get("ally_lane_partner"):
            compact_lane["ally_duo"] = lane_read["ally_lane_partner"]
        if lane_read.get("enemy_lane_partner"):
            compact_lane["enemy_duo"] = lane_read["enemy_lane_partner"]
        if lane_read.get("enemy_lane_opponent"):
            compact_lane["enemy_lane"] = (
                f"{lane_read['enemy_lane_opponent']}({lane_read.get('enemy_lane_status', '')})"
            )
        ban_clue = lane_read.get("enemy_lane_ban_clue") or {}
        if isinstance(ban_clue, dict) and ban_clue.get("banned_champion"):
            compact_lane["enemy_ban"] = str(ban_clue["banned_champion"])
        if lane_read.get("predicted_lane_opponents"):
            compact_lane["guessed_enemy"] = [
                f"{p['champion']}({p.get('signal') or p.get('likelihood') or 'meta'})"
                for p in lane_read["predicted_lane_opponents"][:3]
                if isinstance(p, dict) and p.get("champion")
            ]

        board: dict[str, Any] = {}
        if context["ally_board_slots"]:
            board["allies"] = [
                f"{s['role']}:{s['champion']}({s['damage_type']}{',h' if s['status'] == 'hovered' else ''})"
                for s in context["ally_board_slots"]
            ]
        if context["enemy_board_slots"]:
            board["enemies"] = [
                f"{s['role']}:{s['champion']}({s['damage_type']})"
                for s in context["enemy_board_slots"]
            ]
        if context["banned_champions"]:
            board["bans"] = context["banned_champions"]

        t_needs = context.get("team_comp_needs") or {}
        comp_brief: dict[str, Any] = {
            "ad": int(t_needs.get("ad_count", 0)),
            "ap": int(t_needs.get("pure_ap_count", t_needs.get("ap_count", 0))),
            "tk": int(t_needs.get("tank_count", 0)),
            "eng": int(t_needs.get("engage_count", 0)),
        }
        peel_cnt = int(t_needs.get("peel_count", 0))
        if peel_cnt:
            comp_brief["pl"] = peel_cnt
        if t_needs.get("needed_damage_type"):
            sev = t_needs.get("damage_skew_severity", "")
            comp_brief["need"] = (
                f"{t_needs['needed_damage_type']}({sev})" if sev else t_needs["needed_damage_type"]
            )
        board["comp"] = comp_brief

        if t_needs.get("gap_summary"):
            board["gap"] = t_needs["gap_summary"]
        if context["enemy_comp_threats"].get("threat_tags"):
            board["threats"] = context["enemy_comp_threats"]["threat_tags"]

        compact_enemy_weak = {
            enemy: [
                f"{w['opponent']}({w['win_rate']}%)"
                for w in edges
                if str(w.get("opponent", "")).lower() not in unavailable_low
            ][:4]
            for enemy, edges in context["enemy_board_weaknesses"].items()
            if edges
        }
        compact_enemy_weak = {k: v for k, v in compact_enemy_weak.items() if v}
        if compact_enemy_weak:
            board["enemy_weak"] = compact_enemy_weak

        compact_pred_weak = {
            enemy: [
                f"{w['opponent']}({w['win_rate']}%)"
                for w in edges
                if str(w.get("opponent", "")).lower() not in unavailable_low
            ][:3]
            for enemy, edges in context.get("predicted_enemy_weaknesses", {}).items()
            if edges
        }
        compact_pred_weak = {k: v for k, v in compact_pred_weak.items() if v}
        if compact_pred_weak:
            board["pred_weak"] = compact_pred_weak

        compact_ally_syn = {
            ally: [
                f"{s['ally']}({s['win_rate']}%)"
                for s in edges
                if str(s.get("ally", "")).lower() not in unavailable_low
            ][:5]
            for ally, edges in context["ally_board_synergies"].items()
            if edges
        }
        compact_ally_syn = {k: v for k, v in compact_ally_syn.items() if v}
        if compact_ally_syn:
            board["ally_syn"] = compact_ally_syn

        # Trim personal stats to top 5 role-relevant or shortlisted entries (strict tie-breaker only)
        compact_recent = [
            f"{c['champion_name']}({c['games']}g,{c['win_rate']}%)"
            for c in context["recent_champions"]
            if c["champion_name"].lower() in shortlisted_lows
            or (c.get("primary_role", "").upper() == context["role"])
        ][:5]
        compact_mastery = [
            f"{m['champion_name']}({m['mastery_points'] // 1000}k)"
            for m in context["masteries"]
            if m["champion_name"].lower() in shortlisted_lows
        ][:5]

        prompt_obj = {
            "turn": context["turn_type"],
            "role": context["role"],
            "side": context["my_side"],
            "board": board,
            "cands": compact_meta,
        }
        if compact_lane:
            prompt_obj["lane"] = compact_lane
        if compact_recent or compact_mastery:
            tie: dict[str, Any] = {}
            if compact_recent:
                tie["recent"] = compact_recent
            if compact_mastery:
                tie["mastery"] = compact_mastery
            prompt_obj["tie"] = tie
        return json.dumps(prompt_obj, separators=(",", ":"))
