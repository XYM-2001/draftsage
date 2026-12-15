"""AI Draft, ARAM & ARAM: Mayhem Advisor Agent combining Riot personal history, win-rate-first OP.GG MCP meta, enemy lane prediction, live counters/synergies, and Riot-compliant Mayhem augments."""

from __future__ import annotations

import asyncio
import itertools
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
from draftsage.services.lcu_watcher import DraftState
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

DRAFT_SYSTEM_INSTRUCTION = """You are DraftSage, a Riot-compliant League of Legends Draft & Ban/Pick tactical analyst.

CORE RIOT COMPLIANCE & ANALYTICAL RULES:
1. NEVER dictate a single mandatory champion. ALWAYS return 3 to 5 distinct, diverse champion recommendations spanning strategic angles (e.g., Hard Counter, Top Win Rate, Team Synergy, Blind-Safe Flex, Comfort + Meta for picks; Top Win-Rate Ban, Enemy Combo Denial, Team Counter Ban, Pool Protector Ban for bans) AND explicitly explain each option's tradeoff so the player makes the final decision.
2. NEVER recommend a champion that is already banned or locked in this draft.
3. STRICT PRIORITY HIERARCHY — COUNTERS, WIN RATE & COMP FIT OVER MASTERY:
   - PRIMARY (#1): Direct lane opponent counters (against the revealed/inferred enemy in your lane, OR the predicted/guessed enemy lane opponent if not yet revealed — e.g., when playing BOT, evaluate counters vs their inferred/guessed BOT AND enemy Support) + counters across ALL revealed enemy team picks and comp threats (Heavy AD/AP, Multi-Tank, Heavy Dive/Mobility, Assassins, Poke).
   - PRIMARY (#2): Concrete OP.GG patch win rate (`wr`, `wr_rank` — strictly preferred over OP.GG tier labels) AND duo/team synergy (especially your Support when playing BOT or your ADC when playing SUPPORT, plus full-team comp balance: AD/AP mix, frontline, engage, peel).
   - SECONDARY (#3 — TIE-BREAKER ONLY): User's personal Riot Champion Mastery & recent Match History. NEVER let high mastery override a significantly stronger counter matchup, higher OP.GG win rate, or critical team-comp need. Recommend unplayed/0-mastery champions freely when they clearly win the draft on counters, win rate, and synergy; use mastery only to break close ties or as at most one secondary `Comfort + Meta` option when the champion is already competitively strong.
4. CONSIDER ALL CHAMPION PICKS ON THE BOARD: Evaluate EVERY revealed and hovered champion across BOTH teams (all 4 allies and all 5 enemies, plus all bans), explicitly using `lane_matchup_read` (inferred/guessed enemy lane opponent, enemy lane partner, and your duo partner).
5. Ground EVERY recommendation in concrete numbers: counter deltas vs direct/predicted lane opponent & revealed enemies, OP.GG win rate & win-rate rank, duo synergy win rates with your Support/allies, and (where relevant) user's Riot Mastery & recent Match History.
6. NEVER reference hidden teammates' identities, NEVER mention estimated MMR/ELO, NEVER reference Arena Augment win rates, and NEVER suggest dodging.
7. Keep rationales ultra-sharp and brief (1 concise sentence each) — the user is actively on a 27-second draft clock.
"""

ARAM_SYSTEM_INSTRUCTION = """You are DraftSage, a Riot-compliant League of Legends Howling Abyss ARAM & ARAM: Mayhem tactical analyst.

CORE RIOT COMPLIANCE & ANALYTICAL RULES:
1. NEVER dictate a single mandatory champion. ALWAYS return 3 to 5 distinct, diverse champion recommendations from the player's available pool (their current champion + shared Team Bench champions) with an explicit tradeoff for each option.
2. NEVER recommend a champion already held by an allied teammate. Prioritize comparing whether to KEEP the player's current champion vs SWAP to a Bench champion.
3. HOWLING ABYSS 5v5 PRIORITY HIERARCHY:
   - PRIMARY (#1): 5v5 ARAM composition balance alongside all 4 allies (fix All-AP or All-AD damage skew, add missing Frontline/Tank or Hard Engage, pair Enchanters with Hypercarry ADCs, ensure waveclear/poke).
   - PRIMARY (#2): Concrete OP.GG ARAM win rate (`wr`, `wr_rank` — strictly preferred over tier) and teamfight scaling.
   - PRIMARY (#2B — ARAM: MAYHEM ONLY): Factor in high-tier Augment synergy ceilings (e.g., Jeweled Gauntlet, Infernal Conduit, Goliath, Tickle Monster, Skilled Sniper) and note top augments to look for during the match.
   - SECONDARY (#3 — TIE-BREAKER): Personal Riot Champion Mastery & comfort.
4. STRICT RIOT COMPLIANCE: NEVER mention or display any "augment win rate", NEVER mention estimated MMR/ELO, NEVER reference teammate identities, and NEVER suggest dodging.
5. Keep rationales ultra-sharp and brief (1 concise sentence each) — ARAM Champ Select timers are short.
"""


def _infer_team_role_assignments(
    slots: list[Any],
    all_roles_meta: dict[str, list[ChampionMetaStats]],
    ddragon: DataDragonService,
) -> dict[str, dict[str, Any]]:
    """Infer optimal 1-to-1 role assignments for revealed/hovered champions on a team.

    Handles live LCU sessions where enemy `assignedPosition` is blank, solving the
    global maximum-likelihood assignment across TOP/JUNGLE/MIDDLE/BOTTOM/UTILITY.
    """
    revealed: list[tuple[str, str, bool]] = []
    for s in slots:
        cname = s.champion_name or s.intent_champion_name
        if not cname:
            continue
        revealed.append((cname, (s.assigned_role or "").upper(), bool(s.champion_name)))
    if not revealed:
        return {}

    # Build quick OP.GG role pick-rate lookup: champ_lower -> {ROLE: pick_rate}
    opgg_pr: dict[str, dict[str, float]] = {}
    for role_name, stats in all_roles_meta.items():
        for entry in stats:
            opgg_pr.setdefault(entry.champion_name.lower(), {})[role_name] = float(entry.pick_rate)

    def _affinity(cname: str, explicit_role: str, target_role: str) -> float:
        score = 0.0
        low = cname.lower()
        if explicit_role == target_role:
            score += 24.0
        pr_map = opgg_pr.get(low, {})
        if target_role in pr_map:
            pr = pr_map[target_role]
            total_pr = sum(pr_map.values()) or 1.0
            share = pr / total_pr
            score += 12.0 * share + min(pr, 25.0) * 0.4
        info = ddragon.get_by_name(cname)
        if info and target_role in info.roles:
            # Earlier entry in Data Dragon roles list is primary role
            idx = info.roles.index(target_role)
            score += 7.0 if idx == 0 else 4.0
        return score

    # Exact global optimum via permutations (at most 5 revealed champs -> <= 120 perms)
    k = min(len(revealed), len(_ROLES))
    best_perm: tuple[str, ...] | None = None
    best_score = -1.0
    for perm in itertools.permutations(_ROLES, k):
        total = sum(
            _affinity(revealed[i][0], revealed[i][1], perm[i])
            for i in range(k)
        )
        if total > best_score:
            best_score = total
            best_perm = perm

    assignments: dict[str, dict[str, Any]] = {}
    if best_perm:
        for i in range(k):
            cname, explicit_role, is_locked = revealed[i]
            role = best_perm[i]
            assignments[role] = {
                "champion": cname,
                "role": role,
                "status": "locked" if is_locked else "hovered",
                "source": "assigned" if explicit_role == role else "inferred",
            }
    return assignments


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
            m.champion_name.lower(): m.model_copy(deep=True) for m in role_meta_raw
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
                base = cross_role_lookup[low].model_copy(deep=True)
                base.role = role
                candidate_map[low] = base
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
                    base = cross_role_lookup[low].model_copy(deep=True)
                    base.role = role
                    candidate_map[low] = base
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

        # 4. Optimal 1-to-1 Role Inference for BOTH teams (critical for live LCU where enemy roles are blank!)
        enemy_role_assignments = _infer_team_role_assignments(draft.their_team, all_roles_meta, self.ddragon)
        ally_non_self_slots = [s for s in draft.my_team if not s.is_self]
        ally_role_assignments = _infer_team_role_assignments(ally_non_self_slots, all_roles_meta, self.ddragon)

        partner_role = _DUO_PARTNER_ROLE.get(role, "")
        is_bot_duo = role in {"BOTTOM", "UTILITY"}
        ally_lane_partner_entry = ally_role_assignments.get(partner_role) if partner_role else None
        ally_lane_partner = ally_lane_partner_entry["champion"] if ally_lane_partner_entry else ""
        enemy_lane_partner_entry = enemy_role_assignments.get(partner_role) if partner_role else None
        enemy_lane_partner = enemy_lane_partner_entry["champion"] if enemy_lane_partner_entry else ""

        # 5. Identify direct enemy lane opponent OR intelligently GUESS their most likely pick in your lane!
        direct_enemy_entry = enemy_role_assignments.get(role)
        predicted_lane_opponents: list[dict[str, Any]] = []
        enemy_lane_opponent = ""
        enemy_lane_status = "none"
        enemy_lane_reason = ""

        if direct_enemy_entry:
            enemy_lane_opponent = direct_enemy_entry["champion"]
            enemy_lane_status = (
                "revealed_assigned"
                if direct_enemy_entry.get("source") == "assigned"
                else "revealed_inferred"
            )
            enemy_lane_reason = (
                f"Enemy locked {enemy_lane_opponent} (inferred {role} lane opponent)"
                if enemy_lane_status == "revealed_inferred"
                else f"Enemy locked {enemy_lane_opponent} in {role}"
            )
        else:
            # Enemy has NOT picked your lane yet — guess their most likely pick(s)!
            # Priority A: If you're BOT/SUP and enemy already revealed their lane partner (e.g. Enemy Support),
            # predict the top unbanned ADCs/Supports that pair best with their revealed partner via OP.GG!
            if is_bot_duo and enemy_lane_partner:
                partner_syns: list[Any] = (
                    self.opgg.get_cached_champion_synergies(enemy_lane_partner, partner_role, role)
                    or []
                )
                if not partner_syns and enrich_live_matchups:
                    try:
                        partner_syns = await asyncio.wait_for(
                            self.opgg.get_champion_synergies(enemy_lane_partner, partner_role, role),
                            timeout=1.1,
                        )
                    except Exception:
                        partner_syns = []
                if not partner_syns:
                    p_meta = cross_role_lookup.get(enemy_lane_partner.lower())
                    if p_meta:
                        partner_syns = list(p_meta.synergies)

                role_valid_names = {m.champion_name.lower(): m for m in full_lane_meta}
                for syn in partner_syns:
                    cand_low = syn.ally.lower()
                    if cand_low in unavailable_low:
                        continue
                    cm = role_valid_names.get(cand_low)
                    if cm is not None:
                        if cm.pick_rate < max(self.opgg.min_pick_rate, 1.5):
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
                    predicted_lane_opponents.append(
                        {
                            "champion": pred_name,
                            "role": role,
                            "win_rate": pred_wr,
                            "pick_rate": pred_pr,
                            "reason": f"High-synergy {role} pairing with enemy {enemy_lane_partner} ({syn.win_rate:.1f}% duo WR)",
                        }
                    )
                    if len(predicted_lane_opponents) >= 3:
                        break

            # Priority B: Fill remaining predictions with highest pick-rate & win-rate unbanned meta threats in your lane
            seen_pred = {p["champion"].lower() for p in predicted_lane_opponents}
            meta_threats = sorted(
                [
                    m
                    for m in full_lane_meta
                    if m.champion_name.lower() not in unavailable_low
                    and m.champion_name.lower() not in seen_pred
                    and m.pick_rate >= max(self.opgg.min_pick_rate, 1.5)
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
            if cached_syns:
                ally_board_synergies[ally_name] = [s.model_dump(mode="json") for s in cached_syns[:12]]
            else:
                a_meta = cross_role_lookup.get(ally_name.lower())
                if a_meta and a_meta.synergies:
                    ally_board_synergies[ally_name] = [
                        s.model_dump(mode="json") for s in a_meta.synergies[:10]
                    ]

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
                fetch_coros.append(_fetch_enemy_counters("enemy", cname, erole))

            # Enrich top 2 predicted (guessed) enemy lane opponents if enemy hasn't revealed our lane yet
            if not direct_enemy_entry:
                for pred in predicted_lane_opponents[:2]:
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
                fetch_coros.append(_fetch_ally_syn(cname, arole))

            if fetch_coros:
                try:
                    results = await asyncio.wait_for(
                        asyncio.gather(*fetch_coros, return_exceptions=True),
                        timeout=1.4,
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
                    logger.debug("Live OP.GG counter/synergy enrichment hit 1.4s cap; using cached/baseline edges.")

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
            "predicted_lane_opponents": predicted_lane_opponents,
            "enemy_role_assignments": {
                r: v["champion"] for r, v in enemy_role_assignments.items()
            },
        }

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
            "ally_board_slots": _describe_slots(draft.my_team, ally_inferred_by_champ),
            "enemy_champions": enemy_champs,
            "enemy_board_slots": _describe_slots(draft.their_team, enemy_inferred_by_champ),
            "banned_champions": banned_champs,
            "unavailable_champions": sorted(unavailable),
            "comfort_pool": profile.comfort_pool,
            "masteries": [m.model_dump(mode="json") for m in profile.masteries],
            "recent_champions": [c.model_dump(mode="json") for c in profile.recent_champions],
            "lane_meta": [m.model_dump(mode="json") for m in full_lane_meta],
            "all_roles_meta": {
                r: [m.model_dump(mode="json") for m in stats]
                for r, stats in all_roles_meta.items()
            },
            "enemy_board_weaknesses": enemy_board_weaknesses,
            "enemy_board_strengths": enemy_board_strengths,
            "predicted_enemy_weaknesses": predicted_enemy_weaknesses,
            "predicted_enemy_strengths": predicted_enemy_strengths,
            "ally_board_synergies": ally_board_synergies,
            "lane_matchup_read": lane_matchup_read,
            "team_comp_needs": draft.team_comp.model_dump(mode="json"),
            "enemy_comp_threats": draft.enemy_comp.model_dump(mode="json"),
            "team_comp_gap": (
                f"{draft.team_comp.gap_summary} {draft.enemy_comp.gap_summary}".strip()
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

        # Enrich recommendations with Data Dragon portraits, verified OP.GG stats, pool status & Mayhem augments
        recent_lookup = {c.champion_name.lower(): c for c in profile.recent_champions}
        mastery_lookup = {m.champion_name.lower(): m for m in profile.masteries}
        meta_lookup = {m.champion_name.lower(): m for m in full_lane_meta}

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
    def _build_user_prompt(
        context: dict[str, Any],
        profile: PlayerProfile,
    ) -> str:
        """Build a clean full-information JSON prompt for Draft, ARAM, or ARAM: Mayhem."""
        game_mode = context.get("game_mode", "draft")
        if game_mode in {"aram", "aram_mayhem"}:
            pool_status_map = context.get("pool_status_map", {})
            compact_pool = []
            for m in context["lane_meta"]:
                low = m["champion_name"].lower()
                row: dict[str, Any] = {
                    "c": m["champion_name"],
                    "pool": pool_status_map.get(low, "bench"),
                    "wr": m["win_rate"],
                    "rk": m.get("win_rate_rank", 0),
                    "t": m["tier"],
                }
                traits_info = context.get("champion_traits", {}).get(low, {})
                if traits_info:
                    row["dmg"] = traits_info.get("damage_type", "")
                    row["tags"] = traits_info.get("traits", [])[:4]
                if game_mode == "aram_mayhem" and m.get("top_augments"):
                    row["top_augments"] = [
                        f"{a['name']}(T{a.get('tier', 3)})" for a in m["top_augments"][:4]
                    ]
                compact_pool.append(row)

            prompt_obj = {
                "task": (
                    f"Rank the best 3-4 options from the player's available {context.get('mode_label', 'ARAM')} "
                    f"pool (current champion '{context.get('current_champion', '')}' + shared Team Bench). "
                    "Advise KEEP vs SWAP FROM BENCH based on 5v5 Howling Abyss comp balance, OP.GG ARAM WR"
                    + (" and top ARAM: Mayhem Augment synergies (NEVER mention augment win rates)." if game_mode == "aram_mayhem" else ".")
                ),
                "mode": game_mode,
                "current_champion": context.get("current_champion", ""),
                "bench_champions": context.get("bench_champions", []),
                "allies": [
                    f"{s['champion']}({s['damage_type']},{','.join(s['traits'][:3])})"
                    for s in context.get("ally_board_slots", [])
                ],
                "ally_comp_gap": context["team_comp_needs"]["gap_summary"],
                "available_pool_candidates": compact_pool,
                "player_tiebreaker": {
                    "mastery": [
                        {"c": m["champion_name"], "pts": m["mastery_points"]}
                        for m in context["masteries"][:10]
                    ]
                },
            }
            return json.dumps(prompt_obj, separators=(",", ":"))

        unavailable_low = {u.lower() for u in context["unavailable_champions"]}
        available_meta = [
            m for m in context["lane_meta"] if m["champion_name"].lower() not in unavailable_low
        ]

        compact_meta = []
        for m in available_meta:
            row = {
                "c": m["champion_name"],
                "wr": m["win_rate"],
                "rk": m.get("win_rate_rank", 0),
                "pr": m["pick_rate"],
                "br": m["ban_rate"],
                "t": m["tier"],
            }
            if m.get("strong_against"):
                row["vs+"] = [f"{e['opponent']}({e['win_rate']}%)" for e in m["strong_against"][:5]]
            if m.get("weak_against"):
                row["vs-"] = [f"{e['opponent']}({e['win_rate']}%)" for e in m["weak_against"][:4]]
            if m.get("synergies"):
                row["syn"] = [f"{s['ally']}({s['win_rate']}%)" for s in m["synergies"][:4]]
            compact_meta.append(row)

        compact_personal = [
            {
                "c": c["champion_name"],
                "g": c["games"],
                "wr": c["win_rate"],
                "kda": c["kda"],
                "role": c.get("primary_role", ""),
            }
            for c in context["recent_champions"]
        ]

        compact_mastery = [
            {"c": m["champion_name"], "lvl": m["mastery_level"], "pts": m["mastery_points"]}
            for m in context["masteries"]
        ]

        compact_allies = [
            f"{s['role']}:{s['champion']}({s['damage_type']}{',hover' if s['status'] == 'hovered' else ''})"
            for s in context["ally_board_slots"]
        ]
        compact_enemies = [
            f"{s['role']}:{s['champion']}({s['damage_type']})"
            for s in context["enemy_board_slots"]
        ]
        compact_enemy_weak = {
            enemy: [f"{w['opponent']}({w['win_rate']}%)" for w in edges[:6]]
            for enemy, edges in context["enemy_board_weaknesses"].items()
            if edges
        }
        compact_pred_weak = {
            enemy: [f"{w['opponent']}({w['win_rate']}%)" for w in edges[:5]]
            for enemy, edges in context.get("predicted_enemy_weaknesses", {}).items()
            if edges
        }
        compact_ally_syn = {
            ally: [f"{s['ally']}({s['win_rate']}%)" for s in edges[:8]]
            for ally, edges in context["ally_board_synergies"].items()
            if edges
        }

        lane_read = context.get("lane_matchup_read", {})
        prompt_obj = {
            "task": (
                f"Recommend 4 diverse {context['turn_type'].upper()} options for {context['role']} "
                f"({context['my_side'].upper()} side). Prioritize direct/guessed lane opponent counters, "
                "duo partner synergy (e.g. Bot+Support), full enemy team counters, and OP.GG WR (over tier) "
                "FIRST; treat personal mastery strictly as a tie-breaker."
            ),
            "lane_matchup_read": lane_read,
            "board": {
                "allies": compact_allies,
                "enemies": compact_enemies,
                "bans": context["banned_champions"],
                "unavailable": context["unavailable_champions"],
                "ally_comp": context["team_comp_needs"]["gap_summary"],
                "enemy_threats": context["enemy_comp_threats"]["threat_tags"],
                "enemy_weak_to": compact_enemy_weak,
                "predicted_lane_enemy_weak_to": compact_pred_weak,
                "ally_synergies": compact_ally_syn,
            },
            "all_available_candidates_wr_sorted": compact_meta,
            "player_tiebreaker": {
                "role": context["role"],
                "recent_wr": profile.recent_win_rate,
                "recent": compact_personal,
                "mastery": compact_mastery,
            },
        }
        return json.dumps(prompt_obj, separators=(",", ":"))
