"""AI Draft Advisor Agent combining Riot personal history, win-rate-first OP.GG MCP meta, and full 10-pick draft evaluation."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from draftsage.compliance.policy import (
    MIN_RECOMMENDATION_CHOICES,
    validate_recommendation_bundle,
)
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import DraftRecommendationResponse
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import DraftState
from draftsage.services.opgg_mcp import ChampionMetaStats, OpggMcpClient, sort_meta_stats
from draftsage.services.riot_api import PlayerProfile

logger = logging.getLogger(__name__)

DRAFT_SYSTEM_INSTRUCTION = """You are DraftSage, a Riot-compliant League of Legends Draft & Ban/Pick tactical analyst.

CORE RIOT COMPLIANCE & ANALYTICAL RULES:
1. NEVER dictate a single mandatory champion. ALWAYS return 3 to 5 distinct, diverse champion recommendations spanning strategic angles (e.g., Hard Counter, Top Win Rate, Team Synergy, Blind-Safe Flex, Comfort + Meta for picks; Top Win-Rate Ban, Enemy Combo Denial, Team Counter Ban, Pool Protector Ban for bans) AND explicitly explain each option's tradeoff so the player makes the final decision.
2. NEVER recommend a champion that is already banned or locked in this draft.
3. STRICT PRIORITY HIERARCHY — COUNTERS, WIN RATE & COMP FIT OVER MASTERY:
   - PRIMARY (#1): Champion counter matchups against ALL revealed enemy picks + enemy composition threat answers (Heavy AD/AP, Multi-Tank, Heavy Dive/Mobility, Assassins, Poke).
   - PRIMARY (#2): Concrete OP.GG patch win rate (`wr`, `wr_rank` — strictly preferred over OP.GG tier labels) and cross-role ally synergy / allied team-comp balance (AD/AP mix, frontline, engage, peel).
   - SECONDARY (#3 — TIE-BREAKER ONLY): User's personal Riot Champion Mastery & recent Match History. NEVER let high mastery override a significantly stronger counter matchup, higher OP.GG win rate, or critical team-comp need. Recommend unplayed/0-mastery champions freely when they clearly win the draft on counters, win rate, and synergy; use mastery only to break close ties or as at most one secondary `Comfort + Meta` option when the champion is already competitively strong.
4. CONSIDER ALL CHAMPION PICKS ON THE BOARD: Evaluate EVERY revealed and hovered champion across BOTH teams (all 4 allies and all 5 enemies, plus all bans), including cross-role counters, team-wide synergy, allied composition gaps, and enemy composition threats.
5. Ground EVERY recommendation in concrete numbers: counter deltas vs ALL revealed enemies, OP.GG win rate & win-rate rank, synergy win rates with ALL revealed allies, and (where relevant) user's Riot Mastery & recent Match History.
6. NEVER reference hidden teammates' identities, NEVER mention estimated MMR/ELO, NEVER reference Arena Augment win rates, and NEVER suggest dodging.
7. Keep rationales sharp, scannable, and tactical (1-2 sentences each) — the user is actively on a 30-second draft clock.
"""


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

    async def recommend(
        self,
        draft: DraftState,
        profile: PlayerProfile,
        turn_override: str | None = None,
        auto_pushed: bool = False,
    ) -> DraftRecommendationResponse:
        """Generate Riot-compliant Ban or Pick recommendations considering ALL board picks & candidates."""
        t0 = time.perf_counter()
        role = (draft.local_role or profile.primary_role or "MIDDLE").upper()
        turn_type = turn_override or draft.turn_action_type or "pick"
        if turn_type not in {"ban", "pick"}:
            turn_type = "pick"

        # 1. Gather OP.GG meta across ALL 5 roles (win-rate-first, zero tier truncation)
        all_roles_meta = await self.opgg.get_all_roles_meta()
        role_meta_raw = list(all_roles_meta.get(role, []))
        opgg_source = role_meta_raw[0].data_source if role_meta_raw else "offline_meta_snapshot"

        # 2. Build the COMPLETE candidate universe:
        #    ALL OP.GG role champions + ALL user Riot masteries/recent picks + ALL Data Dragon role picks
        candidate_map: dict[str, ChampionMetaStats] = {
            m.champion_name.lower(): m for m in role_meta_raw
        }

        # Index cross-role OP.GG stats so flex picks / off-meta mains keep real WR/counter/synergy data
        cross_role_lookup: dict[str, ChampionMetaStats] = {}
        for r_stats in all_roles_meta.values():
            for entry in r_stats:
                key = entry.champion_name.lower()
                if key not in cross_role_lookup or entry.win_rate > cross_role_lookup[key].win_rate:
                    cross_role_lookup[key] = entry

        # Merge ALL user mastery + recent match-history champions (never ignore pocket picks!)
        user_champ_names = {m.champion_name for m in profile.masteries} | {
            c.champion_name for c in profile.recent_champions
        }
        for cname in user_champ_names:
            low = cname.lower()
            if low in candidate_map:
                continue
            info = self.ddragon.get_by_name(cname)
            # Only include user champions eligible for this role or played recently in this role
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

        # Merge ALL Data Dragon champions for this role so no role pick is overlooked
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

        # 4. Cross-role OP.GG lookup for EVERY enemy pick and EVERY ally pick on the board
        enemy_board_weaknesses: dict[str, list[dict[str, Any]]] = {}
        for enemy_name in enemy_champs:
            e_meta = cross_role_lookup.get(enemy_name.lower())
            if e_meta and e_meta.weak_against:
                enemy_board_weaknesses[enemy_name] = [
                    w.model_dump(mode="json") for w in e_meta.weak_against
                ]

        ally_board_synergies: dict[str, list[dict[str, Any]]] = {}
        for ally_name in ally_champs:
            a_meta = cross_role_lookup.get(ally_name.lower())
            if a_meta and a_meta.synergies:
                ally_board_synergies[ally_name] = [
                    s.model_dump(mode="json") for s in a_meta.synergies
                ]

        # Build champion trait map for ALL candidates + ALL picked champions on the board
        trait_map: dict[str, dict[str, Any]] = {}
        all_relevant_names = {m.champion_name for m in full_lane_meta} | set(ally_champs) | set(enemy_champs)
        for cname in all_relevant_names:
            info = self.ddragon.get_by_name(cname)
            if info:
                trait_map[cname.lower()] = {
                    "damage_type": info.damage_type,
                    "traits": list(info.traits),
                    "roles": list(info.roles),
                }

        # Detailed slot-by-slot board representation (anonymized) for LLM reasoning
        def _describe_slots(slots):
            out = []
            for s in slots:
                cname = s.champion_name or s.intent_champion_name
                if not cname:
                    continue
                info = self.ddragon.get_by_name(cname)
                out.append(
                    {
                        "label": s.display_label,
                        "role": s.assigned_role or "FLEX",
                        "champion": cname,
                        "status": "locked" if s.champion_name else "hovered",
                        "damage_type": info.damage_type if info else "UNKNOWN",
                        "traits": list(info.traits) if info else [],
                    }
                )
            return out

        available_candidates = [
            m for m in full_lane_meta if m.champion_name.lower() not in {u.lower() for u in unavailable}
        ]

        context: dict[str, Any] = {
            "turn_type": turn_type,
            "role": role,
            "my_side": draft.my_side,
            "opgg_ranking_priority": self.opgg.ranking_priority,
            "ally_champions": ally_champs,
            "allies_locked": allies_locked,
            "allies_hovered": allies_hovered,
            "ally_board_slots": _describe_slots(draft.my_team),
            "enemy_champions": enemy_champs,
            "enemy_board_slots": _describe_slots(draft.their_team),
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
            "ally_board_synergies": ally_board_synergies,
            "team_comp_needs": draft.team_comp.model_dump(mode="json"),
            "enemy_comp_threats": draft.enemy_comp.model_dump(mode="json"),
            "team_comp_gap": (
                f"{draft.team_comp.gap_summary} {draft.enemy_comp.gap_summary}".strip()
            ),
            "champion_traits": trait_map,
        }

        user_prompt = self._build_user_prompt(context, profile)

        # 5. Route through configurable LLM provider chain (e.g. Antigravity -> Gemini API -> Fallback)
        llm_result, failovers = await self.router.route_recommendation(
            system_instruction=DRAFT_SYSTEM_INSTRUCTION,
            user_prompt=user_prompt,
            context=context,
        )
        payload = llm_result.payload
        payload.turn_type = turn_type  # type: ignore[assignment]

        # 6. Enforce Riot Compliance validation (no banned/picked champs, >= 3 diverse options)
        violations = validate_recommendation_bundle(
            recommendations=[r.model_dump() for r in payload.recommendations],
            unavailable_champion_names=unavailable,
            narrative_text=f"{payload.strategic_summary} {payload.team_comp_gap}",
        )
        compliance_notes: list[str] = []
        if violations:
            logger.warning("LLM output failed compliance post-check (%s); sanitizing via statistical engine.", violations)
            compliance_notes.append("Filtered & re-verified options to enforce Riot decision-diversity and draft legality.")
            fallback = await self._fallback_engine.generate_recommendations(
                DRAFT_SYSTEM_INSTRUCTION, user_prompt, context
            )
            clean_recs = [
                r
                for r in payload.recommendations
                if r.champion_name.lower() not in {u.lower() for u in unavailable}
            ]
            seen = {r.champion_name.lower() for r in clean_recs}
            for fb_rec in fallback.payload.recommendations:
                if len(clean_recs) >= 4:
                    break
                if fb_rec.champion_name.lower() not in seen:
                    clean_recs.append(fb_rec)
                    seen.add(fb_rec.champion_name.lower())
            for i, rec in enumerate(clean_recs[:5], start=1):
                rec.rank = i
            payload.recommendations = clean_recs[:5]

        # 7. Enrich recommendations with Data Dragon portraits + verified OP.GG win-rate rank & personal mastery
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

        final_violations = validate_recommendation_bundle(
            recommendations=[r.model_dump() for r in payload.recommendations],
            unavailable_champion_names=unavailable,
            narrative_text=f"{payload.strategic_summary} {payload.team_comp_gap}",
        )
        if not final_violations:
            compliance_notes.append(
                f"Verified: {len(payload.recommendations)} diverse choices (>= {MIN_RECOMMENDATION_CHOICES}), "
                f"all {len(ally_champs) + len(enemy_champs)} board picks evaluated, lobby anonymized."
            )

        all_cross_role_available = {
            m.champion_name.lower()
            for stats in all_roles_meta.values()
            for m in stats
            if m.champion_name.lower() not in {u.lower() for u in unavailable}
        } | {m.champion_name.lower() for m in available_candidates}

        evaluated_count = (
            len(all_cross_role_available) if turn_type == "ban" else len(available_candidates)
        )

        latency_ms = int((time.perf_counter() - t0) * 1000)
        return DraftRecommendationResponse(
            turn_type=payload.turn_type,
            strategic_summary=payload.strategic_summary,
            team_comp_gap=payload.team_comp_gap,
            recommendations=payload.recommendations,
            role=role,
            provider_used=llm_result.provider_id,
            model_used=llm_result.model_used,
            usage=llm_result.usage,
            failover_events=failovers,
            data_sources={
                "riot_profile": profile.data_source,
                "opgg_stats": opgg_source,
                "ddragon_patch": self.ddragon.patch,
                "draft_source": draft.source,
            },
            opgg_ranking_priority=self.opgg.ranking_priority,
            evaluated_candidates_count=evaluated_count,
            board_picks_considered={
                "allies_locked": allies_locked,
                "allies_hovered": allies_hovered,
                "enemies_revealed": enemy_champs,
                "bans": banned_champs,
            },
            compliance_verified=len(final_violations) == 0,
            compliance_notes=compliance_notes,
            latency_ms=latency_ms,
            auto_pushed=auto_pushed,
        )

    @staticmethod
    def _build_user_prompt(context: dict[str, Any], profile: PlayerProfile) -> str:
        # Include ALL available role/comfort candidates sorted strictly by OP.GG win rate first
        unavailable_low = {u.lower() for u in context["unavailable_champions"]}
        compact_meta = [
            {
                "champ": m["champion_name"],
                "wr": m["win_rate"],
                "wr_rank": m.get("win_rate_rank", 0),
                "pr": m["pick_rate"],
                "br": m["ban_rate"],
                "tier_ref": m["tier"],
                "strong_vs": [
                    f"{e['opponent']}({e['win_rate']}%)" for e in m.get("strong_against", [])
                ],
                "weak_vs": [
                    f"{e['opponent']}({e['win_rate']}%)" for e in m.get("weak_against", [])
                ],
                "synergy": [
                    f"{s['ally']}({s['win_rate']}%)" for s in m.get("synergies", [])
                ],
            }
            for m in context["lane_meta"]
            if m["champion_name"].lower() not in unavailable_low
        ]

        compact_personal = [
            {
                "champ": c["champion_name"],
                "games": c["games"],
                "wr": c["win_rate"],
                "kda": c["kda"],
                "streak": c["recent_streak"],
                "role": c.get("primary_role", ""),
            }
            for c in context["recent_champions"]
        ]

        compact_mastery = [
            {"champ": m["champion_name"], "lvl": m["mastery_level"], "pts": m["mastery_points"]}
            for m in context["masteries"]
        ]

        prompt_obj = {
            "task": (
                f"Recommend 4 diverse {context['turn_type'].upper()} options for {context['role']} "
                f"({context['my_side'].upper()} side). Prioritize champion counters, OP.GG patch win rate "
                "(over tier), and full 10-pick team synergy/comp balance FIRST; treat personal mastery "
                "and recent history strictly as a secondary tie-breaker."
            ),
            "priority_order": [
                "1. Counter matchups vs ALL revealed enemies & enemy threat answers",
                "2. OP.GG patch win rate (win rate > tier) & full-team synergy / comp balance",
                "3. Personal Riot mastery & recent match history (secondary tie-breaker only)",
            ],
            "opgg_ranking_priority": context["opgg_ranking_priority"],
            "full_draft_board": {
                "all_ally_picks_and_hovers": context["ally_board_slots"],
                "all_enemy_picks": context["enemy_board_slots"],
                "all_bans": context["banned_champions"],
                "strictly_unavailable_champions": context["unavailable_champions"],
                "allied_team_comp": context["team_comp_needs"],
                "enemy_team_threats": context["enemy_comp_threats"],
                "cross_role_enemy_weaknesses": context["enemy_board_weaknesses"],
                "cross_role_ally_synergies": context["ally_board_synergies"],
            },
            "all_available_candidates_sorted_by_opgg_win_rate": compact_meta,
            "player_mastery_tiebreaker": {
                "role": context["role"],
                "recent_win_rate": profile.recent_win_rate,
                "all_recent_champions": compact_personal,
                "all_masteries": compact_mastery,
            },
        }
        return json.dumps(prompt_obj, indent=2)
