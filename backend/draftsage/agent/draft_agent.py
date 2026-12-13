"""AI Draft Advisor Agent combining Riot personal history, OP.GG MCP meta, and LLM failover."""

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
from draftsage.services.opgg_mcp import OpggMcpClient
from draftsage.services.riot_api import PlayerProfile

logger = logging.getLogger(__name__)

DRAFT_SYSTEM_INSTRUCTION = """You are DraftSage, a Riot-compliant League of Legends Draft & Ban/Pick tactical analyst.

CORE RIOT COMPLIANCE & ANALYTICAL RULES:
1. NEVER dictate a single mandatory champion. ALWAYS return 3 to 5 distinct, diverse champion recommendations spanning strategic angles (e.g., Comfort + Meta, Hard Counter, Team Synergy, Blind-Safe Flex for picks; Pool Protector Ban, High-Threat Ban, Meta Denial Ban for bans) AND explicitly explain each option's tradeoff so the player makes the final decision.
2. NEVER recommend a champion that is already banned or locked in this draft.
3. Ground EVERY recommendation in the provided concrete numbers:
   - User's personal Riot Champion Mastery & recent Match History win rate / KDA / games played.
   - Latest OP.GG meta tier, win rate, pick/ban rate, counter matchup deltas vs revealed enemies, and synergy win rates with revealed allies.
   - Allied team composition needs (AD vs AP damage balance, frontline/engage, peel).
4. NEVER reference hidden teammates' identities, NEVER mention estimated MMR/ELO, NEVER reference Arena Augment win rates, and NEVER suggest dodging.
5. Keep rationales sharp, scannable, and tactical (1-2 sentences each) — the user is actively in a 30-second draft clock.
"""


class DraftAdvisorAgent:
    """Orchestrates Riot personal data + OP.GG MCP meta + configurable LLMRouter."""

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
        """Generate Riot-compliant Ban or Pick recommendations for the active draft state."""
        t0 = time.perf_counter()
        role = (draft.local_role or profile.primary_role or "MIDDLE").upper()
        turn_type = turn_override or draft.turn_action_type or "pick"
        if turn_type not in {"ban", "pick"}:
            turn_type = "pick"

        # 1. Gather OP.GG lane meta stats
        lane_meta = await self.opgg.get_lane_meta(role)
        opgg_source = lane_meta[0].data_source if lane_meta else "offline_meta_snapshot"

        # 2. Enrich top comfort/enemy matchup analysis concurrently if available
        ally_champs = [
            s.champion_name or s.intent_champion_name
            for s in draft.my_team
            if not s.is_self and (s.champion_name or s.intent_champion_name)
        ]
        enemy_champs = [
            s.champion_name for s in draft.their_team if s.champion_name
        ]
        banned_champs = [
            b.champion_name for b in (*draft.my_bans, *draft.their_bans) if b.champion_name
        ]
        unavailable = set(banned_champs) | {
            s.champion_name for s in (*draft.my_team, *draft.their_team) if s.champion_name
        }

        # Build champion trait map for team-comp reasoning
        trait_map: dict[str, dict[str, Any]] = {}
        for stat in lane_meta:
            info = self.ddragon.get_by_name(stat.champion_name)
            if info:
                trait_map[stat.champion_name.lower()] = {
                    "damage_type": info.damage_type,
                    "traits": list(info.traits),
                }

        context: dict[str, Any] = {
            "turn_type": turn_type,
            "role": role,
            "my_side": draft.my_side,
            "ally_champions": ally_champs,
            "enemy_champions": enemy_champs,
            "banned_champions": banned_champs,
            "unavailable_champions": sorted(unavailable),
            "comfort_pool": profile.comfort_pool,
            "masteries": [m.model_dump(mode="json") for m in profile.masteries[:10]],
            "recent_champions": [c.model_dump(mode="json") for c in profile.recent_champions[:10]],
            "lane_meta": [m.model_dump(mode="json") for m in lane_meta[:14]],
            "team_comp_needs": draft.team_comp.model_dump(mode="json"),
            "team_comp_gap": draft.team_comp.gap_summary,
            "champion_traits": trait_map,
        }

        user_prompt = self._build_user_prompt(context, profile)

        # 3. Route through configurable LLM provider chain (e.g. Antigravity -> Gemini API -> Fallback)
        llm_result, failovers = await self.router.route_recommendation(
            system_instruction=DRAFT_SYSTEM_INSTRUCTION,
            user_prompt=user_prompt,
            context=context,
        )
        payload = llm_result.payload
        payload.turn_type = turn_type  # type: ignore[assignment]

        # 4. Enforce Riot Compliance validation (no banned/picked champs, >= 3 diverse options)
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
            # Keep compliant LLM picks and backfill up to 4 options from deterministic engine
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

        # 5. Enrich recommendations with Data Dragon portraits + verified personal mastery/form numbers
        recent_lookup = {c.champion_name.lower(): c for c in profile.recent_champions}
        mastery_lookup = {m.champion_name.lower(): m for m in profile.masteries}
        meta_lookup = {m.champion_name.lower(): m for m in lane_meta}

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
            if low in meta_lookup and rec.meta_win_rate == 50.0:
                rec.meta_win_rate = meta_lookup[low].win_rate

        final_violations = validate_recommendation_bundle(
            recommendations=[r.model_dump() for r in payload.recommendations],
            unavailable_champion_names=unavailable,
            narrative_text=f"{payload.strategic_summary} {payload.team_comp_gap}",
        )
        if not final_violations:
            compliance_notes.append(
                f"Verified: {len(payload.recommendations)} diverse choices (>= {MIN_RECOMMENDATION_CHOICES}), "
                "lobby anonymized, zero client automation."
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
            compliance_verified=len(final_violations) == 0,
            compliance_notes=compliance_notes,
            latency_ms=latency_ms,
            auto_pushed=auto_pushed,
        )

    @staticmethod
    def _build_user_prompt(context: dict[str, Any], profile: PlayerProfile) -> str:
        compact_meta = [
            {
                "champ": m["champion_name"],
                "tier": m["tier"],
                "wr": m["win_rate"],
                "pr": m["pick_rate"],
                "br": m["ban_rate"],
                "strong_vs": [
                    f"{e['opponent']}({e['win_rate']}%)" for e in m.get("strong_against", [])[:4]
                ],
                "weak_vs": [
                    f"{e['opponent']}({e['win_rate']}%)" for e in m.get("weak_against", [])[:3]
                ],
                "synergy": [
                    f"{s['ally']}({s['win_rate']}%)" for s in m.get("synergies", [])[:4]
                ],
            }
            for m in context["lane_meta"][:12]
        ]

        compact_personal = [
            {
                "champ": c["champion_name"],
                "games": c["games"],
                "wr": c["win_rate"],
                "kda": c["kda"],
                "streak": c["recent_streak"],
            }
            for c in context["recent_champions"][:8]
        ]

        compact_mastery = [
            {"champ": m["champion_name"], "lvl": m["mastery_level"], "pts": m["mastery_points"]}
            for m in context["masteries"][:8]
        ]

        prompt_obj = {
            "task": f"Recommend 4 diverse {context['turn_type'].upper()} options for {context['role']} ({context['my_side'].upper()} side).",
            "player_summary": {
                "role": context["role"],
                "recent_win_rate": profile.recent_win_rate,
                "recent_pool": compact_personal,
                "top_mastery": compact_mastery,
            },
            "draft_board": {
                "allies_revealed_or_hovered": context["ally_champions"],
                "enemies_revealed": context["enemy_champions"],
                "already_banned": context["banned_champions"],
                "strictly_unavailable_champions": context["unavailable_champions"],
                "team_comp_analysis": context["team_comp_needs"],
            },
            "opgg_lane_meta": compact_meta,
        }
        return json.dumps(prompt_obj, indent=2)
