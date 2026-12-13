"""Zero-token deterministic statistical Draft Engine (final resilient fallback).

Combines Riot Champion Mastery, recent personal match history win rate & form,
OP.GG patch win/pick/ban rates, enemy counter deltas, ally synergies, and team
composition balance (AD/AP damage profile, frontline/engage/peel) so players
ALWAYS receive 4 diverse, data-grounded Ban/Pick choices even if all cloud AI
quotas are exhausted mid-draft.
"""

from __future__ import annotations

from typing import Any

from draftsage.llm.providers.base import LLMCallResult, LLMProvider
from draftsage.llm.schemas import (
    ChampionRecommendation,
    DraftRecommendationPayload,
    TokenUsage,
)


class StatisticalFallbackProvider(LLMProvider):
    provider_id = "statistical_fallback"
    display_name = "Statistical Draft Engine (Zero-Token Fallback)"
    quota_note = "Always available locally with 0 AI tokens — scores mastery, recent form, OP.GG meta, counters, and team comp."

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "Always ready (0 tokens, deterministic Riot + OP.GG scoring).")

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        turn_type = context.get("turn_type", "pick")
        if turn_type == "ban":
            payload = self._recommend_bans(context)
        else:
            payload = self._recommend_picks(context)
        return LLMCallResult(
            payload=payload,
            provider_id=self.provider_id,
            model_used="draftsage-heuristic-v1",
            usage=TokenUsage(),
        )

    def _recommend_bans(self, context: dict[str, Any]) -> DraftRecommendationPayload:
        role = context.get("role", "MIDDLE")
        meta_stats: list[dict[str, Any]] = context.get("lane_meta", [])
        unavailable: set[str] = {c.lower() for c in context.get("unavailable_champions", [])}
        comfort_pool: list[str] = context.get("comfort_pool", [])
        ally_hovers: set[str] = {c.lower() for c in context.get("ally_champions", [])}

        # Identify which champions hard-counter the user's top comfort picks
        threat_scores: dict[str, dict[str, Any]] = {}
        for stat in meta_stats:
            name = stat["champion_name"]
            low = name.lower()
            if low in unavailable or low in ally_hovers:
                continue
            wr = float(stat.get("win_rate", 50.0))
            br = float(stat.get("ban_rate", 5.0))
            pr = float(stat.get("pick_rate", 5.0))
            score = (wr - 48.0) * 6.5 + br * 1.15 + pr * 0.75
            threat_scores[name] = {
                "stat": stat,
                "score": score,
                "counters_my_pool": [],
                "delta": 0.0,
            }

        # Boost enemies that directly counter the user's comfort pool
        for stat in meta_stats:
            if stat["champion_name"] not in comfort_pool[:4]:
                continue
            for weak in stat.get("weak_against", []):
                opp = weak["opponent"]
                if opp.lower() in unavailable or opp.lower() in ally_hovers:
                    continue
                delta = abs(float(weak.get("delta", -2.5)))
                if opp not in threat_scores:
                    threat_scores[opp] = {
                        "stat": {
                            "champion_name": opp,
                            "win_rate": round(100.0 - float(weak.get("win_rate", 47.0)), 1),
                            "ban_rate": 10.0,
                            "pick_rate": 7.0,
                        },
                        "score": 52.0,
                        "counters_my_pool": [],
                        "delta": 0.0,
                    }
                threat_scores[opp]["score"] += delta * 6.5
                threat_scores[opp]["counters_my_pool"].append(
                    f"Counters your {stat['champion_name']} ({weak['win_rate']}% WR)"
                )
                threat_scores[opp]["delta"] = max(threat_scores[opp]["delta"], delta)

        ranked = sorted(threat_scores.values(), key=lambda x: x["score"], reverse=True)
        recs: list[ChampionRecommendation] = []
        for idx, item in enumerate(ranked[:4], start=1):
            stat = item["stat"]
            name = stat["champion_name"]
            pool_threats = item["counters_my_pool"]
            if pool_threats:
                tag = "Pool Protector Ban"
                rationale = (
                    f"{name} directly threatens your comfort pool ({'; '.join(pool_threats[:2])}) "
                    f"while holding a {stat.get('win_rate', 51.0)}% OP.GG win rate in {role}."
                )
            elif float(stat.get("ban_rate", 0)) >= 13.0:
                tag = "High-Threat Ban"
                rationale = (
                    f"{name} carries a {stat.get('ban_rate', 14.0)}% ban rate and "
                    f"{stat.get('win_rate', 51.5)}% OP.GG win rate, making it a high-priority meta threat."
                )
            else:
                tag = "Meta Denial Ban"
                rationale = (
                    f"{name} is a strong Tier-{stat.get('tier', 1)} {role} contender "
                    f"({stat.get('win_rate', 51.2)}% WR, {stat.get('pick_rate', 8.0)}% PR) that snowballs early."
                )
            conf = int(max(62, min(97, round(58 + item["score"] * 0.48))))
            recs.append(
                ChampionRecommendation(
                    rank=idx,
                    champion_name=name,
                    tag=tag,
                    confidence_score=conf,
                    meta_win_rate=float(stat.get("win_rate", 51.0)),
                    matchup_delta=round(float(item["delta"]), 1),
                    rationale=rationale,
                    counter_notes=pool_threats or [f"High {role} presence ({stat.get('pick_rate', 8.0)}% pick rate)"],
                    synergy_notes=[f"Protects allies and keeps {', '.join(comfort_pool[:2]) or 'your pool'} open"],
                    tradeoff="Leaves other high-presence flex picks open; prioritize based on your intended blind pick.",
                )
            )

        return DraftRecommendationPayload(
            turn_type="ban",
            strategic_summary=(
                f"Ban-phase analysis for {role} protecting your comfort pool "
                f"({', '.join(comfort_pool[:3]) or 'role meta'}) against top OP.GG threats."
            ),
            team_comp_gap=context.get("team_comp_gap", "Early ban phase — protect lane priority and blind picks."),
            recommendations=recs,
        )

    def _recommend_picks(self, context: dict[str, Any]) -> DraftRecommendationPayload:
        role = context.get("role", "MIDDLE")
        meta_stats: list[dict[str, Any]] = context.get("lane_meta", [])
        unavailable: set[str] = {c.lower() for c in context.get("unavailable_champions", [])}
        enemy_champs: list[str] = context.get("enemy_champions", [])
        ally_champs: list[str] = context.get("ally_champions", [])
        recent_map: dict[str, dict[str, Any]] = {
            c["champion_name"].lower(): c for c in context.get("recent_champions", [])
        }
        mastery_map: dict[str, dict[str, Any]] = {
            c["champion_name"].lower(): c for c in context.get("masteries", [])
        }
        comp_needs: dict[str, Any] = context.get("team_comp_needs", {})
        needed_dmg = comp_needs.get("needed_damage_type", "")
        needs_engage = bool(comp_needs.get("needs_engage", False))
        champ_traits: dict[str, dict[str, Any]] = context.get("champion_traits", {})

        scored: list[dict[str, Any]] = []
        for stat in meta_stats:
            name = stat["champion_name"]
            low = name.lower()
            if low in unavailable:
                continue

            meta_wr = float(stat.get("win_rate", 50.0))
            rec = recent_map.get(low)
            mast = mastery_map.get(low)

            personal_wr = float(rec["win_rate"]) if rec else None
            personal_games = int(rec["games"]) if rec else 0
            mastery_pts = int(mast["mastery_points"]) if mast else 0

            # Counter score vs revealed enemies
            counter_delta = 0.0
            counter_notes: list[str] = []
            for edge in stat.get("strong_against", []):
                if any(e.lower() == edge["opponent"].lower() for e in enemy_champs):
                    counter_delta += float(edge.get("delta", 2.0))
                    counter_notes.append(
                        f"Strong vs {edge['opponent']} ({edge['win_rate']}% WR, +{edge['delta']}%)"
                    )
            for edge in stat.get("weak_against", []):
                if any(e.lower() == edge["opponent"].lower() for e in enemy_champs):
                    counter_delta += float(edge.get("delta", -2.5))
                    counter_notes.append(
                        f"Caution vs {edge['opponent']} ({edge['win_rate']}% WR, {edge['delta']}%)"
                    )

            # Synergy score with revealed allies
            synergy_delta = 0.0
            synergy_notes: list[str] = []
            for syn in stat.get("synergies", []):
                if any(a.lower() == syn["ally"].lower() for a in ally_champs):
                    synergy_delta += float(syn.get("synergy_delta", 2.0))
                    synergy_notes.append(
                        f"Pairs well with {syn['ally']} ({syn['win_rate']}% duo WR)"
                    )

            # Comp fit bonus (AD/AP balance & engage)
            traits_info = champ_traits.get(low, {})
            dmg = traits_info.get("damage_type", "")
            traits = set(traits_info.get("traits", []))
            comp_bonus = 0.0
            if needed_dmg and dmg == needed_dmg:
                comp_bonus += 6.0
                synergy_notes.append(f"Balances team damage with {needed_dmg} threat")
            if needs_engage and "engage" in traits:
                comp_bonus += 5.0
                synergy_notes.append("Adds primary teamfight engage your draft lacks")

            # Comfort & Mastery score
            comfort_score = 0.0
            if personal_games >= 3 and personal_wr is not None:
                comfort_score += (personal_wr - 48.0) * 0.9 + min(personal_games, 15) * 0.7
            if mastery_pts >= 50_000:
                comfort_score += min(mastery_pts / 40_000.0, 8.0)

            meta_score = (meta_wr - 49.0) * 4.2 + (4 - int(stat.get("tier", 2))) * 2.5
            total = 55.0 + meta_score + counter_delta * 4.5 + synergy_delta * 3.5 + comfort_score + comp_bonus

            # Assign diverse strategic archetype tag
            if counter_delta >= 2.2:
                tag = "Hard Counter"
            elif comfort_score >= 11.0:
                tag = "Comfort + Meta"
            elif synergy_delta >= 2.0 or comp_bonus >= 5.0:
                tag = "Team Synergy"
            else:
                tag = "Blind-Safe Flex"

            scored.append(
                {
                    "name": name,
                    "tag": tag,
                    "score": total,
                    "meta_wr": meta_wr,
                    "counter_delta": round(counter_delta, 1),
                    "synergy_delta": round(synergy_delta, 1),
                    "personal_wr": personal_wr,
                    "personal_games": personal_games,
                    "mastery_pts": mastery_pts,
                    "counter_notes": counter_notes,
                    "synergy_notes": synergy_notes,
                    "traits": traits,
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)

        # Ensure diversity across top 4 picks (mix of comfort, counter, synergy, safe)
        chosen: list[dict[str, Any]] = []
        used_tags: set[str] = set()
        for item in scored:
            if len(chosen) >= 4:
                break
            if item["tag"] not in used_tags or len(chosen) >= 3:
                chosen.append(item)
                used_tags.add(item["tag"])
        for item in scored:
            if len(chosen) >= 4:
                break
            if item not in chosen:
                chosen.append(item)

        recs: list[ChampionRecommendation] = []
        for idx, item in enumerate(chosen[:4], start=1):
            parts: list[str] = []
            if item["personal_games"] > 0 and item["personal_wr"] is not None:
                parts.append(
                    f"You hold a {item['personal_wr']}% WR across {item['personal_games']} recent games "
                    f"({item['mastery_pts']:,} mastery pts)"
                )
            parts.append(f"{item['meta_wr']}% OP.GG {role} win rate")
            if item["counter_delta"] > 0:
                parts.append(f"+{item['counter_delta']}% counter edge into revealed enemies")
            if item["synergy_delta"] > 0:
                parts.append(f"+{item['synergy_delta']}% synergy lift with allies")

            tradeoff = (
                "Lower lane agency early if enemy jungler camps; track river vision."
                if "scaling" in item["traits"]
                else (
                    "Requires clean execution in mid-game skirmishes to maintain tempo lead."
                    if "early" in item["traits"] or "assassin" in item["traits"]
                    else "Balanced lane/teamfight profile; adjust rune shard for enemy lane damage."
                )
            )

            recs.append(
                ChampionRecommendation(
                    rank=idx,
                    champion_name=item["name"],
                    tag=item["tag"],
                    confidence_score=int(max(60, min(97, round(item["score"])))),
                    meta_win_rate=item["meta_wr"],
                    matchup_delta=item["counter_delta"],
                    personal_win_rate=item["personal_wr"],
                    personal_games=item["personal_games"],
                    mastery_points=item["mastery_pts"],
                    rationale=". ".join(parts) + ".",
                    synergy_notes=item["synergy_notes"] or [f"Flexible fit alongside {', '.join(ally_champs[:2]) or 'current comp'}"],
                    counter_notes=item["counter_notes"] or [f"Solid neutral lane into {', '.join(enemy_champs[:2]) or 'blind matchup'}"],
                    tradeoff=tradeoff,
                )
            )

        return DraftRecommendationPayload(
            turn_type="pick",
            strategic_summary=(
                f"Pick-phase read for {role}: weighing your comfort pool against "
                f"{', '.join(enemy_champs) or 'unrevealed opponents'} and syncing with "
                f"{', '.join(ally_champs) or 'your team'}."
            ),
            team_comp_gap=context.get("team_comp_gap", "Balanced damage profile and reliable engage."),
            recommendations=recs,
        )
