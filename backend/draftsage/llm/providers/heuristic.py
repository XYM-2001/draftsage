"""Zero-token deterministic statistical Draft Engine (final resilient fallback).

Combines Riot Champion Mastery, recent personal match history win rate & form,
OP.GG win-rate-first patch statistics (preferring win rate over tier), full-board
cross-role counter deltas against ALL revealed enemy picks, synergies with ALL
ally picks & hovers, and both allied & enemy 5-champion composition profiles.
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
    quota_note = (
        "Always available locally with 0 AI tokens — ranks all candidates by OP.GG win rate, "
        "personal mastery, and full-board matchup & synergy coverage."
    )

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "Always ready (0 tokens, win-rate-first full-draft scoring).")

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
            model_used="draftsage-heuristic-v2",
            usage=TokenUsage(),
        )

    def _recommend_bans(self, context: dict[str, Any]) -> DraftRecommendationPayload:
        role = context.get("role", "MIDDLE")
        meta_stats: list[dict[str, Any]] = context.get("lane_meta", [])
        all_roles_meta: dict[str, list[dict[str, Any]]] = context.get("all_roles_meta", {})
        unavailable: set[str] = {c.lower() for c in context.get("unavailable_champions", [])}
        comfort_pool: list[str] = context.get("comfort_pool", [])
        ally_all: list[str] = context.get("ally_champions", [])
        ally_lower: set[str] = {c.lower() for c in ally_all}
        enemy_champs: list[str] = context.get("enemy_champions", [])
        ranking_priority: str = context.get("opgg_ranking_priority", "win_rate")
        min_pick_rate: float = float(context.get("opgg_min_pick_rate", 1.0) or 1.0)

        # Aggregate ALL candidate ban targets across the target role AND high-WR cross-role threats
        threat_scores: dict[str, dict[str, Any]] = {}

        def _ensure_entry(stat: dict[str, Any], same_role: bool) -> dict[str, Any]:
            name = stat["champion_name"]
            if name not in threat_scores:
                wr = float(stat.get("win_rate", 50.0))
                br = float(stat.get("ban_rate", 5.0))
                pr = float(stat.get("pick_rate", 5.0))
                tier = int(stat.get("tier", 3))
                eff_wr = wr
                sample_pen = 0.0
                if pr < min_pick_rate:
                    shrink = max(0.0, min(1.0, pr / max(min_pick_rate, 0.1)))
                    eff_wr = 50.0 + (wr - 50.0) * shrink * 0.5
                    sample_pen = -14.0
                # Strictly prefer OP.GG win rate over tier when ranking_priority == "win_rate"
                wr_weight = 10.5 if ranking_priority == "win_rate" else 5.0
                tier_weight = 0.25 if ranking_priority == "win_rate" else 3.2
                base = (eff_wr - 48.0) * wr_weight + br * 1.05 + pr * 0.5 + (4 - tier) * tier_weight + sample_pen
                if not same_role:
                    base *= 0.72  # cross-role bans still considered when they hard-counter allies
                threat_scores[name] = {
                    "stat": stat,
                    "score": base,
                    "ally_threats": [],
                    "counters_pool": [],
                    "synergy_denial": [],
                    "pool_bonus": 0.0,
                    "delta": 0.0,
                }
            return threat_scores[name]

        for stat in meta_stats:
            low = stat["champion_name"].lower()
            if low in unavailable or low in ally_lower:
                continue
            _ensure_entry(stat, same_role=True)

        # Prioritize high-win-rate threats across all roles that counter revealed/hovered allies or complete enemy combos
        for r_name, r_stats in all_roles_meta.items():
            for stat in r_stats:
                low = stat["champion_name"].lower()
                if low in unavailable or low in ally_lower:
                    continue
                for edge in stat.get("strong_against", []):
                    opp = edge["opponent"]
                    if opp.lower() in ally_lower:
                        entry = _ensure_entry(stat, same_role=(r_name == role))
                        delta = abs(float(edge.get("delta", 2.0)))
                        entry["score"] += delta * 5.0
                        entry["ally_threats"].append(
                            f"Counters ally {opp} ({edge['win_rate']}% WR)"
                        )
                        entry["delta"] = max(entry["delta"], delta)
                # Deny strong enemy combo pieces if enemy already revealed picks
                for syn in stat.get("synergies", []):
                    if any(e.lower() == syn["ally"].lower() for e in enemy_champs):
                        entry = _ensure_entry(stat, same_role=(r_name == role))
                        s_delta = abs(float(syn.get("synergy_delta", 2.0)))
                        entry["score"] += s_delta * 4.5
                        entry["synergy_denial"].append(
                            f"Denies {syn['ally']}+{stat['champion_name']} combo ({syn['win_rate']}% WR)"
                        )

        # Secondary tie-breaker: moderate boost for enemies countering the player's comfort pool (capped <= 9.0 pts)
        comfort_lower = {c.lower() for c in comfort_pool}
        for stat in meta_stats:
            if stat["champion_name"].lower() not in comfort_lower:
                continue
            for weak in stat.get("weak_against", []):
                opp = weak["opponent"]
                if opp.lower() in unavailable or opp.lower() in ally_lower:
                    continue
                delta = abs(float(weak.get("delta", -2.5)))
                opp_stat = next(
                    (m for m in meta_stats if m["champion_name"].lower() == opp.lower()),
                    {
                        "champion_name": opp,
                        "win_rate": round(100.0 - float(weak.get("win_rate", 47.0)), 1),
                        "win_rate_rank": 0,
                        "tier": 2,
                        "ban_rate": 10.0,
                        "pick_rate": 6.5,
                    },
                )
                entry = _ensure_entry(opp_stat, same_role=True)
                add_pts = min(9.0 - entry["pool_bonus"], delta * 2.6)
                if add_pts > 0:
                    entry["score"] += add_pts
                    entry["pool_bonus"] += add_pts
                entry["counters_pool"].append(
                    f"Counters your {stat['champion_name']} ({weak['win_rate']}% WR)"
                )
                entry["delta"] = max(entry["delta"], delta)

        ranked = sorted(threat_scores.values(), key=lambda x: x["score"], reverse=True)
        recs: list[ChampionRecommendation] = []
        for idx, item in enumerate(ranked[:4], start=1):
            stat = item["stat"]
            name = stat["champion_name"]
            wr = float(stat.get("win_rate", 51.0))
            wr_rank = int(stat.get("win_rate_rank", 0) or 0)
            tier = int(stat.get("tier", 2) or 2)
            ally_threats = list(dict.fromkeys(item["ally_threats"]))
            pool_threats = list(dict.fromkeys(item["counters_pool"]))
            synergy_denials = list(dict.fromkeys(item["synergy_denial"]))
            all_threats = [*ally_threats, *pool_threats]

            stat_role = str(stat.get("role") or role).upper()
            wr_label = f"{wr:.1f}% OP.GG WR" + (f" (#{wr_rank} in {stat_role})" if wr_rank else "")
            if ally_threats:
                tag = "Team Counter Ban"
                rationale = (
                    f"{name} holds {wr_label} and directly punishes your team draft ({'; '.join(ally_threats[:2])})."
                )
            elif synergy_denials:
                tag = "Combo Denial Ban"
                rationale = (
                    f"{name} holds {wr_label} and completes a dangerous enemy pairing ({synergy_denials[0]})."
                )
            elif wr >= 52.3:
                tag = "Top Win-Rate Ban"
                rationale = (
                    f"{name} leads {role} with {wr_label} ({stat.get('ban_rate', 8.0)}% BR), "
                    f"outperforming lower-WR popularity picks in actual match outcomes."
                )
            elif pool_threats:
                tag = "Pool Protector Ban"
                rationale = (
                    f"{name} holds {wr_label} and threatens your personal pool ({'; '.join(pool_threats[:2])})."
                )
            else:
                tag = "High-Threat Ban"
                rationale = (
                    f"{name} combines {wr_label} with {stat.get('ban_rate', 10.0)}% ban rate "
                    f"and {stat.get('pick_rate', 8.0)}% pick rate."
                )

            conf = int(max(64, min(97, round(54 + item["score"] * 0.42))))
            recs.append(
                ChampionRecommendation(
                    rank=idx,
                    champion_name=name,
                    tag=tag,
                    confidence_score=conf,
                    meta_win_rate=wr,
                    win_rate_rank=wr_rank,
                    opgg_tier=tier,
                    matchup_delta=round(float(item["delta"]), 1),
                    rationale=rationale,
                    counter_notes=all_threats[:3]
                    or [f"{wr_label} · {stat.get('pick_rate', 7.0)}% PR"],
                    synergy_notes=synergy_denials[:2]
                    or [f"Protects {', '.join((comfort_pool + ally_all)[:3]) or 'your squad'}"],
                    tradeoff="Leaves alternative high-WR lane threats open; ban whichever disrupts your planned pick most.",
                )
            )

        return DraftRecommendationPayload(
            turn_type="ban",
            strategic_summary=(
                f"Win-rate-first ban analysis for {role} across {len(threat_scores)} candidates, "
                f"protecting your pool and all {len(ally_all)} allied hovers/picks."
            ),
            team_comp_gap=context.get(
                "team_comp_gap", "Early ban phase — eliminate highest win-rate counters to your team."
            ),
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
        enemy_comp: dict[str, Any] = context.get("enemy_comp_threats", {})
        enemy_threats: set[str] = set(enemy_comp.get("threat_tags", []))
        enemy_weaknesses: dict[str, list[dict[str, Any]]] = context.get("enemy_board_weaknesses", {})
        ally_synergies_board: dict[str, list[dict[str, Any]]] = context.get("ally_board_synergies", {})
        needed_dmg = comp_needs.get("needed_damage_type", "")
        needs_engage = bool(comp_needs.get("needs_engage", False))
        needs_frontline = int(comp_needs.get("picked_count", 0)) >= 3 and int(comp_needs.get("tank_count", 0)) == 0
        champ_traits: dict[str, dict[str, Any]] = context.get("champion_traits", {})
        ranking_priority: str = context.get("opgg_ranking_priority", "win_rate")
        min_pick_rate: float = float(context.get("opgg_min_pick_rate", 1.0) or 1.0)

        scored: list[dict[str, Any]] = []
        for stat in meta_stats:
            name = stat["champion_name"]
            low = name.lower()
            if low in unavailable:
                continue

            meta_wr = float(stat.get("win_rate", 50.0))
            meta_pr = float(stat.get("pick_rate", 5.0))
            wr_rank = int(stat.get("win_rate_rank", 0) or 0)
            tier = int(stat.get("tier", 3) or 3)
            rec = recent_map.get(low)
            mast = mastery_map.get(low)

            personal_wr = float(rec["win_rate"]) if rec else None
            personal_games = int(rec["games"]) if rec else 0
            mastery_pts = int(mast["mastery_points"]) if mast else 0

            # 1. Counter score against ALL revealed enemies (direct lane + cross-role enemy picks)
            counter_delta = 0.0
            counter_notes: list[str] = []
            seen_enemy_edges: set[str] = set()

            for edge in stat.get("strong_against", []):
                opp_low = edge["opponent"].lower()
                if any(e.lower() == opp_low for e in enemy_champs):
                    seen_enemy_edges.add(opp_low)
                    d = float(edge.get("delta", 2.0))
                    counter_delta += d
                    counter_notes.append(
                        f"Strong vs {edge['opponent']} ({edge['win_rate']}% WR, +{d:.1f}%)"
                    )
            for edge in stat.get("weak_against", []):
                opp_low = edge["opponent"].lower()
                if any(e.lower() == opp_low for e in enemy_champs):
                    seen_enemy_edges.add(opp_low)
                    d = float(edge.get("delta", -2.5))
                    counter_delta += d
                    counter_notes.append(
                        f"Caution vs {edge['opponent']} ({edge['win_rate']}% WR, {d:.1f}%)"
                    )

            # Reverse lookup: check ALL enemy picks' OP.GG weak_against lists across all roles
            for enemy_name, weaknesses in enemy_weaknesses.items():
                if enemy_name.lower() in seen_enemy_edges:
                    continue
                for w in weaknesses:
                    if w["opponent"].lower() == low:
                        d = abs(float(w.get("delta", 2.2)))
                        cand_wr = round(100.0 - float(w.get("win_rate", 47.5)), 1)
                        counter_delta += d
                        seen_enemy_edges.add(enemy_name.lower())
                        counter_notes.append(
                            f"Counters enemy {enemy_name} ({cand_wr}% WR, +{d:.1f}%)"
                        )

            # 2. Synergy score with ALL revealed & hovered allies across all roles
            synergy_delta = 0.0
            synergy_notes: list[str] = []
            seen_ally_edges: set[str] = set()
            for syn in stat.get("synergies", []):
                ally_low = syn["ally"].lower()
                if any(a.lower() == ally_low for a in ally_champs):
                    seen_ally_edges.add(ally_low)
                    sd = float(syn.get("synergy_delta", 2.0))
                    synergy_delta += sd
                    synergy_notes.append(
                        f"Pairs with {syn['ally']} ({syn['win_rate']}% duo WR)"
                    )
            for ally_name, ally_syns in ally_synergies_board.items():
                if ally_name.lower() in seen_ally_edges:
                    continue
                for s in ally_syns:
                    if s["ally"].lower() == low:
                        sd = float(s.get("synergy_delta", 2.0))
                        synergy_delta += sd
                        seen_ally_edges.add(ally_name.lower())
                        synergy_notes.append(
                            f"Synergizes with {ally_name} ({s['win_rate']}% duo WR)"
                        )

            # 3. Full 10-pick Team Comp & Enemy Threat Response
            traits_info = champ_traits.get(low, {})
            dmg = traits_info.get("damage_type", "")
            traits = set(traits_info.get("traits", []))
            comp_bonus = 0.0

            if needed_dmg and dmg == needed_dmg:
                comp_bonus += 7.0
                synergy_notes.append(f"Balances allied team with {needed_dmg} damage")
            if needs_engage and "engage" in traits:
                comp_bonus += 6.0
                synergy_notes.append("Provides primary engage your comp lacks")
            if needs_frontline and traits.intersection({"tank", "frontline"}):
                comp_bonus += 5.0
                synergy_notes.append("Anchors frontline for squishy allies")

            if "Heavy AD" in enemy_threats and traits.intersection({"anti_ad", "tank"}):
                comp_bonus += 8.5
                counter_notes.append("Punishes enemy Heavy AD comp with armor scaling")
            if "Heavy AP" in enemy_threats and "anti_ap" in traits:
                comp_bonus += 8.5
                counter_notes.append("Neutralizes enemy Heavy AP damage profile")
            if "Multi-Tank" in enemy_threats and traits.intersection({"anti_tank", "hypercarry", "scaling"}):
                comp_bonus += 6.5
                counter_notes.append("Shreds enemy Multi-Tank frontline in teamfights")
            if ("Heavy Dive/Mobility" in enemy_threats or "Assassin Threat" in enemy_threats) and traits.intersection(
                {"anti_dash", "anti_dive", "anti_assassin", "peel"}
            ):
                comp_bonus += 7.5
                counter_notes.append("Shuts down enemy dive/mobility picks across all lanes")

            # 4. Personal Riot Mastery & Recent Form (strictly secondary tie-breaker, capped <= 8.5 pts)
            # Never overrides stronger counter matchups, significantly higher OP.GG win rates, or key comp answers.
            comfort_score = 0.0
            if personal_games >= 3 and personal_wr is not None:
                form_bonus = (personal_wr - 50.0) * 0.25 + min(personal_games, 15) * 0.12
                comfort_score += max(-2.5, min(5.0, form_bonus))
            if mastery_pts >= 50_000:
                comfort_score += min(mastery_pts / 100_000.0, 3.5)
            comfort_score = max(-2.5, min(8.5, comfort_score))

            # 5. OP.GG Win Rate STRICTLY prioritized over Tier (with Bayesian low-sample PR shrinkage)
            effective_wr = meta_wr
            sample_penalty = 0.0
            if meta_pr < min_pick_rate and personal_games < 3:
                shrink = max(0.0, min(1.0, meta_pr / max(min_pick_rate, 0.1)))
                effective_wr = 50.0 + (meta_wr - 50.0) * shrink * 0.5
                sample_penalty = -18.0

            if ranking_priority == "win_rate":
                meta_score = (effective_wr - 49.0) * 8.8 + (4 - tier) * 0.25
            else:
                meta_score = (effective_wr - 49.0) * 4.5 + (4 - tier) * 2.8

            total = (
                46.0
                + meta_score
                + sample_penalty
                + counter_delta * 5.8
                + synergy_delta * 4.2
                + comp_bonus
                + comfort_score
            )

            # Assign primary strategic archetype tag (Counter -> Top Win Rate -> Synergy -> Comfort tie-breaker)
            if counter_delta >= 2.0 and meta_wr >= 51.0:
                tag = "Hard Counter"
            elif wr_rank in {1, 2, 3} and meta_wr >= 52.3:
                tag = "Top Win Rate"
            elif synergy_delta >= 2.0 or comp_bonus >= 6.0:
                tag = "Team Synergy"
            elif counter_delta >= 1.5:
                tag = "Hard Counter"
            elif comfort_score >= 4.5 and meta_wr >= 50.8 and counter_delta >= -0.5:
                tag = "Comfort + Meta"
            else:
                tag = "Blind-Safe Flex"

            scored.append(
                {
                    "name": name,
                    "tag": tag,
                    "score": total,
                    "meta_wr": meta_wr,
                    "wr_rank": wr_rank,
                    "tier": tier,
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

        scored.sort(key=lambda x: (x["score"], x["meta_wr"]), reverse=True)

        # Pick top 4 with smart diversity: promote diverse archetypes ONLY within a competitive quality band
        # so high-WR top picks are never displaced by weak 50% baseline picks.
        chosen: list[dict[str, Any]] = []
        used_tags: set[str] = set()
        if scored:
            chosen.append(scored[0])
            used_tags.add(scored[0]["tag"])

        remaining = scored[1:]
        while len(chosen) < 4 and remaining:
            best_next = remaining[0]
            # Look for a diverse-tag candidate within 10 points of the best remaining option
            diverse_cand = next(
                (
                    c
                    for c in remaining
                    if c["tag"] not in used_tags
                    and (best_next["score"] - c["score"]) <= 10.0
                    and c["meta_wr"] >= 50.5
                ),
                None,
            )
            pick_item = diverse_cand or best_next
            # If picking another high-scoring item with a duplicate tag, refine its badge to reflect its secondary edge
            if pick_item["tag"] in used_tags:
                if pick_item["wr_rank"] in {1, 2, 3} and "Top Win Rate" not in used_tags:
                    pick_item["tag"] = "Top Win Rate"
                elif pick_item["synergy_delta"] >= 2.0 and "Team Synergy" not in used_tags:
                    pick_item["tag"] = "Team Synergy"
                elif pick_item["personal_games"] >= 4 and "Comfort + Meta" not in used_tags:
                    pick_item["tag"] = "Comfort + Meta"
            chosen.append(pick_item)
            used_tags.add(pick_item["tag"])
            remaining = [c for c in remaining if c is not pick_item]

        recs: list[ChampionRecommendation] = []
        for idx, item in enumerate(chosen[:4], start=1):
            parts: list[str] = []
            wr_label = f"{item['meta_wr']:.1f}% OP.GG {role} WR" + (
                f" (#{item['wr_rank']} in role)" if item["wr_rank"] else ""
            )
            parts.append(wr_label)
            if item["counter_delta"] > 0:
                parts.append(f"+{item['counter_delta']}% aggregate counter edge vs enemy picks")
            if item["synergy_delta"] > 0:
                parts.append(f"+{item['synergy_delta']}% synergy lift with allies")
            if item["personal_games"] > 0 and item["personal_wr"] is not None:
                parts.append(
                    f"bonus comfort ({item['personal_wr']}% WR over {item['personal_games']} games, "
                    f"{item['mastery_pts']:,} mastery pts)"
                )

            tradeoff = (
                "Slower early lane tempo; track jungle pathing until first item spike."
                if "scaling" in item["traits"]
                else (
                    "Demands proactive mid-game skirmish execution to convert early pressure."
                    if "early" in item["traits"] or "assassin" in item["traits"]
                    else "Balanced lane/teamfight profile; tune defensive rune shard to primary lane threat."
                )
            )

            recs.append(
                ChampionRecommendation(
                    rank=idx,
                    champion_name=item["name"],
                    tag=item["tag"],
                    confidence_score=int(max(62, min(98, round(item["score"])))),
                    meta_win_rate=item["meta_wr"],
                    win_rate_rank=item["wr_rank"],
                    opgg_tier=item["tier"],
                    matchup_delta=item["counter_delta"],
                    personal_win_rate=item["personal_wr"],
                    personal_games=item["personal_games"],
                    mastery_points=item["mastery_pts"],
                    rationale="Combines " + ", ".join(parts) + ".",
                    synergy_notes=item["synergy_notes"][:3]
                    or [f"Flexible fit alongside {', '.join(ally_champs[:3]) or 'current comp'}"],
                    counter_notes=item["counter_notes"][:3]
                    or [f"Solid matchup spread into {', '.join(enemy_champs[:3]) or 'blind draft'}"],
                    tradeoff=tradeoff,
                )
            )

        enemy_desc = ", ".join(enemy_champs) if enemy_champs else "unrevealed opponents"
        ally_desc = ", ".join(ally_champs) if ally_champs else "your team"
        return DraftRecommendationPayload(
            turn_type="pick",
            strategic_summary=(
                f"Win-rate-first pick analysis for {role} evaluating {len(scored)} candidates "
                f"against all enemy picks ({enemy_desc}) and allied picks ({ally_desc})."
            ),
            team_comp_gap=context.get(
                "team_comp_gap", "Balanced damage profile and reliable engage."
            ),
            recommendations=recs,
        )
