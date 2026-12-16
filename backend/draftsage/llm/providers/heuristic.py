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
    AramAugmentRecommendation,
    ChampionRecommendation,
    DraftRecommendationPayload,
    TokenUsage,
)


class StatisticalFallbackProvider(LLMProvider):
    provider_id = "statistical_fallback"
    display_name = "Statistical Draft Engine (Zero-Token Fallback)"
    quota_note = (
        "Always available locally with 0 AI tokens — ranks all candidates by OP.GG win rate, "
        "direct/predicted lane counters, duo & team synergy, and ARAM/Mayhem comp balance."
    )

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "Always ready (0 tokens, win-rate-first full-draft & ARAM/Mayhem scoring).")

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        game_mode = context.get("game_mode", "draft")
        turn_type = context.get("turn_type", "pick")
        if game_mode in {"aram", "aram_mayhem"}:
            payload = self._recommend_aram_picks(context)
        elif turn_type == "ban":
            payload = self._recommend_bans(context)
        else:
            payload = self._recommend_picks(context)
        return LLMCallResult(
            payload=payload,
            provider_id=self.provider_id,
            model_used="draftsage-heuristic-v3",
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
        enemy_strengths: dict[str, list[dict[str, Any]]] = context.get("enemy_board_strengths", {})
        predicted_weaknesses: dict[str, list[dict[str, Any]]] = context.get("predicted_enemy_weaknesses", {})
        predicted_strengths: dict[str, list[dict[str, Any]]] = context.get("predicted_enemy_strengths", {})
        ally_synergies_board: dict[str, list[dict[str, Any]]] = context.get("ally_board_synergies", {})
        lane_read: dict[str, Any] = context.get("lane_matchup_read", {})
        direct_enemy_opp = str(lane_read.get("enemy_lane_opponent", "") or "")
        direct_enemy_status = str(lane_read.get("enemy_lane_status", "") or "")
        enemy_lane_partner = str(lane_read.get("enemy_lane_partner", "") or "")
        ally_lane_partner = str(lane_read.get("ally_lane_partner", "") or "")
        is_bot_duo = bool(lane_read.get("is_bot_duo", role in {"BOTTOM", "UTILITY"}))
        predicted_opps: list[dict[str, Any]] = list(lane_read.get("predicted_lane_opponents") or [])

        direct_enemy_low = (
            direct_enemy_opp.lower()
            if direct_enemy_status in {"revealed_assigned", "revealed_inferred"} and direct_enemy_opp
            else ""
        )
        enemy_partner_low = enemy_lane_partner.lower() if (is_bot_duo and enemy_lane_partner) else ""
        ally_partner_low = ally_lane_partner.lower() if (is_bot_duo and ally_lane_partner) else ""
        predicted_weights: dict[str, float] = {}
        for idx_p, pred in enumerate(predicted_opps[:3]):
            pname = str(pred.get("champion", "") or "").lower()
            if pname:
                predicted_weights[pname] = 0.7 if idx_p == 0 else (0.45 if idx_p == 1 else 0.3)

        needed_dmg = comp_needs.get("needed_damage_type", "")
        skew_severity = str(comp_needs.get("damage_skew_severity", "") or "")
        needs_engage = bool(comp_needs.get("needs_engage", False))
        allies_picked = int(comp_needs.get("picked_count", len(ally_champs)))
        allies_ad = int(comp_needs.get("ad_count", 0))
        allies_pure_ad = int(comp_needs.get("pure_ad_count", allies_ad))
        allies_ap = int(comp_needs.get("ap_count", 0))
        allies_pure_ap = int(comp_needs.get("pure_ap_count", allies_ap))
        allies_tanks = int(comp_needs.get("tank_count", 0))
        allies_engage = int(comp_needs.get("engage_count", 0))
        allies_peel = int(comp_needs.get("peel_count", 0))
        allies_waveclear = int(comp_needs.get("waveclear_count", 0))
        allies_enchanters = int(comp_needs.get("enchanter_count", 0))
        allies_hypercarries = int(comp_needs.get("hypercarry_count", 0))

        # Infer critical/moderate damage skew even if caller passed partial comp_needs dict
        if not needed_dmg:
            if allies_pure_ap >= 3 or (allies_pure_ap >= 2 and allies_ad == 0):
                needed_dmg = "AD"
            elif allies_pure_ad >= 3 or (allies_ad >= 2 and allies_pure_ap == 0):
                needed_dmg = "AP"
        if not skew_severity and needed_dmg:
            if (needed_dmg == "AD" and (allies_pure_ap >= 3 or (allies_pure_ap >= 2 and allies_picked >= 3 and allies_ad == 0))) or (
                needed_dmg == "AP" and (allies_pure_ad >= 3 or (allies_ad >= 2 and allies_picked >= 3 and allies_pure_ap == 0))
            ):
                skew_severity = "critical"
            else:
                skew_severity = "moderate"

        needs_frontline = allies_picked >= 2 and allies_tanks == 0
        needs_waveclear = allies_picked >= 3 and allies_waveclear == 0
        ally_names_low = {a.lower() for a in ally_champs}
        has_ally_yasuo = "yasuo" in ally_names_low
        has_dive_or_assassin = bool(
            enemy_threats.intersection({"Heavy Dive/Mobility", "Assassin Threat", "Double Assassin"})
        )
        enemy_tanks = int(enemy_comp.get("tank_count", 0))
        has_multi_tank = "Multi-Tank" in enemy_threats or enemy_tanks >= 2

        champ_traits: dict[str, dict[str, Any]] = context.get("champion_traits", {})
        has_enemy_anti_ad = any(
            "anti_ad" in champ_traits.get(e.lower(), {}).get("traits", [])
            for e in enemy_champs
        )
        ally_partner_traits = set(champ_traits.get(ally_partner_low, {}).get("traits", [])) if ally_partner_low else set()
        ranking_priority: str = context.get("opgg_ranking_priority", "win_rate")
        min_pick_rate: float = float(context.get("opgg_min_pick_rate", 1.0) or 1.0)

        def _enemy_weight(enemy_low: str) -> tuple[float, str]:
            if direct_enemy_low and enemy_low == direct_enemy_low:
                return (1.45, f"lane {role}")
            if enemy_partner_low and enemy_low == enemy_partner_low:
                return (1.2, "enemy bot-lane")
            return (1.0, "")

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

            # 1. Counter score against ALL revealed enemies (with extra weight for direct lane opponent & enemy lane partner)
            counter_delta = 0.0
            weighted_counter_pts = 0.0
            counter_notes: list[str] = []
            seen_enemy_edges: set[str] = set()

            for edge in stat.get("strong_against", []):
                opp_low = edge["opponent"].lower()
                if any(e.lower() == opp_low for e in enemy_champs):
                    seen_enemy_edges.add(opp_low)
                    d = float(edge.get("delta", 2.0))
                    w_mult, w_label = _enemy_weight(opp_low)
                    counter_delta += d
                    weighted_counter_pts += d * w_mult
                    lbl = f" ({w_label})" if w_label else ""
                    counter_notes.append(
                        f"Counters {edge['opponent']}{lbl} ({edge['win_rate']}% WR, +{d:.1f}%)"
                    )
            for edge in stat.get("weak_against", []):
                opp_low = edge["opponent"].lower()
                if any(e.lower() == opp_low for e in enemy_champs):
                    seen_enemy_edges.add(opp_low)
                    d = float(edge.get("delta", -2.5))
                    w_mult, w_label = _enemy_weight(opp_low)
                    counter_delta += d
                    weighted_counter_pts += d * w_mult
                    lbl = f" ({w_label})" if w_label else ""
                    counter_notes.append(
                        f"Caution vs {edge['opponent']}{lbl} ({edge['win_rate']}% WR, {d:.1f}%)"
                    )

            # Reverse lookup: check ALL revealed enemies' live OP.GG weak_against & strong_against lists
            for enemy_name, weaknesses in enemy_weaknesses.items():
                e_low = enemy_name.lower()
                if e_low in seen_enemy_edges:
                    continue
                for w in weaknesses:
                    if w["opponent"].lower() == low:
                        d = abs(float(w.get("delta", 2.2)))
                        cand_wr = round(100.0 - float(w.get("win_rate", 47.5)), 1)
                        w_mult, w_label = _enemy_weight(e_low)
                        counter_delta += d
                        weighted_counter_pts += d * w_mult
                        seen_enemy_edges.add(e_low)
                        lbl = f" ({w_label})" if w_label else ""
                        counter_notes.append(
                            f"Counters enemy {enemy_name}{lbl} ({cand_wr}% WR, +{d:.1f}%)"
                        )
                        break

            for enemy_name, strengths in enemy_strengths.items():
                e_low = enemy_name.lower()
                if e_low in seen_enemy_edges:
                    continue
                for s_edge in strengths:
                    if s_edge["opponent"].lower() == low:
                        d = -abs(float(s_edge.get("delta", 2.0)))
                        cand_wr = round(100.0 - float(s_edge.get("win_rate", 52.0)), 1)
                        w_mult, w_label = _enemy_weight(e_low)
                        counter_delta += d
                        weighted_counter_pts += d * w_mult
                        seen_enemy_edges.add(e_low)
                        lbl = f" ({w_label})" if w_label else ""
                        counter_notes.append(
                            f"Countered by {enemy_name}{lbl} ({cand_wr}% WR, {d:.1f}%)"
                        )
                        break

            # 1B. Counter evaluation vs PREDICTED (guessed) enemy lane opponent when enemy hasn't revealed your lane yet!
            if not direct_enemy_low and predicted_weights:
                seen_pred_edges: set[str] = set()
                for edge in stat.get("strong_against", []):
                    opp_low = edge["opponent"].lower()
                    if opp_low in predicted_weights and opp_low not in seen_enemy_edges:
                        seen_pred_edges.add(opp_low)
                        pw = predicted_weights[opp_low]
                        d = float(edge.get("delta", 2.0))
                        counter_delta += round(d * pw, 2)
                        weighted_counter_pts += d * pw
                        counter_notes.append(
                            f"Counters guessed enemy {role} {edge['opponent']} ({edge['win_rate']}% WR, +{d:.1f}%)"
                        )
                for edge in stat.get("weak_against", []):
                    opp_low = edge["opponent"].lower()
                    if opp_low in predicted_weights and opp_low not in seen_enemy_edges:
                        seen_pred_edges.add(opp_low)
                        pw = predicted_weights[opp_low]
                        d = float(edge.get("delta", -2.2))
                        counter_delta += round(d * pw, 2)
                        weighted_counter_pts += d * pw
                        counter_notes.append(
                            f"Risk vs guessed enemy {role} {edge['opponent']} ({edge['win_rate']}% WR, {d:.1f}%)"
                        )
                for pname, weaknesses in predicted_weaknesses.items():
                    p_low = pname.lower()
                    if p_low in seen_pred_edges or p_low in seen_enemy_edges or p_low not in predicted_weights:
                        continue
                    for w in weaknesses:
                        if w["opponent"].lower() == low:
                            pw = predicted_weights[p_low]
                            d = abs(float(w.get("delta", 2.0)))
                            cand_wr = round(100.0 - float(w.get("win_rate", 47.5)), 1)
                            counter_delta += round(d * pw, 2)
                            weighted_counter_pts += d * pw
                            seen_pred_edges.add(p_low)
                            counter_notes.append(
                                f"Counters guessed enemy {role} {pname} ({cand_wr}% WR, +{d:.1f}%)"
                            )
                            break
                for pname, strengths in predicted_strengths.items():
                    p_low = pname.lower()
                    if p_low in seen_pred_edges or p_low in seen_enemy_edges or p_low not in predicted_weights:
                        continue
                    for s_edge in strengths:
                        if s_edge["opponent"].lower() == low:
                            pw = predicted_weights[p_low]
                            d = -abs(float(s_edge.get("delta", 2.0)))
                            cand_wr = round(100.0 - float(s_edge.get("win_rate", 52.0)), 1)
                            counter_delta += round(d * pw, 2)
                            weighted_counter_pts += d * pw
                            seen_pred_edges.add(p_low)
                            counter_notes.append(
                                f"Risk vs guessed enemy {role} {pname} ({cand_wr}% WR, {d:.1f}%)"
                            )
                            break

            # 2. Synergy score with ALL revealed & hovered allies (extra duo weight for Bot <-> Support!)
            synergy_delta = 0.0
            weighted_synergy_pts = 0.0
            synergy_notes: list[str] = []
            seen_ally_edges: set[str] = set()
            for syn in stat.get("synergies", []):
                ally_low = syn["ally"].lower()
                if any(a.lower() == ally_low for a in ally_champs):
                    seen_ally_edges.add(ally_low)
                    sd = float(syn.get("synergy_delta", 2.0))
                    is_duo = bool(ally_partner_low and ally_low == ally_partner_low)
                    s_mult = 1.65 if is_duo else 1.0
                    synergy_delta += sd
                    weighted_synergy_pts += sd * s_mult
                    prefix = "Bot+Sup Duo" if is_duo else "Pairs with"
                    synergy_notes.append(
                        f"{prefix} {syn['ally']} ({syn['win_rate']}% duo WR)"
                    )
            for ally_name, ally_syns in ally_synergies_board.items():
                a_low = ally_name.lower()
                if a_low in seen_ally_edges:
                    continue
                for s in ally_syns:
                    if s["ally"].lower() == low:
                        sd = float(s.get("synergy_delta", 2.0))
                        is_duo = bool(ally_partner_low and a_low == ally_partner_low)
                        s_mult = 1.65 if is_duo else 1.0
                        synergy_delta += sd
                        weighted_synergy_pts += sd * s_mult
                        seen_ally_edges.add(a_low)
                        prefix = "Bot+Sup Duo" if is_duo else "Synergizes with"
                        synergy_notes.append(
                            f"{prefix} {ally_name} ({s['win_rate']}% duo WR)"
                        )
                        break

            # 3. Full 10-Champion Team Comp Intelligence (Damage Balance, Frontline, Engage, Peel, Threats, Archetypes)
            traits_info = champ_traits.get(low, {})
            dmg = traits_info.get("damage_type", "")
            traits = set(traits_info.get("traits", []))
            comp_bonus = 0.0
            comp_reasons: list[str] = []
            comp_penalty_warn = ""

            # 3A. Damage Profile Balance (HARD draft lever — never stack 4+ AP or 4+ AD!)
            if needed_dmg == "AD":
                is_crit = skew_severity == "critical" or allies_pure_ap >= 3
                if dmg == "AD":
                    pts = (28.0 if role == "BOTTOM" else 23.0) if is_crit else (18.0 if role == "BOTTOM" else 14.0)
                    comp_bonus += pts
                    msg = (
                        f"Crucial AD DPS — prevents enemy MR stacking against {max(allies_pure_ap, 2)}+ AP allies"
                        if is_crit
                        else "Balances AP-heavy squad with essential AD physical damage"
                    )
                    synergy_notes.insert(0, msg)
                    comp_reasons.append(msg)
                elif dmg == "MIXED":
                    pts = (15.0 if role == "BOTTOM" else 12.0) if is_crit else 8.0
                    comp_bonus += pts
                    msg = "Adds vital physical/mixed DPS alongside AP-heavy allies"
                    synergy_notes.insert(0, msg)
                    comp_reasons.append(msg)
                elif dmg == "AP":
                    pen = (-42.0 if role == "BOTTOM" else -34.0) if is_crit else (-20.0 if role == "BOTTOM" else -14.0)
                    comp_bonus += pen
                    comp_penalty_warn = (
                        f"Stacks {allies_pure_ap + 1} AP — enemy Mercs/MR items heavily punish full-AP comps"
                    )
                    counter_notes.append(f"Comp risk: {comp_penalty_warn}")
            elif needed_dmg == "AP":
                is_crit = skew_severity == "critical" or allies_pure_ad >= 3
                if dmg == "AP":
                    pts = 24.0 if is_crit else 14.0
                    comp_bonus += pts
                    msg = (
                        f"Crucial AP magic damage — stops enemy armor stacking against {max(allies_pure_ad, 2)}+ AD allies"
                        if is_crit
                        else "Balances AD-heavy draft with essential AP magic damage"
                    )
                    synergy_notes.insert(0, msg)
                    comp_reasons.append(msg)
                elif dmg == "MIXED":
                    pts = (15.0 if role == "BOTTOM" else 13.0) if is_crit else 8.0
                    comp_bonus += pts
                    msg = "Mixed magic/physical damage punishes enemy armor stackers"
                    synergy_notes.insert(0, msg)
                    comp_reasons.append(msg)
                elif dmg == "AD":
                    # In Bot lane, AD marksmen still function with armor pen unless enemy has armor-stackers/multi-tank
                    bot_crit_pen = -26.0 if (has_enemy_anti_ad or has_multi_tank) else -18.0
                    pen = (bot_crit_pen if role == "BOTTOM" else -34.0) if is_crit else (-6.0 if role == "BOTTOM" else -12.0)
                    comp_bonus += pen
                    comp_penalty_warn = (
                        f"Stacks {allies_pure_ad + 1} AD — enemy armor items/tanks gain high value"
                    )
                    counter_notes.append(f"Comp risk: {comp_penalty_warn}")

            # 3B. Frontline & Engage Balance (Role-Aware)
            if needs_engage and "engage" in traits:
                eng_pts = 12.0 if allies_picked >= 3 else 9.0
                comp_bonus += eng_pts
                msg = "Provides primary engage your comp lacks"
                synergy_notes.append(msg)
                comp_reasons.append(msg)
            if needs_frontline:
                if role in {"TOP", "JUNGLE", "UTILITY"}:
                    if traits.intersection({"tank", "frontline"}):
                        fl_pts = 15.0 if allies_picked >= 3 else 11.0
                        comp_bonus += fl_pts
                        msg = "Anchors frontline for your squishy team"
                        synergy_notes.append(msg)
                        comp_reasons.append(msg)
                    elif "bruiser" in traits:
                        comp_bonus += 7.0
                        synergy_notes.append("Adds durable bruiser frontline presence")
                    elif (
                        allies_picked >= 3
                        and role in {"TOP", "JUNGLE"}
                        and not traits.intersection({"tank", "frontline", "bruiser", "peel"})
                    ):
                        comp_bonus -= 9.5
                        counter_notes.append("Comp risk: leaves team with 0 frontline tanks/bruisers")
                elif traits.intersection({"tank", "frontline"}):
                    comp_bonus += 6.0
                    synergy_notes.append("Adds much-needed frontline durability")

            # 3C. Enemy Comp Threat Counters (Full Enemy 5-Man Read)
            if "Heavy AD" in enemy_threats:
                if "anti_ad" in traits:
                    comp_bonus += 13.0
                    counter_notes.append("Hard-counters enemy Heavy AD comp with armor scaling")
                    comp_reasons.append("hard-counters enemy Heavy AD")
                elif "tank" in traits and role in {"TOP", "JUNGLE", "UTILITY"}:
                    comp_bonus += 9.0
                    counter_notes.append("Punishes enemy Heavy AD comp with armor itemization")
            if "Heavy AP" in enemy_threats and "anti_ap" in traits:
                comp_bonus += 13.0
                counter_notes.append("Hard-neutralizes enemy Heavy AP magic damage")
                comp_reasons.append("neutralizes enemy Heavy AP")
            if has_multi_tank:
                if "anti_tank" in traits:
                    comp_bonus += 12.5
                    counter_notes.append("Shreds enemy Multi-Tank frontline in teamfights")
                    comp_reasons.append("shreds enemy multi-tank frontline")
                elif (
                    traits.intersection({"hypercarry", "scaling"})
                    and dmg in {"AD", "MIXED"}
                    and not (dmg == "AD" and needed_dmg == "AP" and (skew_severity == "critical" or allies_pure_ad >= 3))
                ):
                    comp_bonus += 7.5
                    counter_notes.append("Sustained scaling DPS melts enemy Multi-Tank comp")
                elif "assassin" in traits:
                    comp_bonus -= 11.0
                    counter_notes.append("Caution: flat burst assassin struggles into enemy Multi-Tank comp")
                elif low == "jhin":
                    comp_bonus -= 8.0
                    counter_notes.append("Caution: reload-gated DPS struggles to shred Multi-Tank frontline")
            if has_dive_or_assassin:
                if traits.intersection({"anti_dash", "anti_dive", "anti_assassin", "peel"}):
                    comp_bonus += 10.5
                    counter_notes.append("Shuts down enemy dive/assassin threats across all lanes")
                    comp_reasons.append("shuts down enemy dive/assassins")
                if role == "BOTTOM":
                    if allies_peel == 0 and allies_tanks == 0:
                        if "immobile" in traits and not traits.intersection({"anti_dive", "mobility"}):
                            comp_bonus -= 13.0
                            counter_notes.append(
                                "Comp risk: immobile carry with 0 allied peel/frontline into enemy dive"
                            )
                        elif traits.intersection({"anti_dive", "mobility"}):
                            comp_bonus += 9.0
                            synergy_notes.append("Self-peel/mobility survives enemy dive without heavy peel")
                    elif "immobile" in traits and allies_peel == 0:
                        comp_bonus -= 5.5
            if "Poke/Siege" in enemy_threats:
                if "engage" in traits:
                    comp_bonus += 8.0
                    counter_notes.append("Punishes enemy Poke/Siege comp with hard engage")
                elif "sustain" in traits:
                    comp_bonus += 6.5
                    synergy_notes.append("Neutralizes enemy Poke/Siege chip damage with sustain")

            # 3D. Allied Team Archetype & Macro Synergy
            if allies_enchanters >= 1 and "hypercarry" in traits:
                comp_bonus += 8.0
                synergy_notes.append("Hypercarry scales massively with allied enchanter peel/buffs")
            if allies_hypercarries >= 1 and role == "UTILITY" and traits.intersection({"enchanter", "peel"}):
                comp_bonus += 8.0
                synergy_notes.append("Peels & amplifies your allied hypercarry in teamfights")
            if role == "BOTTOM" and "engage" in ally_partner_traits and "enchanter" not in ally_partner_traits:
                if traits.intersection({"diver", "early", "lane_bully", "reset", "mobility"}):
                    comp_bonus += 5.0
                    synergy_notes.append(f"Strong follow-up kill pressure with {ally_lane_partner} engage")
            if has_ally_yasuo and "knockup" in traits:
                comp_bonus += 9.0
                synergy_notes.append("Reliable knockup enables allied Yasuo Last Breath wombo")
            if needs_waveclear and "waveclear" in traits:
                comp_bonus += 6.5
                synergy_notes.append("Fixes team waveclear gap to defend sieges")

            # 4. Personal Riot Mastery & Recent Form (strictly secondary tie-breaker, capped <= 8.5 pts)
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
                meta_score = (effective_wr - 49.0) * 8.4 + (4 - tier) * 0.25
            else:
                meta_score = (effective_wr - 49.0) * 4.5 + (4 - tier) * 2.8

            # Cap raw single-lane counter runaway so a lane-only counter cannot override catastrophic 4-AP/4-AD comp errors
            clamped_counter_pts = max(-7.5, min(7.5, weighted_counter_pts))

            total = (
                46.0
                + meta_score
                + sample_penalty
                + clamped_counter_pts * 5.2
                + weighted_synergy_pts * 4.2
                + comp_bonus
                + comfort_score
            )

            # Assign primary strategic archetype tag (Comp Fix -> Counter -> Top Win Rate -> Synergy -> Comfort)
            if comp_bonus >= 15.0:
                tag = "Comp Fix"
            elif counter_delta >= 2.0 and meta_wr >= 50.5 and comp_bonus >= -5.0:
                tag = "Hard Counter"
            elif wr_rank in {1, 2, 3} and meta_wr >= 52.3 and comp_bonus >= -5.0:
                tag = "Top Win Rate"
            elif weighted_synergy_pts >= 2.5 or comp_bonus >= 8.0:
                tag = "Team Synergy"
            elif counter_delta >= 1.2 and comp_bonus >= -5.0:
                tag = "Hard Counter"
            elif comfort_score >= 4.5 and meta_wr >= 50.8 and counter_delta >= -0.5 and comp_bonus >= -5.0:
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
                    "damage_type": dmg,
                    "comp_bonus": round(comp_bonus, 1),
                    "comp_reasons": comp_reasons,
                    "comp_penalty_warn": comp_penalty_warn,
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

        # Extreme late-draft safeguard: if nearly all lane_meta champions are banned/picked (< 3 left),
        # supplement with highest-WR unpicked/unbanned flex picks from all_roles_meta to preserve >= 3 choices.
        if len(scored) < 3:
            seen_scored = {item["name"].lower() for item in scored}
            all_roles_meta: dict[str, list[dict[str, Any]]] = context.get("all_roles_meta", {})
            flex_extras: list[dict[str, Any]] = []
            for r_stats in all_roles_meta.values():
                for st in r_stats:
                    cname = st.get("champion_name", "")
                    low = cname.lower()
                    if not cname or low in unavailable or low in seen_scored:
                        continue
                    seen_scored.add(low)
                    wr = float(st.get("win_rate", 50.0))
                    t_info = champ_traits.get(low, {})
                    flex_extras.append(
                        {
                            "name": cname,
                            "tag": "Blind-Safe Flex",
                            "score": 45.0 + (wr - 49.0) * 6.0,
                            "meta_wr": wr,
                            "wr_rank": int(st.get("win_rate_rank", 0) or 0),
                            "tier": int(st.get("tier", 3) or 3),
                            "damage_type": t_info.get("damage_type", ""),
                            "comp_bonus": 0.0,
                            "comp_reasons": [],
                            "comp_penalty_warn": "",
                            "counter_delta": 0.0,
                            "synergy_delta": 0.0,
                            "personal_wr": None,
                            "personal_games": 0,
                            "mastery_pts": 0,
                            "counter_notes": [f"Cross-role flex option ({wr:.1f}% OP.GG WR)"],
                            "synergy_notes": [],
                            "traits": set(t_info.get("traits", [])),
                        }
                    )
            flex_extras.sort(key=lambda x: x["meta_wr"], reverse=True)
            scored.extend(flex_extras[: max(0, 4 - len(scored))])

        # Hard comp-sanity filter for selection pool:
        # When team has a critical AP skew (3+ AP), never let pure AP champions flood the top 4 if viable AD/MIXED exist.
        # Symmetrically, when team has a critical AD skew (3+ AD) in solo/jungle lanes, prefer AP/MIXED options.
        selection_pool = list(scored)
        if needed_dmg == "AD" and (skew_severity == "critical" or allies_pure_ap >= 3):
            non_ap = [c for c in scored if c["damage_type"] != "AP"]
            if len(non_ap) >= 4:
                selection_pool = non_ap
        elif needed_dmg == "AP" and (skew_severity == "critical" or allies_pure_ad >= 3) and role in {"MIDDLE", "JUNGLE", "TOP"}:
            non_ad = [c for c in scored if c["damage_type"] != "AD"]
            if len(non_ad) >= 4:
                selection_pool = non_ad

        chosen: list[dict[str, Any]] = []
        used_tags: set[str] = set()
        if selection_pool:
            chosen.append(selection_pool[0])
            used_tags.add(selection_pool[0]["tag"])

        remaining = selection_pool[1:]
        while len(chosen) < 4 and remaining:
            best_next = remaining[0]
            diverse_cand = next(
                (
                    c
                    for c in remaining
                    if c["tag"] not in used_tags
                    and (best_next["score"] - c["score"]) <= 10.0
                    and c["meta_wr"] >= 50.0
                ),
                None,
            )
            pick_item = diverse_cand or best_next
            if pick_item["tag"] in used_tags:
                if pick_item["wr_rank"] in {1, 2, 3} and "Top Win Rate" not in used_tags and pick_item["comp_bonus"] >= 0:
                    pick_item["tag"] = "Top Win Rate"
                elif pick_item["synergy_delta"] >= 2.0 and "Team Synergy" not in used_tags:
                    pick_item["tag"] = "Team Synergy"
                elif pick_item["counter_delta"] >= 1.2 and "Hard Counter" not in used_tags:
                    pick_item["tag"] = "Hard Counter"
                elif pick_item["personal_games"] >= 4 and "Comfort + Meta" not in used_tags:
                    pick_item["tag"] = "Comfort + Meta"
                elif "Blind-Safe Flex" not in used_tags:
                    pick_item["tag"] = "Blind-Safe Flex"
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
            if item["comp_reasons"]:
                parts.append(item["comp_reasons"][0])
            if item["counter_delta"] > 0:
                if direct_enemy_opp and direct_enemy_status == "predicted":
                    parts.append(f"+{item['counter_delta']}% counter edge vs guessed {role} ({direct_enemy_opp}) & enemy comp")
                elif direct_enemy_opp:
                    parts.append(f"+{item['counter_delta']}% counter edge vs {direct_enemy_opp} & enemy team")
                else:
                    parts.append(f"+{item['counter_delta']}% aggregate counter edge vs enemy picks")
            if item["synergy_delta"] > 0:
                if ally_lane_partner and is_bot_duo:
                    parts.append(f"+{item['synergy_delta']}% duo/team synergy with {ally_lane_partner} & squad")
                else:
                    parts.append(f"+{item['synergy_delta']}% synergy lift with allies")
            if item["personal_games"] > 0 and item["personal_wr"] is not None:
                parts.append(
                    f"bonus comfort ({item['personal_wr']}% WR over {item['personal_games']} games, "
                    f"{item['mastery_pts']:,} mastery pts)"
                )

            if item["comp_penalty_warn"]:
                tradeoff = f"{item['comp_penalty_warn']}; only pick if teammates adjust damage profile."
            elif "immobile" in item["traits"] and has_dive_or_assassin:
                tradeoff = "Immobile into enemy dive/assassins — position tightly around peel and track enemy engage cooldowns."
            elif "scaling" in item["traits"]:
                tradeoff = "Slower early lane tempo; track jungle pathing until first item spike."
            elif "early" in item["traits"] or "assassin" in item["traits"]:
                tradeoff = "Demands proactive mid-game skirmish execution to convert early pressure."
            else:
                tradeoff = "Balanced lane/teamfight profile; tune defensive rune shard to primary lane threat."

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
                    or [
                        f"Solid spread vs guessed {direct_enemy_opp}"
                        if direct_enemy_opp and direct_enemy_status == "predicted"
                        else f"Solid matchup spread into {', '.join(enemy_champs[:3]) or 'blind draft'}"
                    ],
                    tradeoff=tradeoff,
                )
            )

        if direct_enemy_opp and direct_enemy_status == "predicted":
            guess_list = "/".join(p["champion"] for p in predicted_opps[:2]) or direct_enemy_opp
            opp_summary = f"guessed enemy {role} ({guess_list})"
            if enemy_champs:
                opp_summary += f" + revealed enemies ({', '.join(enemy_champs)})"
        elif enemy_champs:
            opp_summary = f"enemy picks ({', '.join(enemy_champs)})"
        else:
            opp_summary = "unrevealed opponents"

        ally_desc = ", ".join(ally_champs) if ally_champs else "your team"
        comp_headline = ""
        if needed_dmg == "AD" and (skew_severity == "critical" or allies_pure_ap >= 3):
            comp_headline = f" Prioritized AD physical DPS to fix {allies_pure_ap}-AP comp skew."
        elif needed_dmg == "AP" and (skew_severity == "critical" or allies_pure_ad >= 3):
            comp_headline = f" Prioritized AP/mixed magic threat to fix {allies_pure_ad}-AD comp skew."

        return DraftRecommendationPayload(
            turn_type="pick",
            strategic_summary=(
                f"Full-comp, counter & win-rate analysis for {role} evaluating {len(scored)} candidates "
                f"against {opp_summary} and allied picks ({ally_desc}).{comp_headline}"
            ),
            team_comp_gap=context.get(
                "team_comp_gap", "Balanced damage profile and reliable engage."
            ),
            recommendations=recs,
        )

    def _recommend_aram_picks(self, context: dict[str, Any]) -> DraftRecommendationPayload:
        """Score available Howling Abyss ARAM / ARAM: Mayhem pool (current roll + shared bench)."""
        game_mode = context.get("game_mode", "aram")
        is_mayhem = game_mode == "aram_mayhem"
        mode_label = "ARAM: Mayhem" if is_mayhem else "ARAM"

        meta_stats: list[dict[str, Any]] = context.get("lane_meta", [])
        unavailable: set[str] = {c.lower() for c in context.get("unavailable_champions", [])}
        pool_status_map: dict[str, str] = context.get("pool_status_map", {})
        current_champ = str(context.get("current_champion", "") or "")
        ally_champs: list[str] = context.get("ally_champions", [])
        bench_champs: list[str] = context.get("bench_champions", [])
        comp_needs: dict[str, Any] = context.get("team_comp_needs", {})
        champ_traits: dict[str, dict[str, Any]] = context.get("champion_traits", {})
        recent_map: dict[str, dict[str, Any]] = {
            c["champion_name"].lower(): c for c in context.get("recent_champions", [])
        }
        mastery_map: dict[str, dict[str, Any]] = {
            c["champion_name"].lower(): c for c in context.get("masteries", [])
        }

        allies_ad = int(comp_needs.get("ad_count", 0))
        allies_ap = int(comp_needs.get("ap_count", 0))
        allies_tanks = int(comp_needs.get("tank_count", 0))
        allies_engage = int(comp_needs.get("engage_count", 0))
        allies_poke = int(comp_needs.get("poke_count", 0))
        allies_picked = int(comp_needs.get("picked_count", 0))
        needed_dmg = comp_needs.get("needed_damage_type", "")

        has_ally_hypercarry = any(
            {"hypercarry", "marksman"}.intersection(champ_traits.get(a.lower(), {}).get("traits", []))
            for a in ally_champs
        )

        scored: list[dict[str, Any]] = []
        for stat in meta_stats:
            name = stat["champion_name"]
            low = name.lower()
            if low in unavailable:
                continue

            pool_status = pool_status_map.get(low, "bench")
            meta_wr = float(stat.get("win_rate", 50.0))
            wr_rank = int(stat.get("win_rate_rank", 0) or 0)
            tier = int(stat.get("tier", 3) or 3)
            traits_info = champ_traits.get(low, {})
            dmg = traits_info.get("damage_type", "")
            traits = set(traits_info.get("traits", []))

            rec = recent_map.get(low)
            mast = mastery_map.get(low)
            personal_wr = float(rec["win_rate"]) if rec else None
            personal_games = int(rec["games"]) if rec else 0
            mastery_pts = int(mast["mastery_points"]) if mast else 0

            # 1. OP.GG ARAM Win Rate (primary baseline)
            wr_score = (meta_wr - 49.0) * 7.8 + (4 - tier) * 0.4

            # 2. 5v5 Howling Abyss Comp Balance (huge impact on single-lane teamfights!)
            comp_bonus = 0.0
            synergy_notes: list[str] = []
            bridge_notes: list[str] = []

            if needed_dmg == "AD" or allies_ap >= 3:
                if dmg == "AD":
                    comp_bonus += 15.0 if allies_ap >= 3 else 10.5
                    synergy_notes.append("Fixes heavy-AP skew with crucial AD physical DPS")
                elif dmg == "MIXED":
                    comp_bonus += 9.5
                    synergy_notes.append("Fixes heavy-AP skew with mixed AD/DPS threat")
                elif dmg == "AP" and allies_ap >= 3:
                    comp_bonus -= 18.0
                    bridge_notes.append("Comp risk: stacks 4+ AP — enemies easily stack MR")
            elif needed_dmg == "AP" or allies_ad >= 3:
                if dmg == "AP":
                    comp_bonus += 15.0 if allies_ad >= 3 else 10.5
                    synergy_notes.append("Fixes heavy-AD skew with essential AP magic damage")
                elif dmg == "MIXED":
                    comp_bonus += 8.0
                    synergy_notes.append("Adds mixed magic threat against enemy armor")
                elif dmg == "AD" and allies_ad >= 3:
                    comp_bonus -= 18.0
                    bridge_notes.append("Comp risk: stacks 4+ AD — enemies easily stack armor")

            if allies_picked >= 2 and allies_tanks == 0 and traits.intersection({"tank", "frontline"}):
                comp_bonus += 10.5
                synergy_notes.append("Anchors frontline your squishy ARAM squad lacks")
            if allies_picked >= 2 and allies_engage == 0 and "engage" in traits:
                comp_bonus += 7.0
                synergy_notes.append("Adds reliable 5v5 engage down the bridge")
            if allies_poke == 0 and traits.intersection({"poke", "artillery", "siege"}):
                comp_bonus += 4.5
                bridge_notes.append("Adds long-range poke & waveclear pressure")
            if has_ally_hypercarry and traits.intersection({"enchanter", "peel"}):
                comp_bonus += 6.5
                synergy_notes.append("Amplifies & peels your allied hypercarry in 5v5 fights")
            if traits.intersection({"hypercarry", "marksman"}) and allies_tanks >= 1:
                comp_bonus += 4.5
                synergy_notes.append("Free-hits safely behind your allied frontline")
            if traits.intersection({"assassin"}) and allies_tanks == 0 and allies_engage == 0:
                comp_bonus -= 4.5
                bridge_notes.append("Harder to find clean flanks without allied frontline engage")

            # 3. ARAM: Mayhem Augment Synergy Ceiling (strictly tier/effect only — zero augment win rates!)
            raw_augments: list[dict[str, Any]] = stat.get("top_augments", []) or []
            rec_augments: list[AramAugmentRecommendation] = []
            mayhem_bonus = 0.0
            if is_mayhem and raw_augments:
                tier_to_grade = {0: "S+", 1: "S", 2: "A", 3: "B", 4: "C", 5: "D"}
                for aug in raw_augments[:4]:
                    raw_t = aug.get("tier")
                    a_tier = int(raw_t) if raw_t is not None else 2
                    grade = tier_to_grade.get(max(0, min(5, a_tier)), "B")
                    rec_augments.append(
                        AramAugmentRecommendation(
                            id=int(aug.get("id", 0) or 0),
                            name=str(aug.get("name", "")),
                            tier=a_tier,
                            grade=grade,
                            description=str(aug.get("description", "")),
                        )
                    )
                s_plus_count = sum(1 for a in rec_augments if a.grade == "S+")
                s_count = sum(1 for a in rec_augments if a.grade == "S")
                mayhem_bonus = min(6.5, s_plus_count * 2.5 + s_count * 1.4)
                # Melee champions get bonus HP/resistances in ARAM: Mayhem
                if traits.intersection({"tank", "frontline", "bruiser", "juggernaut"}):
                    mayhem_bonus += 2.0
                top_aug_names = ", ".join(a.name for a in rec_augments[:3])
                bridge_notes.append(f"Top Mayhem augments to hunt: {top_aug_names}")

            # 4. Personal comfort tie-breaker (secondary)
            comfort_score = 0.0
            if mastery_pts >= 40_000:
                comfort_score += min(mastery_pts / 100_000.0, 3.5)
            if personal_games >= 3 and personal_wr is not None:
                comfort_score += max(-1.5, min(3.0, (personal_wr - 50.0) * 0.18))

            # Penalize trade_target slightly so real current + bench picks always rank first
            pool_priority = -8.0 if pool_status == "trade_target" else 0.0

            total = 52.0 + wr_score + comp_bonus + mayhem_bonus + comfort_score + pool_priority

            action_prefix = (
                "Keep Current"
                if pool_status == "current"
                else ("Swap from Bench" if pool_status == "bench" else "Trade Target")
            )
            if comp_bonus >= 9.0:
                tag = f"{action_prefix} · Comp Fix"
            elif is_mayhem and mayhem_bonus >= 4.5:
                tag = f"{action_prefix} · Mayhem High-Roll"
            elif meta_wr >= 52.8:
                tag = f"{action_prefix} · Top ARAM WR"
            elif traits.intersection({"tank", "frontline", "engage"}):
                tag = f"{action_prefix} · Frontline"
            else:
                tag = f"{action_prefix} · Bridge Fit"

            scored.append(
                {
                    "name": name,
                    "pool_status": pool_status,
                    "tag": tag,
                    "score": total,
                    "meta_wr": meta_wr,
                    "wr_rank": wr_rank,
                    "tier": tier,
                    "comp_bonus": round(comp_bonus, 1),
                    "personal_wr": personal_wr,
                    "personal_games": personal_games,
                    "mastery_pts": mastery_pts,
                    "synergy_notes": synergy_notes,
                    "bridge_notes": bridge_notes,
                    "recommended_augments": rec_augments,
                    "traits": traits,
                }
            )

        scored.sort(key=lambda x: (x["score"], x["meta_wr"]), reverse=True)

        recs: list[ChampionRecommendation] = []
        for idx, item in enumerate(scored[:5], start=1):
            action_verb = (
                "Keep"
                if item["pool_status"] == "current"
                else ("Swap from bench to" if item["pool_status"] == "bench" else "Consider trading for")
            )
            parts = [f"{item['meta_wr']:.1f}% OP.GG ARAM WR"]
            if item["synergy_notes"]:
                parts.append(item["synergy_notes"][0].lower())
            if is_mayhem and item["recommended_augments"]:
                parts.append(
                    f"high-rolls with {', '.join(a.name for a in item['recommended_augments'][:2])}"
                )
            elif item["mastery_pts"] >= 50_000:
                parts.append(f"{item['mastery_pts']:,} mastery comfort")

            tradeoff = (
                "Relies on strong Augment rolls at start and levels 7/11/15 (runes & Exhaust disabled in Mayhem)."
                if is_mayhem
                else (
                    "Melee engage takes poke early — wait for Snowball/level-6 spikes before hard committing."
                    if item["traits"].intersection({"tank", "frontline", "engage"})
                    else "Squishy into heavy dive; position behind frontline and track enemy Snowball marks."
                )
            )

            recs.append(
                ChampionRecommendation(
                    rank=idx,
                    champion_name=item["name"],
                    tag=item["tag"],
                    pool_status=item["pool_status"],
                    confidence_score=int(max(60, min(98, round(item["score"])))),
                    meta_win_rate=item["meta_wr"],
                    win_rate_rank=item["wr_rank"],
                    opgg_tier=item["tier"],
                    matchup_delta=round(item["comp_bonus"] * 0.4, 1),
                    personal_win_rate=item["personal_wr"],
                    personal_games=item["personal_games"],
                    mastery_points=item["mastery_pts"],
                    rationale=f"{action_verb} {item['name']}: " + "; ".join(parts) + ".",
                    synergy_notes=item["synergy_notes"][:3]
                    or [f"Fits 5v5 bridge alongside {', '.join(ally_champs[:4]) or 'your squad'}"],
                    counter_notes=item["bridge_notes"][:3]
                    or [f"Strong 5v5 Howling Abyss impact ({item['meta_wr']:.1f}% OP.GG WR)"],
                    recommended_augments=item["recommended_augments"],
                    tradeoff=tradeoff,
                )
            )

        best_opt = recs[0] if recs else None
        headline_call = ""
        if best_opt:
            if best_opt.pool_status == "current":
                headline_call = f"Recommendation: KEEP {best_opt.champion_name} (top fit in your pool)."
            elif best_opt.pool_status == "bench":
                headline_call = (
                    f"Recommendation: SWAP from {current_champ or 'current roll'} to Bench {best_opt.champion_name}!"
                )

        return DraftRecommendationPayload(
            turn_type="pick",
            strategic_summary=(
                f"{mode_label} pool evaluation across {len(scored)} available picks "
                f"(Current: {current_champ or '—'}, Bench: {len(bench_champs)} champs, "
                f"Allies: {', '.join(ally_champs) or 'none'}). {headline_call}".strip()
            ),
            team_comp_gap=context.get(
                "team_comp_gap", "Balance frontline, AD/AP mix, and 5v5 teamfight reach."
            ),
            recommendations=recs[:4] if len(recs) >= 4 else recs,
        )
