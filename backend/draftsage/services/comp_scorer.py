"""Riot-compliant post-ban/pick 5v5 Team Composition Scorecard engine.

Computes symmetric, explainable 20–99 composition scores for both teams combining:
1. Role-matched OP.GG Meta Win Rates (24%)
2. Head-to-head Champion Counters, Trait Matchups & Archetype RPS (28%, strictly antisymmetric)
3. Team Synergy via OP.GG duo/team lift + tactical combo traits (24%)
4. Composition Structure & Balance (24%)
5. Personal Edge — strictly the local user's own picked champion mastery, recent form,
   and playstyle fit (never scouts teammates or enemies; zero effect on demo profiles).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import (
    CompScorecard,
    DraftSlot,
    DraftState,
    TeamCompScore,
    TeamCompSummary,
    compute_team_comp,
    infer_team_role_assignments,
)
from draftsage.services.opgg_mcp import ChampionMetaStats, OpggMcpClient, SynergyEdge
from draftsage.services.playstyle import resolve_role_playstyle_axes, score_champion_playstyle_fit
from draftsage.services.riot_api import PlayerProfile

logger = logging.getLogger(__name__)

_ROLES: tuple[str, ...] = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")
_KEY_DUO_PAIRS: tuple[tuple[str, str], ...] = (
    ("BOTTOM", "UTILITY"),
    ("MIDDLE", "JUNGLE"),
    ("TOP", "JUNGLE"),
)
_STALE_MASTERY_MS = 180 * 86_400_000


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _grade_for_score(score: int) -> str:
    if score >= 88:
        return "S"
    if score >= 80:
        return "A"
    if score >= 72:
        return "B"
    if score >= 62:
        return "C"
    return "D"


def _verdict_for_edge(edge: int) -> str:
    if edge >= 8:
        return "Strong Draft Edge"
    if edge >= 3:
        return "Slight Edge"
    if edge <= -8:
        return "Tough Draft"
    if edge <= -3:
        return "Slight Deficit"
    return "Even Draft"


def _format_points(pts: int) -> str:
    if pts >= 1_000_000:
        return f"{pts / 1_000_000:.1f}M"
    if pts >= 1_000:
        return f"{round(pts / 1_000)}k"
    return str(pts)


def should_score_comp(draft: DraftState) -> bool:
    """Return True only when a Summoner's Rift draft is ready for post-ban/pick scoring."""
    if draft.game_mode != "draft":
        return False
    my_locked = sum(1 for s in draft.my_team if s.champion_name)
    enemy_locked = sum(1 for s in draft.their_team if s.champion_name)
    if my_locked < 1 or enemy_locked < 1:
        return False
    phase_u = (draft.phase or "").upper()
    return phase_u in {"FINALIZATION", "GAME_STARTING"} or (
        my_locked == 5 and enemy_locked == 5
    )


def _resolve_team_picks(
    slots: list[DraftSlot],
    ddragon: DataDragonService,
    all_roles_meta: dict[str, list[ChampionMetaStats]],
) -> list[tuple[str, str]]:
    """Return ordered (champion_name, resolved_role) tuples for locked picks on a team."""
    inferred = infer_team_role_assignments(slots, ddragon, all_roles_meta)
    inferred_by_champ: dict[str, str] = {}
    for role, info in inferred.items():
        cname = str(info.get("champion") or "").strip()
        if cname:
            inferred_by_champ[cname.lower()] = role

    picks: list[tuple[str, str]] = []
    used_roles: set[str] = set()
    for slot in slots:
        cname = (slot.champion_name or "").strip()
        if not cname:
            continue
        assigned = (slot.assigned_role or "").strip().upper()
        if assigned in _ROLES:
            role = assigned
        elif cname.lower() in inferred_by_champ:
            role = inferred_by_champ[cname.lower()]
        else:
            info = ddragon.get_by_name(cname)
            cand_role = ""
            if info:
                for r in info.roles:
                    ru = r.upper()
                    if ru in _ROLES and ru not in used_roles:
                        cand_role = ru
                        break
                if not cand_role and info.roles and info.roles[0].upper() in _ROLES:
                    cand_role = info.roles[0].upper()
            role = cand_role or "MIDDLE"
        used_roles.add(role)
        picks.append((cname, role))
    return picks


def _meta_stat_for_pick(
    cname: str,
    role: str,
    all_roles_meta: dict[str, list[ChampionMetaStats]],
    analyses: dict[tuple[str, str], ChampionMetaStats],
    ddragon: DataDragonService,
) -> tuple[ChampionMetaStats | None, bool]:
    """Return (best_meta_stat, is_off_role) for a picked champion."""
    low = cname.lower()
    role_u = role.upper()
    if (low, role_u) in analyses:
        return (analyses[(low, role_u)], False)

    role_list = all_roles_meta.get(role_u, [])
    found = next((m for m in role_list if m.champion_name.lower() == low), None)
    if found is not None:
        return (found, False)

    # Check if flexible in Data Dragon roles before flagging off-role
    info = ddragon.get_by_name(cname)
    dd_roles = {r.upper() for r in info.roles} if info else set()
    for other_role in _ROLES:
        if other_role == role_u:
            continue
        alt = next(
            (m for m in all_roles_meta.get(other_role, []) if m.champion_name.lower() == low),
            None,
        )
        if alt is not None:
            is_off_role = role_u not in dd_roles
            return (alt, is_off_role)
    return (None, bool(dd_roles and role_u not in dd_roles))


def _compute_win_rate_component(
    picks: list[tuple[str, str]],
    all_roles_meta: dict[str, list[ChampionMetaStats]],
    analyses: dict[tuple[str, str], ChampionMetaStats],
    ddragon: DataDragonService,
) -> tuple[int, float, int]:
    """Return (win_rate_score, avg_meta_wr, off_role_count)."""
    if not picks:
        return (70, 50.0, 0)
    wrs: list[float] = []
    off_role_count = 0
    for cname, role in picks:
        stat, is_off = _meta_stat_for_pick(cname, role, all_roles_meta, analyses, ddragon)
        if stat is not None:
            wrs.append(float(stat.win_rate))
        else:
            wrs.append(49.5)
        if is_off:
            off_role_count += 1
    avg_wr = sum(wrs) / len(wrs)
    raw = 70.0 + (avg_wr - 50.0) * 6.5 - off_role_count * 3.5
    return (int(round(_clamp(raw, 28.0, 98.0))), round(avg_wr, 1), off_role_count)


def _edge_delta_between(
    champ_a: str,
    role_a: str,
    champ_b: str,
    role_b: str,
    all_roles_meta: dict[str, list[ChampionMetaStats]],
    analyses: dict[tuple[str, str], ChampionMetaStats],
    ddragon: DataDragonService,
) -> float | None:
    """Return expected win-rate delta for champ_a vs champ_b from OP.GG matchup edges."""
    low_a = champ_a.lower()
    low_b = champ_b.lower()
    stat_a, _ = _meta_stat_for_pick(champ_a, role_a, all_roles_meta, analyses, ddragon)
    stat_b, _ = _meta_stat_for_pick(champ_b, role_b, all_roles_meta, analyses, ddragon)

    samples: list[float] = []
    if stat_a is not None:
        for e in stat_a.strong_against:
            if e.opponent.lower() == low_b:
                samples.append(float(e.delta))
                break
        else:
            for e in stat_a.weak_against:
                if e.opponent.lower() == low_b:
                    samples.append(float(e.delta))
                    break

    if stat_b is not None:
        for e in stat_b.strong_against:
            if e.opponent.lower() == low_a:
                samples.append(-float(e.delta))
                break
        else:
            for e in stat_b.weak_against:
                if e.opponent.lower() == low_a:
                    samples.append(-float(e.delta))
                    break

    if not samples:
        return None
    return sum(samples) / len(samples)


def _archetype_rps_edge(arch_a: str, arch_b: str, comp_a: TeamCompSummary, comp_b: TeamCompSummary) -> float:
    """Symmetric rock-paper-scissors edge for team A against team B."""
    if not arch_a or not arch_b or arch_a == arch_b:
        return 0.0
    if arch_a == "Teamfight / Wombo" and arch_b == "Pick / Dive":
        return 1.3
    if arch_a == "Protect Carry" and arch_b == "Pick / Dive":
        return 1.2
    if arch_a == "Pick / Dive" and arch_b == "Poke / Siege":
        return 1.3
    if arch_a == "Poke / Siege" and arch_b == "Teamfight / Wombo":
        return 1.1
    if arch_a == "Splitpush" and arch_b == "Teamfight / Wombo":
        if comp_b.engage_count <= 1:
            return 1.0
        return -0.5
    return 0.0


def _trait_edge_one_way(
    picks_a: list[tuple[str, str]],
    comp_a: TeamCompSummary,
    comp_b: TeamCompSummary,
    ddragon: DataDragonService,
) -> float:
    """One-directional tactical trait advantage of team A vs team B."""
    edge = 0.0
    a_traits: list[set[str]] = []
    for cname, _ in picks_a:
        info = ddragon.get_by_name(cname)
        a_traits.append(set(info.traits) if info else set())

    tank_shred_cnt = sum(1 for t in a_traits if "anti_tank" in t or "hypercarry" in t)
    anti_dive_cnt = sum(1 for t in a_traits if t.intersection({"peel", "anti_dive", "anti_dash"}))
    anti_ad_cnt = sum(1 for t in a_traits if "anti_ad" in t)
    burst_cnt = sum(1 for t in a_traits if t.intersection({"assassin", "burst_mage"}))

    if comp_b.tank_count >= 2:
        edge += min(1.8, tank_shred_cnt * 0.9) - (0.9 if tank_shred_cnt == 0 else 0.0)
    if comp_b.dive_count >= 2 or comp_b.assassin_count >= 1:
        edge += min(1.6, anti_dive_cnt * 0.65)
        if comp_a.hard_cc_count >= 2:
            edge += 0.5
    if comp_b.pure_ad_count >= 3 or (comp_b.ad_count >= 3 and comp_b.pure_ap_count == 0):
        edge += min(1.6, anti_ad_cnt * 0.85)
    if comp_b.auto_attacker_count >= 2 and anti_ad_cnt >= 1:
        edge += 0.5
    if comp_b.healing_count >= 2 and burst_cnt >= 2:
        edge += 0.5
    edge += _archetype_rps_edge(comp_a.comp_archetype, comp_b.comp_archetype, comp_a, comp_b)
    return edge


def _compute_matchup_component(
    my_picks: list[tuple[str, str]],
    enemy_picks: list[tuple[str, str]],
    my_comp: TeamCompSummary,
    enemy_comp: TeamCompSummary,
    all_roles_meta: dict[str, list[ChampionMetaStats]],
    analyses: dict[tuple[str, str], ChampionMetaStats],
    ddragon: DataDragonService,
) -> tuple[int, int, str]:
    """Return strictly antisymmetric (my_matchup_score, enemy_matchup_score, key_matchup_note)."""
    net_delta = 0.0
    best_abs = 0.0
    best_note = ""

    # 1. OP.GG champion-vs-champion matchup deltas (direct lane 1.6x, bot-duo/cross-map 1.0x)
    for my_champ, my_role in my_picks:
        for en_champ, en_role in enemy_picks:
            is_direct = my_role == en_role
            is_bot_cross = {my_role, en_role} == {"BOTTOM", "UTILITY"}
            delta = _edge_delta_between(
                my_champ, my_role, en_champ, en_role, all_roles_meta, analyses, ddragon
            )
            if delta is None:
                continue
            weight = 1.6 if is_direct else (0.9 if is_bot_cross else 0.45)
            contrib = _clamp(delta, -6.0, 6.0) * weight * 0.35
            net_delta += contrib
            if is_direct and abs(delta) > best_abs and abs(delta) >= 1.2:
                best_abs = abs(delta)
                if delta > 0:
                    best_note = f"{my_champ} favored vs {en_champ} ({delta:+.1f}% WR)"
                else:
                    best_note = f"{en_champ} counters {my_champ} ({delta:+.1f}% WR)"

    # 2. Strictly antisymmetric 5v5 trait & archetype rock-paper-scissors
    my_trait_adv = _trait_edge_one_way(my_picks, my_comp, enemy_comp, ddragon)
    en_trait_adv = _trait_edge_one_way(enemy_picks, enemy_comp, my_comp, ddragon)
    net_delta += (my_trait_adv - en_trait_adv)

    # Cap total edge before mapping so scores stay realistic and responsive
    capped_net = _clamp(net_delta, -9.0, 9.0)
    shift = int(round(capped_net * 3.8))
    my_score = int(_clamp(70 + shift, 25, 98))
    enemy_score = int(_clamp(70 - shift, 25, 98))
    return (my_score, enemy_score, best_note)


def _synergy_delta_pair(
    champ_a: str,
    role_a: str,
    champ_b: str,
    role_b: str,
    all_roles_meta: dict[str, list[ChampionMetaStats]],
    analyses: dict[tuple[str, str], ChampionMetaStats],
    duo_edges: dict[tuple[str, str, str], list[SynergyEdge]],
    ddragon: DataDragonService,
) -> float | None:
    low_a = champ_a.lower()
    low_b = champ_b.lower()
    role_a_u = role_a.upper()
    role_b_u = role_b.upper()
    samples: list[float] = []

    edges_ab = duo_edges.get((low_a, role_a_u, role_b_u))
    if edges_ab:
        for e in edges_ab:
            if e.ally.lower() == low_b:
                samples.append(float(e.synergy_delta))
                break
    edges_ba = duo_edges.get((low_b, role_b_u, role_a_u))
    if edges_ba:
        for e in edges_ba:
            if e.ally.lower() == low_a:
                samples.append(float(e.synergy_delta))
                break

    if not samples:
        stat_a, _ = _meta_stat_for_pick(champ_a, role_a_u, all_roles_meta, analyses, ddragon)
        if stat_a is not None:
            for e in stat_a.synergies:
                if e.ally.lower() == low_b:
                    samples.append(float(e.synergy_delta))
                    break
        stat_b, _ = _meta_stat_for_pick(champ_b, role_b_u, all_roles_meta, analyses, ddragon)
        if stat_b is not None:
            for e in stat_b.synergies:
                if e.ally.lower() == low_a:
                    samples.append(float(e.synergy_delta))
                    break

    if not samples:
        return None
    return sum(samples) / len(samples)


def _compute_synergy_component(
    picks: list[tuple[str, str]],
    comp: TeamCompSummary,
    all_roles_meta: dict[str, list[ChampionMetaStats]],
    analyses: dict[tuple[str, str], ChampionMetaStats],
    duo_edges: dict[tuple[str, str, str], list[SynergyEdge]],
    ddragon: DataDragonService,
) -> tuple[int, str]:
    """Return (synergy_score, best_duo_highlight)."""
    syn_pts = 0.0
    best_duo_delta = 0.0
    best_duo_note = ""

    # 1. OP.GG duo/team synergy deltas across teammate pairs
    for i in range(len(picks)):
        ca, ra = picks[i]
        for j in range(i + 1, len(picks)):
            cb, rb = picks[j]
            delta = _synergy_delta_pair(
                ca, ra, cb, rb, all_roles_meta, analyses, duo_edges, ddragon
            )
            if delta is None:
                continue
            pair = frozenset((ra, rb))
            is_key = (
                pair == frozenset(("BOTTOM", "UTILITY"))
                or pair == frozenset(("MIDDLE", "JUNGLE"))
                or pair == frozenset(("TOP", "JUNGLE"))
            )
            weight = 1.4 if is_key else 0.85
            syn_pts += _clamp(delta, -4.0, 5.0) * weight * 0.9
            if delta > best_duo_delta and delta >= 1.2:
                best_duo_delta = delta
                best_duo_note = f"{ca} + {cb} synergy ({delta:+.1f}%)"

    # 2. Tactical combo trait bonuses & anti-synergy checks
    knockup_cnt = 0
    teamfight_cnt = 0
    has_gank_jgl = False
    for cname, role in picks:
        info = ddragon.get_by_name(cname)
        traits = set(info.traits) if info else set()
        if "knockup" in traits:
            knockup_cnt += 1
        if "teamfight" in traits:
            teamfight_cnt += 1
        if role == "JUNGLE" and traits.intersection({"early", "playmaker", "engage", "diver"}):
            has_gank_jgl = True

    if knockup_cnt >= 2:
        syn_pts += 3.5
    if comp.engage_count >= 1 and teamfight_cnt >= 2:
        syn_pts += 4.5
    if comp.hypercarry_count >= 1 and (comp.enchanter_count >= 1 or comp.peel_count >= 2):
        syn_pts += 5.0
    if has_gank_jgl and comp.hard_cc_count >= 2:
        syn_pts += 3.0
    if comp.poke_count >= 2:
        syn_pts += 3.0
    if comp.comp_archetype and comp.comp_archetype != "Balanced":
        syn_pts += 3.0
    elif comp.comp_archetype == "Balanced" and comp.picked_count >= 4:
        syn_pts += 1.5
    if comp.poke_count >= 3 and comp.dive_count >= 2:
        syn_pts -= 4.5  # Split identity: poke allies vs dive commits
    if comp.hypercarry_count >= 2 and comp.peel_count == 0 and comp.tank_count == 0:
        syn_pts -= 4.0  # Unprotected dual carries

    score = int(round(_clamp(68.0 + syn_pts, 28.0, 98.0)))
    return (score, best_duo_note)


def _compute_structure_component(
    comp: TeamCompSummary,
    enemy_comp: TeamCompSummary,
) -> tuple[int, list[str], list[str]]:
    """Return (structure_score, strengths, warnings) from team composition structure."""
    pts = 0.0
    strengths: list[str] = []
    warnings: list[str] = []

    if comp.picked_count >= 2:
        if comp.damage_skew_severity == "critical":
            pts -= 18.0
            if enemy_comp.tank_count >= 2:
                pts -= 5.0
            warnings.append(f"Heavy skew — missing {comp.needed_damage_type or 'mixed'} dmg")
        elif comp.damage_skew_severity == "moderate":
            pts -= 8.0
            warnings.append(f"Skewed damage ({comp.needed_damage_type or 'one-sided'})")
        elif comp.ad_count >= 1 and comp.ap_count >= 1:
            pts += 12.0
            strengths.append("Balanced AD/AP split")

        if comp.tank_count >= 1:
            pts += 8.0
        else:
            pts -= 9.0
            if not warnings:
                warnings.append("No frontline tank")

        if comp.engage_count >= 1:
            pts += 7.0
        else:
            pts -= 7.0
            if not warnings:
                warnings.append("No primary engage")

        if comp.hard_cc_count >= 2:
            pts += 7.0
        elif comp.hard_cc_count == 1:
            pts += 2.0
        else:
            pts -= 11.0
            if not warnings:
                warnings.append("Zero hard CC")

        if comp.waveclear_count >= 1:
            pts += 4.0
        else:
            pts -= 5.0

        if comp.early_count >= 1 and comp.scaling_count >= 1:
            pts += 5.0
        elif (comp.early_count >= 4 and comp.scaling_count == 0) or (
            comp.scaling_count >= 4 and comp.early_count == 0
        ):
            pts -= 5.0
            if not warnings:
                warnings.append("One-note power curve")

        if comp.picked_count >= 5 and (comp.melee_count == 5 or (comp.range_count == 5 and comp.tank_count == 0)):
            pts -= 6.0
            if not warnings:
                warnings.append("All-melee range gap" if comp.melee_count == 5 else "All-squishy ranged")

    score = int(round(_clamp(66.0 + pts, 25.0, 98.0)))
    return (score, strengths, warnings)


def _compute_personal_edge(
    self_champ: str,
    self_role: str,
    profile: PlayerProfile | None,
    ddragon: DataDragonService,
    avg_meta_wr: float = 50.0,
) -> tuple[float, str, str]:
    """Return (personal_delta, champion_name, concise_note) using ONLY the local user's data."""
    if not self_champ or profile is None or profile.data_source == "demo_profile":
        return (0.0, "", "")

    low = self_champ.lower()
    now_ms = int(time.time() * 1000)
    mast = next((m for m in profile.masteries if m.champion_name.lower() == low), None)
    rec = next((r for r in profile.recent_champions if r.champion_name.lower() == low), None)

    delta = 0.0
    note_parts: list[str] = []

    # 1. Champion mastery + recency decay
    mastery_pts = int(mast.mastery_points) if mast else 0
    if mastery_pts > 0:
        if mastery_pts >= 250_000:
            m_bonus = 2.4
        elif mastery_pts >= 100_000:
            m_bonus = 1.8
        elif mastery_pts >= 40_000:
            m_bonus = 1.1
        elif mastery_pts >= 15_000:
            m_bonus = 0.5
        else:
            m_bonus = 0.0
        if mast and mast.last_play_time > 0 and (now_ms - int(mast.last_play_time)) > _STALE_MASTERY_MS:
            m_bonus *= 0.5
        delta += m_bonus
        if mastery_pts >= 15_000:
            note_parts.append(f"{_format_points(mastery_pts)} mastery")
    elif rec is None or rec.games <= 0:
        delta -= 1.2
        note_parts.append("unfamiliar pick")

    # 2. Recent personal performance (Bayesian-shrunk) + streak/trend
    personal_games = int(rec.games) if rec else 0
    if rec is not None and personal_games > 0:
        wr_edge = (float(rec.win_rate) - 50.0) * (personal_games / (personal_games + 5.0)) * 0.22
        delta += _clamp(wr_edge, -2.5, 2.8)
        streak = (rec.recent_streak or "").upper()
        if streak.startswith("W") and len(streak) >= 2 and streak[1:].isdigit() and int(streak[1:]) >= 3:
            delta += 0.6
        elif streak.startswith("L") and len(streak) >= 2 and streak[1:].isdigit() and int(streak[1:]) >= 3:
            delta -= 0.6
        elif rec.trend_delta >= 12.0:
            delta += 0.4
        elif rec.trend_delta <= -12.0:
            delta -= 0.4
        note_parts.append(f"{round(float(rec.win_rate))}% WR ({personal_games}g)")

    # 3. Playstyle fit (zero-shot complement, scaled lightly)
    if profile.playstyle is not None:
        _, ps_conf = resolve_role_playstyle_axes(profile.playstyle, self_role)
        if ps_conf >= 0.35:
            info = ddragon.get_by_name(self_champ)
            traits = frozenset(info.traits) if info else frozenset()
            fit = score_champion_playstyle_fit(
                self_champ,
                self_role,
                profile.playstyle,
                ddragon=ddragon,
                traits=traits,
                personal_games=personal_games,
                mastery_pts=mastery_pts,
                meta_wr=avg_meta_wr,
            )
            style_score = float(fit.get("style_score", 0.0) or 0.0)
            delta += _clamp(style_score * 0.35, -1.2, 1.8)
            style_tag = str(fit.get("style_tag") or "").strip()
            if abs(style_score) >= 1.5 and style_tag:
                note_parts.append(style_tag)

    delta = round(_clamp(delta, -6.0, 7.0), 1)
    if abs(delta) < 0.4:
        return (delta, self_champ, "")
    detail = " · ".join(note_parts[:3])
    sign = "+" if delta > 0 else ""
    note = f"Your {self_champ} · {detail} ({sign}{delta:.1f})" if detail else f"Your {self_champ} ({sign}{delta:.1f})"
    return (delta, self_champ, note)


async def score_team_comps(
    draft: DraftState,
    ddragon: DataDragonService,
    opgg: OpggMcpClient,
    profile: PlayerProfile | None = None,
    fetch_live_matchups: bool = True,
) -> CompScorecard:
    """Compute a complete symmetric 5v5 Team Comp Scorecard (+ personal-only edge)."""
    all_roles_meta = await opgg.get_all_roles_meta()
    my_picks = _resolve_team_picks(draft.my_team, ddragon, all_roles_meta)
    enemy_picks = _resolve_team_picks(draft.their_team, ddragon, all_roles_meta)

    my_comp = compute_team_comp(draft.my_team, ddragon, is_enemy=False)
    enemy_comp = compute_team_comp(draft.their_team, ddragon, is_enemy=False)

    analyses: dict[tuple[str, str], ChampionMetaStats] = {}
    duo_edges: dict[tuple[str, str, str], list[SynergyEdge]] = {}

    if fetch_live_matchups:
        # Gather cached/live champion analyses and key duo synergies under a strict 1.2s cap
        analysis_targets = list(dict.fromkeys([*my_picks, *enemy_picks]))
        tasks: list[tuple[str, Any, Any]] = []
        for cname, role in analysis_targets:
            tasks.append(("analysis", (cname.lower(), role.upper()), opgg.get_champion_analysis(cname, role)))

        for picks in (my_picks, enemy_picks):
            by_role = {role.upper(): cname for cname, role in picks}
            for ra, rb in _KEY_DUO_PAIRS:
                if ra in by_role and rb in by_role:
                    ca = by_role[ra]
                    tasks.append(("syn", (ca.lower(), ra, rb), opgg.get_champion_synergies(ca, ra, rb)))

        if tasks:
            try:
                results = await asyncio.wait_for(
                    asyncio.gather(*(t[2] for t in tasks), return_exceptions=True),
                    timeout=1.2,
                )
                for (kind, key, _), res in zip(tasks, results):
                    if isinstance(res, BaseException) or res is None:
                        continue
                    if kind == "analysis" and isinstance(res, ChampionMetaStats):
                        analyses[key] = res
                    elif kind == "syn" and isinstance(res, list):
                        duo_edges[key] = res
            except asyncio.TimeoutError:
                logger.debug("Comp scorer timed out fetching live matchups; using cached/meta edges.")
            except Exception as exc:
                logger.debug("Comp scorer matchup prefetch failed gracefully: %s", exc)

    my_wr_score, my_avg_wr, my_off_role = _compute_win_rate_component(
        my_picks, all_roles_meta, analyses, ddragon
    )
    en_wr_score, en_avg_wr, en_off_role = _compute_win_rate_component(
        enemy_picks, all_roles_meta, analyses, ddragon
    )

    my_matchup_score, en_matchup_score, key_matchup_note = _compute_matchup_component(
        my_picks, enemy_picks, my_comp, enemy_comp, all_roles_meta, analyses, ddragon
    )

    my_syn_score, my_duo_note = _compute_synergy_component(
        my_picks, my_comp, all_roles_meta, analyses, duo_edges, ddragon
    )
    en_syn_score, en_duo_note = _compute_synergy_component(
        enemy_picks, enemy_comp, all_roles_meta, analyses, duo_edges, ddragon
    )

    my_struct_score, my_struct_ok, my_struct_warn = _compute_structure_component(my_comp, enemy_comp)
    en_struct_score, en_struct_ok, en_struct_warn = _compute_structure_component(enemy_comp, my_comp)

    # Personal Edge — STRICTLY the local user's own champion (Riot compliant)
    self_slot = next((s for s in draft.my_team if s.is_self and s.champion_name), None)
    self_champ = self_slot.champion_name if self_slot else ""
    self_role = (
        next((r for c, r in my_picks if c.lower() == self_champ.lower()), draft.local_role or "MIDDLE")
        if self_champ
        else (draft.local_role or "MIDDLE")
    )
    self_meta = _meta_stat_for_pick(self_champ, self_role, all_roles_meta, analyses, ddragon)[0] if self_champ else None
    personal_delta, personal_champ, personal_note = _compute_personal_edge(
        self_champ,
        self_role,
        profile,
        ddragon,
        avg_meta_wr=float(self_meta.win_rate) if self_meta else 50.0,
    )

    enemy_total = int(
        round(
            _clamp(
                0.24 * en_wr_score
                + 0.28 * en_matchup_score
                + 0.24 * en_syn_score
                + 0.24 * en_struct_score,
                20.0,
                99.0,
            )
        )
    )
    my_total = int(
        round(
            _clamp(
                0.24 * my_wr_score
                + 0.28 * my_matchup_score
                + 0.24 * my_syn_score
                + 0.24 * my_struct_score
                + personal_delta,
                20.0,
                99.0,
            )
        )
    )

    def _build_highlights(
        duo_note: str,
        struct_ok: list[str],
        arch: str,
        avg_wr: float,
    ) -> list[str]:
        items: list[str] = []
        if duo_note:
            items.append(duo_note)
        for s in struct_ok:
            if len(items) < 2 and s not in items:
                items.append(s)
        if len(items) < 2 and avg_wr >= 51.2:
            items.append(f"High meta WR ({avg_wr:.1f}%)")
        if len(items) < 2 and arch and arch != "Balanced":
            items.append(arch)
        return items[:2]

    def _build_warnings(struct_warn: list[str], off_roles: int, avg_wr: float) -> list[str]:
        if struct_warn:
            return struct_warn[:1]
        if off_roles > 0:
            return [f"{off_roles} off-role pick{'s' if off_roles > 1 else ''}"]
        if avg_wr <= 48.2:
            return [f"Low meta WR ({avg_wr:.1f}%)"]
        return []

    edge_score = my_total - enemy_total
    return CompScorecard(
        my_team=TeamCompScore(
            score=my_total,
            grade=_grade_for_score(my_total),
            win_rate_score=my_wr_score,
            matchup_score=my_matchup_score,
            synergy_score=my_syn_score,
            structure_score=my_struct_score,
            avg_meta_wr=my_avg_wr,
            archetype=my_comp.comp_archetype,
            highlights=_build_highlights(my_duo_note, my_struct_ok, my_comp.comp_archetype, my_avg_wr),
            warnings=_build_warnings(my_struct_warn, my_off_role, my_avg_wr),
        ),
        enemy_team=TeamCompScore(
            score=enemy_total,
            grade=_grade_for_score(enemy_total),
            win_rate_score=en_wr_score,
            matchup_score=en_matchup_score,
            synergy_score=en_syn_score,
            structure_score=en_struct_score,
            avg_meta_wr=en_avg_wr,
            archetype=enemy_comp.comp_archetype,
            highlights=_build_highlights(en_duo_note, en_struct_ok, enemy_comp.comp_archetype, en_avg_wr),
            warnings=_build_warnings(en_struct_warn, en_off_role, en_avg_wr),
        ),
        edge_score=edge_score,
        verdict=_verdict_for_edge(edge_score),
        personal_delta=personal_delta,
        personal_champion=personal_champ,
        personal_note=personal_note,
        key_matchup_note=key_matchup_note,
        generated_at=time.time(),
    )
