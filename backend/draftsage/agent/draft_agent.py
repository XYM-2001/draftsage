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
from draftsage.llm.providers.heuristic import (
    _CHANNEL_RESET_THREATS,
    _HIGH_MOBILITY_DASH_THREATS,
    _KEY_PROJECTILE_THREATS,
    _ORIANNA_BALL_DELIVERY,
    _STEALTH_AMBUSH_THREATS,
    StatisticalFallbackProvider,
    prioritize_fit_tags,
)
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
    compute_team_comp,
    infer_team_role_assignments,
)
from draftsage.services.opgg_mcp import (
    AramAugmentInfo,
    ChampionMetaStats,
    OpggMcpClient,
    sort_meta_stats,
)
from draftsage.services.playstyle import (
    format_playstyle_for_prompt,
    resolve_role_playstyle_axes,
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
1. Pick ONLY from cands (OP.GG role pool); never pick/ban taken or ally-hovered.
2. PRIORITY — COUNTERS, WIN RATE & COMP FIT OVER MASTERY (`d`/`t`/`fit`, `vs+`/`syn+`, `wr`/`rk`/`sc`/`my`/`dna`):
   - #1 COMP: Avoid 4+ AP/AD (`need` crit); fit `arch`; fix 0 tank/engage/`cc:0` (`last:1`), dive/wc/melee/chan/dash.
   - #2 ORDER: `blind_pick`->`BLIND_SAFE` (no `BLIND_RISK`); `counter_pick`->`vs+`; Ban->shield `hover`/`pool_ctr`/allies/B1/`dna`; `syn+`/`wr`/`rk`.
   - #3 PERSONAL: Use `my`+`dna` (STYLE_FIT/STYLE_SHIELD); never force weak, rusty, cold, or countered mains.
3. Compliance: no teammate IDs, MMR/ELO, augment WRs, or dodge.
4. JSON ONLY: `summary`<=10w, `gap`<=8w, `picks`: 3-4 distinct `{c,tag,sc,why,risk}` (`c`=exact name, `sc`=0-100, `why`<=12w, `risk`<=7w)."""

ARAM_SYSTEM_INSTRUCTION = """You are DraftSage, a Riot-compliant ARAM & ARAM: Mayhem analyst.
RULES:
1. Return 3-4 distinct champs strictly from `cur` + `bench` (or `trade_target` if <3; advise KEEP vs SWAP vs TRADE). Never pick teammates' held champs.
2. PRIORITY: #1 5v5 ARAM comp (avoid 4+ AP/AD if pool has balance; fix 0 tank/engage, enchanter+carry, waveclear) -> #2 OP.GG ARAM `wr`/`rk` (over tier) -> #2B (Mayhem) high-tier `augs` -> #3 `my` mastery/form tie-breaker (avoid `cold`/`rusty`).
3. Riot compliance: NEVER mention "augment win rate", MMR/ELO, teammate IDs, or dodging.
4. JSON ONLY: `summary`<=10w, `gap`<=8w, `picks`: 3-4 distinct `{c,tag,sc,why,risk}` (`c`=exact name, `sc`=0-100, `why`<=12w, `risk`<=7w)."""


def _select_recent_pool_targets(
    profile: PlayerProfile | None,
    role: str,
    self_intent_champion: str,
    ddragon: DataDragonService,
    lane_meta_lows: set[str],
    max_targets: int = 3,
) -> list[dict[str, Any]]:
    """Select up to `max_targets` non-cold, role-valid recent/comfort champions for ban protection."""
    if profile is None or max_targets <= 0:
        return []
    role_up = (role or "MIDDLE").strip().upper()
    self_low = (self_intent_champion or "").strip().lower()
    seen_lows: set[str] = {self_low} if self_low else set()
    now_ms = int(time.time() * 1000)

    ranked_recent: list[tuple[float, dict[str, Any]]] = []
    for rc in getattr(profile, "recent_champions", []) or []:
        cname = str(getattr(rc, "champion_name", "") or "").strip()
        if not cname:
            continue
        low = cname.lower()
        if low in seen_lows:
            continue
        rc_role = str(getattr(rc, "primary_role", "") or "").strip().upper()
        if rc_role != role_up or rc_role == "ARAM":
            continue
        games = int(getattr(rc, "games", 0) or 0)
        rc_recent = int(getattr(rc, "recent_games", 0) or 0)
        rc_wr = float(getattr(rc, "win_rate", 50.0) or 50.0)
        streak = str(getattr(rc, "recent_streak", "") or "").strip().upper()
        if games <= 0:
            continue
        if games >= 5 and rc_wr <= 40.0:
            seen_lows.add(low)
            continue
        eff_recent = rc_recent if rc_recent > 0 else games
        priority = (
            float(eff_recent) * 3.0
            + (2.0 if rc_recent >= 2 else 0.0)
            + (1.5 if streak.startswith("W") else 0.0)
            + (1.0 if rc_wr >= 50.0 else 0.0)
            + min(games, 40) * 0.05
        )
        ranked_recent.append(
            (
                priority,
                {
                    "champion": cname,
                    "recent_games": rc_recent,
                    "games": games,
                    "win_rate": round(rc_wr, 1),
                    "_eff_recent": eff_recent,
                },
            )
        )
    ranked_recent.sort(key=lambda pair: pair[0], reverse=True)

    chosen: list[dict[str, Any]] = []
    for _, item in ranked_recent:
        low = item["champion"].lower()
        if low in seen_lows:
            continue
        seen_lows.add(low)
        chosen.append(item)
        if len(chosen) >= max_targets:
            break

    if len(chosen) < max_targets:
        for m in getattr(profile, "masteries", []) or []:
            cname = str(getattr(m, "champion_name", "") or "").strip()
            if not cname:
                continue
            low = cname.lower()
            if low in seen_lows:
                continue
            pts = int(getattr(m, "mastery_points", 0) or 0)
            if pts < 25_000:
                continue
            lpt = int(getattr(m, "last_play_time", 0) or 0)
            if 0 < lpt < 1e11:
                lpt *= 1000
            if lpt > 0 and ((now_ms - lpt) / 86_400_000.0) > 180.0:
                seen_lows.add(low)
                continue
            d_info = ddragon.get_by_name(cname)
            d_roles = {str(r).upper() for r in (d_info.roles if d_info else [])}
            if low not in lane_meta_lows and role_up not in d_roles:
                continue
            seen_lows.add(low)
            chosen.append(
                {
                    "champion": d_info.name if d_info else cname,
                    "recent_games": 0,
                    "games": 0,
                    "win_rate": 50.0,
                    "_eff_recent": 0,
                }
            )
            if len(chosen) >= max_targets:
                break

    if len(chosen) < max_targets:
        for cname_raw in getattr(profile, "comfort_pool", []) or []:
            cname = str(cname_raw or "").strip()
            if not cname:
                continue
            low = cname.lower()
            if low in seen_lows or low not in lane_meta_lows:
                continue
            seen_lows.add(low)
            d_info = ddragon.get_by_name(cname)
            chosen.append(
                {
                    "champion": d_info.name if d_info else cname,
                    "recent_games": 0,
                    "games": 0,
                    "win_rate": 50.0,
                    "_eff_recent": 0,
                }
            )
            if len(chosen) >= max_targets:
                break

    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(chosen[:max_targets]):
        eff_r = int(entry.pop("_eff_recent", 0) or 0)
        g = int(entry.get("games", 0) or 0)
        if idx == 0:
            weight = 1.00 if (eff_r >= 2 or g >= 3) else 0.80
        elif idx == 1:
            weight = 0.80 if eff_r >= 2 else 0.65
        else:
            weight = 0.65 if eff_r >= 2 else 0.55
        entry["weight"] = weight
        out.append(entry)
    return out


def _trim_board_synergies(
    entries: list[dict[str, Any]],
    top_n: int = 16,
    bottom_n: int = 8,
) -> list[dict[str, Any]]:
    """Preserve BOTH top positive duos and bottom negative anti-synergies (deduped)."""
    sorted_entries = sorted(
        entries,
        key=lambda x: (
            float(x["synergy_delta"]) if x.get("synergy_delta") is not None else 0.0,
            float(x["win_rate"]) if x.get("win_rate") is not None else 50.0,
        ),
        reverse=True,
    )
    ranked: list[dict[str, Any]] = []
    seen_all: set[str] = set()
    for item in sorted_entries:
        key = str(item.get("ally", "")).lower()
        if not key or key in seen_all:
            continue
        seen_all.add(key)
        ranked.append(item)
    if len(ranked) <= top_n + bottom_n:
        return ranked
    return [*ranked[:top_n], *ranked[-bottom_n:]]


def _short_aug_tag(aug: dict[str, Any]) -> str:
    """Format a compact Riot-compliant Mayhem augment tag: Name(T#,rarity,effect)."""
    parts = [f"T{aug.get('tier', 3)}"]
    rarity = str(aug.get("rarity", "") or "").lower()
    if rarity and rarity != "unknown":
        parts.append("pris" if rarity == "prismatic" else rarity[:3])
    desc = str(aug.get("description", "") or "").lower()
    if desc:
        for kw, label in (
            ("shield", "shd"),
            ("heal", "heal"),
            ("burn", "burn"),
            ("crit", "crit"),
            ("attack speed", "as"),
            ("movement speed", "ms"),
            ("ability haste", "ah"),
            ("dash", "dash"),
            ("range", "rng"),
            ("ultimate", "ult"),
            ("armor", "arm"),
            ("health", "hp"),
            ("true damage", "true"),
        ):
            if kw in desc:
                parts.append(label)
                break
    return f"{aug['name']}({','.join(parts)})"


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
        self._bg_warm_tasks: set[asyncio.Task[Any]] = set()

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

        def _trait_lookup(cname: str) -> tuple[list[str], str]:
            ci = self.ddragon.get_by_name(cname)
            return (list(ci.traits), ci.damage_type) if ci else ([], "")

        aram_meta_all = await self.opgg.get_aram_meta(
            mayhem=is_mayhem,
            extra_champions=extra_tuples,
            fetch_live=enrich_live_matchups,
            trait_lookup=_trait_lookup,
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
            "has_real_riot_profile": profile.data_source != "demo_profile",
            "has_real_masteries": bool(profile.masteries),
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

        raw_local_role = (draft.local_role or "").strip().upper()
        raw_profile_role = (profile.primary_role or "").strip().upper()
        if raw_local_role in _ROLES:
            role = raw_local_role
        elif raw_profile_role in _ROLES:
            role = raw_profile_role
        else:
            taken_roles = {
                (s.assigned_role or "").strip().upper()
                for s in draft.my_team
                if not s.is_self and (s.assigned_role or "").strip().upper() in _ROLES
            }
            open_roles = [r for r in _ROLES if r not in taken_roles]
            role = open_roles[0] if len(open_roles) == 1 else "MIDDLE"
        turn_type = turn_override or draft.turn_action_type or "pick"
        if turn_type not in {"ban", "pick"}:
            turn_type = "pick"

        # 1. Gather OP.GG meta across ALL 5 roles (win-rate-first, zero tier truncation; pre-warmed in cache)
        all_roles_meta = await self.opgg.get_all_roles_meta()
        role_meta_raw = list(all_roles_meta.get(role, []))
        opgg_source = role_meta_raw[0].data_source if role_meta_raw else "offline_meta_snapshot"

        # 2. Build candidate universe strictly from verified OP.GG champions for this role.
        #    Keep `cross_role_lookup` ONLY for board matchup/synergy/ban-clue lookups — NEVER copy
        #    a champion's main-lane OP.GG stats into a role where OP.GG has no build/entry (e.g. Mid Annie -> Support).
        candidate_map: dict[str, ChampionMetaStats] = {
            m.champion_name.lower(): m.model_copy() for m in role_meta_raw
        }

        cross_role_lookup: dict[str, ChampionMetaStats] = {}
        for r_stats in all_roles_meta.values():
            for entry in r_stats:
                key = entry.champion_name.lower()
                if key not in cross_role_lookup or entry.pick_rate > cross_role_lookup[key].pick_rate:
                    cross_role_lookup[key] = entry

        # Pad from Data Dragon ONLY when running on sparse offline snapshots or if fewer than
        # MIN_RECOMMENDATION_CHOICES verified role champions exist — using conservative neutral defaults.
        if (opgg_source == "offline_meta_snapshot" and len(candidate_map) < 18) or len(
            candidate_map
        ) < MIN_RECOMMENDATION_CHOICES:
            for info in self.ddragon.list_by_role(role):
                low = info.name.lower()
                if low not in candidate_map:
                    candidate_map[low] = ChampionMetaStats(
                        champion_name=info.name,
                        role=role,
                        tier=4,
                        win_rate=49.5,
                        pick_rate=max(self.opgg.min_pick_rate, 1.0),
                        ban_rate=1.0,
                        data_source="offline_meta_snapshot",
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
        self_slot = next((s for s in draft.my_team if s.is_self), None)
        self_intent_champion = (
            self_slot.intent_champion_name if self_slot and not self_slot.locked_in else ""
        ) or ""
        unavailable = set(banned_champs) | {
            s.champion_name
            for s in (*draft.my_team, *draft.their_team)
            if s.champion_name and not (s.is_self and not s.locked_in)
        }
        if turn_type == "ban":
            unavailable |= {a for a in allies_hovered if a}
            if self_intent_champion:
                unavailable.add(self_intent_champion)
        elif turn_type == "pick" and allies_hovered:
            self_low_keep = self_intent_champion.lower()
            ally_hover_excl = {a for a in allies_hovered if a and a.lower() != self_low_keep}
            if ally_hover_excl:
                base_unavail_low = {u.lower() for u in unavailable}
                hover_excl_low = {a.lower() for a in ally_hover_excl}
                remaining_role_cands = [
                    m
                    for m in full_lane_meta
                    if m.champion_name.lower() not in base_unavail_low
                    and m.champion_name.lower() not in hover_excl_low
                ]
                if len(remaining_role_cands) >= MIN_RECOMMENDATION_CHOICES:
                    unavailable |= ally_hover_excl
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

        # Compute allied comp strictly over OTHER 4 allies so the player's own hover never masks a 3-AP/3-AD skew!
        allies_comp = compute_team_comp(ally_non_self_slots, self.ddragon, is_enemy=False)
        enemies_comp = compute_team_comp(draft.their_team, self.ddragon, is_enemy=True)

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

            # Pre-fetch uncached Signal A (enemy duo partner) + Signal B (enemy lane ban) IN PARALLEL (<=0.40s!)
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
                            timeout=0.40,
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

            # Signal D: Enemy Comp-Need & Wombo Combo Inference (damage balance, frontline/engage, Yasuo/Orianna)
            seen_pred = {p["champion"].lower() for p in predicted_lane_opponents}
            if len(enemy_champs) >= 2 and len(predicted_lane_opponents) < 3:
                enemy_need_dmg = enemies_comp.needed_damage_type
                enemy_need_fl = (
                    enemies_comp.picked_count >= 2
                    and enemies_comp.tank_count == 0
                    and role in {"TOP", "JUNGLE", "UTILITY"}
                )
                enemy_champs_low = {e.lower() for e in enemy_champs}
                enemy_has_yasuo = "yasuo" in enemy_champs_low
                enemy_has_orianna = "orianna" in enemy_champs_low
                if enemy_need_dmg or enemy_need_fl or enemy_has_yasuo or enemy_has_orianna:
                    comp_pred_candidates: list[tuple[float, float, ChampionMetaStats, str]] = []
                    for m in full_lane_meta:
                        m_low = m.champion_name.lower()
                        if m_low in unavailable_low or m_low in seen_pred or m.pick_rate < min_pred_pr:
                            continue
                        m_info = self.ddragon.get_by_name(m.champion_name)
                        if not m_info:
                            continue
                        m_traits = set(m_info.traits)
                        bonus = 0.0
                        reasons_d: list[str] = []
                        if enemy_need_dmg and m_info.damage_type == enemy_need_dmg:
                            bonus += 4.5
                            reasons_d.append(f"fixes enemy {enemy_need_dmg} deficit")
                        if enemy_need_fl and m_traits.intersection({"tank", "frontline", "engage"}):
                            bonus += 3.5
                            reasons_d.append("supplies missing enemy frontline/engage")
                        if enemy_has_yasuo and "knockup" in m_traits:
                            bonus += 5.0
                            reasons_d.append("enables Yasuo knockup combo")
                        if enemy_has_orianna and m_low in _ORIANNA_BALL_DELIVERY:
                            bonus += 4.0
                            reasons_d.append("delivers Orianna Shockwave ball")
                        if bonus > 0.0:
                            score_d = bonus + m.pick_rate * 0.45 + max(0.0, m.win_rate - 48.0) * 0.9
                            comp_pred_candidates.append(
                                (score_d, m.win_rate, m, ", ".join(reasons_d[:2]))
                            )
                    comp_pred_candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
                    max_d = min(2, 3 - len(predicted_lane_opponents))
                    for _, _, m, reason_txt in comp_pred_candidates[:max_d]:
                        predicted_lane_opponents.append(
                            {
                                "champion": m.champion_name,
                                "role": role,
                                "win_rate": m.win_rate,
                                "pick_rate": m.pick_rate,
                                "signal": "comp_need",
                                "reason": f"Enemy comp fit ({reason_txt} · {m.pick_rate:.1f}% PR)",
                            }
                        )
                        seen_pred.add(m.champion_name.lower())

            # Signal C: Fill remaining slots (up to 3) with top unbanned meta threats in your lane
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

        def _merge_matchup_edges(
            existing_list: list[dict[str, Any]],
            new_edges: list[Any],
            limit: int,
        ) -> list[dict[str, Any]]:
            merged: dict[str, dict[str, Any]] = {}
            for item in existing_list:
                opp = str(item.get("opponent", "")).lower()
                if opp:
                    merged[opp] = item
            # Live OP.GG edges take precedence over baseline snapshot edges
            ordered: list[dict[str, Any]] = []
            seen: set[str] = set()
            for edge in new_edges:
                d = edge.model_dump(mode="json") if hasattr(edge, "model_dump") else dict(edge)
                opp = str(d.get("opponent", "")).lower()
                if not opp or opp in seen:
                    continue
                seen.add(opp)
                ordered.append(d)
            for opp, item in merged.items():
                if opp not in seen:
                    seen.add(opp)
                    ordered.append(item)
            return ordered[:limit]

        role_meta_by_role: dict[str, dict[str, ChampionMetaStats]] = {
            r_name.upper(): {e.champion_name.lower(): e for e in r_stats}
            for r_name, r_stats in all_roles_meta.items()
        }
        def _replace_seed_with_live(
            live_stats: ChampionMetaStats,
            seed_meta: ChampionMetaStats | None,
        ) -> bool:
            if (len(live_stats.weak_against) + len(live_stats.strong_against)) >= 8:
                return True
            return bool(
                seed_meta is not None
                and seed_meta.data_source == "offline_meta_snapshot"
                and live_stats.data_source in {"opgg_mcp", "opgg_cached"}
            )

        enemy_weak_cross_fb: set[str] = set()
        enemy_strong_cross_fb: set[str] = set()
        pred_weak_cross_fb: set[str] = set()
        pred_strong_cross_fb: set[str] = set()
        self_intent_weak_cross_fb = False
        ally_hover_weak_cross_fb: set[str] = set()
        enemy_seed_meta_by_name: dict[str, ChampionMetaStats | None] = {}
        pred_seed_meta_by_name: dict[str, ChampionMetaStats | None] = {}
        self_intent_seed_meta: ChampionMetaStats | None = None
        ally_hover_seed_meta_by_name: dict[str, ChampionMetaStats | None] = {}

        # Seed from 0ms cached live OP.GG data & lane snapshots first so Stage 1 non-LLM push is instant!
        enemy_role_by_name = {
            info_dict["champion"].lower(): r_key
            for r_key, info_dict in enemy_role_assignments.items()
        }
        for enemy_name in enemy_champs:
            erole = enemy_role_by_name.get(enemy_name.lower(), role)
            cached_live = self.opgg.get_cached_champion_analysis(enemy_name, erole)
            role_meta = role_meta_by_role.get(erole.upper(), {}).get(enemy_name.lower())
            enemy_seed_meta_by_name[enemy_name] = role_meta
            base_meta = role_meta if role_meta is not None else cross_role_lookup.get(enemy_name.lower())
            base_weak = [w.model_dump(mode="json") for w in base_meta.weak_against[:20]] if (base_meta and base_meta.weak_against) else []
            base_strong = [s.model_dump(mode="json") for s in base_meta.strong_against[:20]] if (base_meta and base_meta.strong_against) else []
            drop_seed = bool(cached_live and (role_meta is None or _replace_seed_with_live(cached_live, role_meta)))
            if cached_live and cached_live.weak_against:
                seed_weak = [] if drop_seed else base_weak
                enemy_board_weaknesses[enemy_name] = _merge_matchup_edges(seed_weak, cached_live.weak_against, 30)
            elif base_weak:
                enemy_board_weaknesses[enemy_name] = base_weak[:30]
                if role_meta is None:
                    enemy_weak_cross_fb.add(enemy_name)
            if cached_live and cached_live.strong_against:
                seed_strong = [] if drop_seed else base_strong
                enemy_board_strengths[enemy_name] = _merge_matchup_edges(seed_strong, cached_live.strong_against, 25)
            elif base_strong:
                enemy_board_strengths[enemy_name] = base_strong[:25]
                if role_meta is None:
                    enemy_strong_cross_fb.add(enemy_name)

        for pred in predicted_lane_opponents:
            pname = pred["champion"]
            cached_live = self.opgg.get_cached_champion_analysis(pname, role)
            role_meta = role_meta_by_role.get(role.upper(), {}).get(pname.lower())
            pred_seed_meta_by_name[pname] = role_meta
            base_meta = role_meta if role_meta is not None else cross_role_lookup.get(pname.lower())
            base_weak = [w.model_dump(mode="json") for w in base_meta.weak_against[:15]] if (base_meta and base_meta.weak_against) else []
            base_strong = [s.model_dump(mode="json") for s in base_meta.strong_against[:15]] if (base_meta and base_meta.strong_against) else []
            drop_seed = bool(cached_live and (role_meta is None or _replace_seed_with_live(cached_live, role_meta)))
            if cached_live and cached_live.weak_against:
                seed_weak = [] if drop_seed else base_weak
                predicted_enemy_weaknesses[pname] = _merge_matchup_edges(seed_weak, cached_live.weak_against, 20)
            elif base_weak:
                predicted_enemy_weaknesses[pname] = base_weak[:20]
                if role_meta is None:
                    pred_weak_cross_fb.add(pname)
            if cached_live and cached_live.strong_against:
                seed_strong = [] if drop_seed else base_strong
                predicted_enemy_strengths[pname] = _merge_matchup_edges(seed_strong, cached_live.strong_against, 20)
            elif base_strong:
                predicted_enemy_strengths[pname] = base_strong[:20]
                if role_meta is None:
                    pred_strong_cross_fb.add(pname)

        ally_role_by_name = {
            info_dict["champion"].lower(): r_key
            for r_key, info_dict in ally_role_assignments.items()
        }
        ally_syn_cross_fb: set[str] = set()
        for ally_name in ally_champs:
            arole = ally_role_by_name.get(ally_name.lower(), "")
            cached_syns = (
                self.opgg.get_cached_champion_synergies(ally_name, arole, role)
                if arole and arole != role
                else None
            )
            merged_map: dict[str, dict[str, Any]] = {}
            a_role_meta = role_meta_by_role.get(arole.upper(), {}).get(ally_name.lower()) if arole else None
            a_meta = a_role_meta if a_role_meta is not None else cross_role_lookup.get(ally_name.lower())
            if (a_role_meta is not None or not cached_syns) and a_meta and a_meta.synergies:
                for edge in a_meta.synergies[:12]:
                    merged_map[edge.ally.lower()] = edge.model_dump(mode="json")
                if a_role_meta is None and not cached_syns:
                    ally_syn_cross_fb.add(ally_name)
            if cached_syns:
                for edge in cached_syns[:24]:
                    merged_map[edge.ally.lower()] = edge.model_dump(mode="json")
            if merged_map:
                # Preserve BOTH top positive duos AND bottom negative anti-synergies (up to 24 total)
                ally_board_synergies[ally_name] = _trim_board_synergies(list(merged_map.values()))

        self_intent_weaknesses: list[dict[str, Any]] = []
        if turn_type == "ban" and self_intent_champion:
            cached_self = self.opgg.get_cached_champion_analysis(self_intent_champion, role)
            s_role_meta = role_meta_by_role.get(role.upper(), {}).get(self_intent_champion.lower())
            self_intent_seed_meta = s_role_meta
            s_meta = s_role_meta if s_role_meta is not None else cross_role_lookup.get(self_intent_champion.lower())
            base_self_weak = (
                [w.model_dump(mode="json") for w in s_meta.weak_against[:20]]
                if (s_meta and s_meta.weak_against)
                else []
            )
            drop_self_seed = bool(
                cached_self and (s_role_meta is None or _replace_seed_with_live(cached_self, s_role_meta))
            )
            if cached_self and cached_self.weak_against:
                seed_self_weak = [] if drop_self_seed else base_self_weak
                self_intent_weaknesses = _merge_matchup_edges(seed_self_weak, cached_self.weak_against, 25)
            elif base_self_weak:
                self_intent_weaknesses = base_self_weak[:25]
                if s_role_meta is None:
                    self_intent_weak_cross_fb = True

        ally_hover_weaknesses: dict[str, list[dict[str, Any]]] = {}
        ally_hover_targets: list[tuple[str, str]] = []
        if turn_type == "ban":
            self_low = self_intent_champion.lower()
            for r_key, info_dict in ally_role_assignments.items():
                cname = str(info_dict.get("champion", "") or "")
                if (
                    not cname
                    or r_key == role
                    or cname.lower() == self_low
                    or any(cname.lower() == ex.lower() for ex, _ in ally_hover_targets)
                ):
                    continue
                ally_hover_targets.append((cname, r_key))
                cached_ah = self.opgg.get_cached_champion_analysis(cname, r_key)
                ah_role_meta = role_meta_by_role.get(r_key.upper(), {}).get(cname.lower())
                ally_hover_seed_meta_by_name[cname] = ah_role_meta
                ah_meta = ah_role_meta if ah_role_meta is not None else cross_role_lookup.get(cname.lower())
                base_ah_weak = (
                    [w.model_dump(mode="json") for w in ah_meta.weak_against[:12]]
                    if (ah_meta and ah_meta.weak_against)
                    else []
                )
                drop_ah_seed = bool(
                    cached_ah and (ah_role_meta is None or _replace_seed_with_live(cached_ah, ah_role_meta))
                )
                if cached_ah and cached_ah.weak_against:
                    seed_ah_weak = [] if drop_ah_seed else base_ah_weak
                    ally_hover_weaknesses[cname] = _merge_matchup_edges(
                        seed_ah_weak, cached_ah.weak_against, 15
                    )
                elif base_ah_weak:
                    ally_hover_weaknesses[cname] = base_ah_weak[:15]
                    if ah_role_meta is None:
                        ally_hover_weak_cross_fb.add(cname)
                if len(ally_hover_targets) >= 4:
                    break

        recent_pool_targets: list[dict[str, Any]] = []
        recent_pool_weaknesses: dict[str, list[dict[str, Any]]] = {}
        recent_pool_weak_cross_fb: set[str] = set()
        recent_pool_seed_meta_by_name: dict[str, ChampionMetaStats | None] = {}
        if turn_type == "ban":
            lane_meta_lows_ban = {m.champion_name.lower() for m in full_lane_meta if m.champion_name}
            recent_pool_targets = _select_recent_pool_targets(
                profile=profile,
                role=role,
                self_intent_champion=self_intent_champion,
                ddragon=self.ddragon,
                lane_meta_lows=lane_meta_lows_ban,
                max_targets=3,
            )
            for rt in recent_pool_targets:
                rt_name = str(rt.get("champion") or "")
                if not rt_name:
                    continue
                cached_rt = self.opgg.get_cached_champion_analysis(rt_name, role)
                rt_role_meta = role_meta_by_role.get(role.upper(), {}).get(rt_name.lower())
                recent_pool_seed_meta_by_name[rt_name] = rt_role_meta
                rt_meta = rt_role_meta if rt_role_meta is not None else cross_role_lookup.get(rt_name.lower())
                base_rt_weak = (
                    [w.model_dump(mode="json") for w in rt_meta.weak_against[:15]]
                    if (rt_meta and rt_meta.weak_against)
                    else []
                )
                drop_rt_seed = bool(
                    cached_rt and (rt_role_meta is None or _replace_seed_with_live(cached_rt, rt_role_meta))
                )
                if cached_rt and cached_rt.weak_against:
                    seed_rt_weak = [] if drop_rt_seed else base_rt_weak
                    recent_pool_weaknesses[rt_name] = _merge_matchup_edges(
                        seed_rt_weak, cached_rt.weak_against, 20
                    )
                elif base_rt_weak:
                    recent_pool_weaknesses[rt_name] = base_rt_weak[:20]
                    if rt_role_meta is None:
                        recent_pool_weak_cross_fb.add(rt_name)

        # Live OP.GG MCP parallel enrichment for revealed/guessed lane opponents + ally Support/allies!
        if enrich_live_matchups:
            critical_coros: list[Awaitable[tuple[str, str, Any]]] = []
            secondary_coros: list[Awaitable[tuple[str, str, Any]]] = []

            async def _fetch_enemy_counters(kind: str, cname: str, erole: str) -> tuple[str, str, Any]:
                res = await self.opgg.get_champion_analysis(cname, erole)
                return (kind, cname, res)

            async def _fetch_ally_syn(cname: str, arole: str) -> tuple[str, str, Any]:
                res = await self.opgg.get_champion_synergies(cname, arole, role)
                return ("ally_syn", cname, res)

            # Enrich direct enemy lane opponent + enemy partner + up to 2 other revealed enemies
            critical_enemy_keys: set[tuple[str, str]] = set()
            enemy_targets: list[tuple[str, str]] = []
            if direct_enemy_entry:
                enemy_targets.append((direct_enemy_entry["champion"], role))
                critical_enemy_keys.add((direct_enemy_entry["champion"].lower(), role.upper()))
            if is_bot_duo and enemy_lane_partner and enemy_lane_partner != enemy_lane_opponent:
                enemy_targets.append((enemy_lane_partner, partner_role))
                critical_enemy_keys.add((enemy_lane_partner.lower(), partner_role.upper()))
            for r_key, info_dict in enemy_role_assignments.items():
                cname = info_dict["champion"]
                if not any(cname.lower() == existing.lower() for existing, _ in enemy_targets):
                    enemy_targets.append((cname, r_key))
                if len(enemy_targets) >= 4:
                    break
            for cname, erole in enemy_targets:
                if self.opgg.get_cached_champion_analysis(cname, erole) is None:
                    coro = _fetch_enemy_counters("enemy", cname, erole)
                    if (cname.lower(), erole.upper()) in critical_enemy_keys:
                        critical_coros.append(coro)
                    else:
                        secondary_coros.append(coro)

            # Enrich player's own hovered champion (critical), top recent role mains & teammates' hovered weaknesses on Ban turns
            if turn_type == "ban" and self_intent_champion:
                if self.opgg.get_cached_champion_analysis(self_intent_champion, role) is None:
                    critical_coros.append(_fetch_enemy_counters("self_intent", self_intent_champion, role))
            if turn_type == "ban":
                for idx_rt, rt in enumerate(recent_pool_targets):
                    rt_name = str(rt.get("champion") or "")
                    if not rt_name or self.opgg.get_cached_champion_analysis(rt_name, role) is not None:
                        continue
                    if not self_intent_champion:
                        if idx_rt < 2:
                            critical_coros.append(_fetch_enemy_counters("recent_pool", rt_name, role))
                        else:
                            secondary_coros.append(_fetch_enemy_counters("recent_pool", rt_name, role))
                    elif idx_rt < 2:
                        secondary_coros.append(_fetch_enemy_counters("recent_pool", rt_name, role))
            if turn_type == "ban":
                for cname, arole in ally_hover_targets:
                    if self.opgg.get_cached_champion_analysis(cname, arole) is None:
                        secondary_coros.append(_fetch_enemy_counters("ally_hover", cname, arole))

            # Enrich top 3 predicted (guessed) enemy lane opponents if enemy hasn't revealed our lane yet (secondary)
            if not direct_enemy_entry:
                for pred in predicted_lane_opponents[:3]:
                    if self.opgg.get_cached_champion_analysis(pred["champion"], role) is None:
                        secondary_coros.append(_fetch_enemy_counters("predicted", pred["champion"], role))

            # Enrich ally duo partner FIRST (critical) + other revealed/hovered allies (secondary)
            critical_ally_keys: set[tuple[str, str]] = set()
            ally_targets: list[tuple[str, str]] = []
            if ally_lane_partner and partner_role:
                ally_targets.append((ally_lane_partner, partner_role))
                critical_ally_keys.add((ally_lane_partner.lower(), partner_role.upper()))
            for r_key, info_dict in ally_role_assignments.items():
                cname = info_dict["champion"]
                if r_key != role and not any(cname.lower() == existing.lower() for existing, _ in ally_targets):
                    ally_targets.append((cname, r_key))
                if len(ally_targets) >= 4:
                    break
            for cname, arole in ally_targets:
                if self.opgg.get_cached_champion_synergies(cname, arole, role) is None:
                    coro = _fetch_ally_syn(cname, arole)
                    if (cname.lower(), arole.upper()) in critical_ally_keys:
                        critical_coros.append(coro)
                    else:
                        secondary_coros.append(coro)

            def _apply_live_result(item: Any) -> None:
                if not isinstance(item, tuple):
                    return
                kind, cname, data = item
                if kind == "enemy" and isinstance(data, ChampionMetaStats):
                    drop_seed = _replace_seed_with_live(data, enemy_seed_meta_by_name.get(cname))
                    if data.weak_against:
                        base_w = (
                            []
                            if (cname in enemy_weak_cross_fb or drop_seed)
                            else enemy_board_weaknesses.get(cname, [])
                        )
                        enemy_board_weaknesses[cname] = _merge_matchup_edges(
                            base_w, data.weak_against, 30
                        )
                    if data.strong_against:
                        base_s = (
                            []
                            if (cname in enemy_strong_cross_fb or drop_seed)
                            else enemy_board_strengths.get(cname, [])
                        )
                        enemy_board_strengths[cname] = _merge_matchup_edges(
                            base_s, data.strong_against, 25
                        )
                elif kind == "self_intent" and isinstance(data, ChampionMetaStats) and data.weak_against:
                    drop_seed = _replace_seed_with_live(data, self_intent_seed_meta)
                    nonlocal self_intent_weaknesses
                    base_si = [] if (self_intent_weak_cross_fb or drop_seed) else self_intent_weaknesses
                    self_intent_weaknesses = _merge_matchup_edges(
                        base_si, data.weak_against, 25
                    )
                elif kind == "recent_pool" and isinstance(data, ChampionMetaStats) and data.weak_against:
                    drop_seed = _replace_seed_with_live(data, recent_pool_seed_meta_by_name.get(cname))
                    base_rp = (
                        []
                        if (cname in recent_pool_weak_cross_fb or drop_seed)
                        else recent_pool_weaknesses.get(cname, [])
                    )
                    recent_pool_weaknesses[cname] = _merge_matchup_edges(
                        base_rp, data.weak_against, 20
                    )
                elif kind == "ally_hover" and isinstance(data, ChampionMetaStats) and data.weak_against:
                    drop_seed = _replace_seed_with_live(data, ally_hover_seed_meta_by_name.get(cname))
                    base_ah = (
                        []
                        if (cname in ally_hover_weak_cross_fb or drop_seed)
                        else ally_hover_weaknesses.get(cname, [])
                    )
                    ally_hover_weaknesses[cname] = _merge_matchup_edges(
                        base_ah, data.weak_against, 15
                    )
                elif kind == "predicted" and isinstance(data, ChampionMetaStats):
                    drop_seed = _replace_seed_with_live(data, pred_seed_meta_by_name.get(cname))
                    if data.weak_against:
                        base_pw = (
                            []
                            if (cname in pred_weak_cross_fb or drop_seed)
                            else predicted_enemy_weaknesses.get(cname, [])
                        )
                        predicted_enemy_weaknesses[cname] = _merge_matchup_edges(
                            base_pw, data.weak_against, 20
                        )
                    if data.strong_against:
                        base_ps = (
                            []
                            if (cname in pred_strong_cross_fb or drop_seed)
                            else predicted_enemy_strengths.get(cname, [])
                        )
                        predicted_enemy_strengths[cname] = _merge_matchup_edges(
                            base_ps, data.strong_against, 20
                        )
                elif kind == "ally_syn" and isinstance(data, list) and data:
                    existing = (
                        {}
                        if cname in ally_syn_cross_fb
                        else {
                            e["ally"].lower(): e for e in ally_board_synergies.get(cname, [])
                        }
                    )
                    for edge in data:
                        existing[edge.ally.lower()] = edge.model_dump(mode="json")
                    ally_board_synergies[cname] = _trim_board_synergies(list(existing.values()))

            if critical_coros or secondary_coros:
                t_enrich = time.perf_counter()
                critical_tasks = [asyncio.create_task(c) for c in critical_coros]
                secondary_tasks = [asyncio.create_task(c) for c in secondary_coros]

                def _harvest(done_set: set[asyncio.Task[tuple[str, str, Any]]]) -> None:
                    for task in done_set:
                        try:
                            _apply_live_result(task.result())
                        except Exception:
                            continue

                if critical_tasks:
                    done_crit, pending_crit = await asyncio.wait(critical_tasks, timeout=1.6)
                    _harvest(done_crit)
                    if pending_crit:
                        logger.debug(
                            "Live OP.GG critical enrichment hit 1.6s cap (%d/%d finished); cancelling stragglers.",
                            len(done_crit),
                            len(critical_tasks),
                        )
                        for task in pending_crit:
                            task.cancel()
                        await asyncio.gather(*pending_crit, return_exceptions=True)

                if secondary_tasks:
                    sec_timeout = (
                        1.0
                        if not critical_tasks
                        else max(0.0, 1.0 - (time.perf_counter() - t_enrich))
                    )
                    if sec_timeout > 0.0:
                        done_sec, pending_sec = await asyncio.wait(
                            secondary_tasks, timeout=sec_timeout
                        )
                    else:
                        done_sec = {t for t in secondary_tasks if t.done()}
                        pending_sec = {t for t in secondary_tasks if not t.done()}
                    _harvest(done_sec)
                    if pending_sec:
                        logger.debug(
                            "Live OP.GG secondary enrichment hit 1.0s cap (%d/%d finished); cancelling stragglers.",
                            len(done_sec),
                            len(secondary_tasks),
                        )
                        for task in pending_sec:
                            task.cancel()
                        await asyncio.gather(*pending_sec, return_exceptions=True)

        trait_map: dict[str, dict[str, Any]] = {}
        all_relevant_names = (
            {m.champion_name for m in full_lane_meta}
            | set(ally_champs)
            | set(enemy_champs)
            | {p["champion"] for p in predicted_lane_opponents}
        )
        if self_intent_champion:
            all_relevant_names.add(self_intent_champion)
        if turn_type == "ban":
            all_relevant_names |= {
                m.champion_name for stats in all_roles_meta.values() for m in stats[:25]
            }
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

        if direct_enemy_entry:
            pick_position_mode = (
                "last_pick"
                if draft.enemies_remaining_to_pick == 0 and len(enemy_champs) >= 4
                else "counter_pick"
            )
        elif draft.enemies_remaining_to_pick >= 3 or len(enemy_champs) <= 1:
            pick_position_mode = "blind_pick"
        else:
            pick_position_mode = ""

        if len(ally_non_self_slots) >= 4:
            allies_remaining_to_pick = sum(1 for s in ally_non_self_slots if not s.champion_name)
        elif draft.allies_remaining_to_pick > 0:
            allies_remaining_to_pick = draft.allies_remaining_to_pick
        else:
            allies_remaining_to_pick = max(0, 4 - len(allies_locked))

        lane_matchup_read: dict[str, Any] = {
            "game_mode": "draft",
            "my_role": role,
            "partner_role": partner_role,
            "is_bot_duo": is_bot_duo,
            "pick_position_mode": pick_position_mode,
            "self_intent_champion": self_intent_champion,
            "ally_comp_archetype": allies_comp.comp_archetype,
            "enemy_comp_archetype": enemies_comp.comp_archetype,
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

        context: dict[str, Any] = {
            "game_mode": "draft",
            "turn_type": turn_type,
            "role": role,
            "my_side": draft.my_side,
            "opgg_ranking_priority": self.opgg.ranking_priority,
            "opgg_min_pick_rate": self.opgg.min_pick_rate,
            "self_intent_champion": self_intent_champion,
            "self_intent_weaknesses": self_intent_weaknesses,
            "recent_pool_targets": recent_pool_targets,
            "recent_pool_weaknesses": recent_pool_weaknesses,
            "ally_hover_weaknesses": ally_hover_weaknesses,
            "account_streak": str(getattr(profile, "account_streak", "") or ""),
            "momentum_delta": float(getattr(profile, "momentum_delta", 0.0) or 0.0),
            "recent_10_win_rate": getattr(profile, "recent_10_win_rate", None),
            "pick_position_mode": pick_position_mode,
            "enemies_remaining_to_pick": draft.enemies_remaining_to_pick,
            "allies_remaining_to_pick": allies_remaining_to_pick,
            "ally_comp_archetype": allies_comp.comp_archetype,
            "enemy_comp_archetype": enemies_comp.comp_archetype,
            "ally_roles": {
                r: v["champion"] for r, v in ally_role_assignments.items() if v.get("champion")
            },
            "has_real_riot_profile": profile.data_source != "demo_profile",
            "has_real_masteries": bool(profile.masteries),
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
            "player_playstyle": (
                profile.playstyle.model_dump(mode="json")
                if getattr(profile, "playstyle", None)
                else None
            ),
            "lane_meta": (
                self.opgg.get_lane_meta_dicts(role, full_lane_meta)
                if hasattr(self.opgg, "get_lane_meta_dicts")
                else [m.model_dump() for m in full_lane_meta]
            ),
            "all_roles_meta": (
                (
                    self.opgg.get_all_roles_meta_dicts(all_roles_meta)
                    if hasattr(self.opgg, "get_all_roles_meta_dicts")
                    else {r: [m.model_dump() for m in stats] for r, stats in all_roles_meta.items()}
                )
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
        scored_candidates: list[dict[str, Any]] | None = None,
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

        # Canonicalize LLM champion names via Data Dragon BEFORE validation, dedupe, and ban filtering;
        # drop unknown hallucinated champion names so they can never pass compliance.
        canonical_recs = []
        dropped_unknown: list[str] = []
        for r in payload.recommendations:
            raw_name = (r.champion_name or "").strip()
            info = self.ddragon.get_by_name(raw_name) if raw_name else None
            if info is None:
                dropped_unknown.append(raw_name or "<empty>")
                continue
            r.champion_name = info.name
            canonical_recs.append(r)

        unavailable_canonical = {
            (d_info.name if (d_info := self.ddragon.get_by_name(u)) else u)
            for u in unavailable
        }
        unavailable_low_set = {u.lower() for u in unavailable_canonical}
        payload.recommendations = canonical_recs

        # Enforce Riot Compliance validation (no banned/picked champs, >= 3 diverse options, no augment WR)
        violations = validate_recommendation_bundle(
            recommendations=[r.model_dump() for r in payload.recommendations],
            unavailable_champion_names=unavailable_canonical,
            narrative_text=f"{payload.strategic_summary} {payload.team_comp_gap}",
        )
        if dropped_unknown:
            violations.append(
                f"Dropped unknown hallucinated champion name(s): {', '.join(dropped_unknown)}."
            )
        # In ARAM / Mayhem, ensure LLM recommendations stick strictly to the available pool when >= 3 exist
        if game_mode in {"aram", "aram_mayhem"} and len(pool_status_map) >= MIN_RECOMMENDATION_CHOICES:
            pool_allowed = set(pool_status_map.keys())
            if any(r.champion_name.lower() not in pool_allowed for r in payload.recommendations):
                violations.append("ARAM recommendation included a champion outside your current/bench pool.")

        # In Summoner's Rift Draft Pick turns, reject off-role / non-OP.GG champions (e.g., Mid Annie in Support)
        role_pool_allowed: set[str] = set()
        if game_mode == "draft" and turn_type == "pick":
            role_pool_allowed = {
                (d_info.name if (d_info := self.ddragon.get_by_name(m.champion_name)) else m.champion_name).lower()
                for m in full_lane_meta
                if m.champion_name
            }
            if len(role_pool_allowed - unavailable_low_set) >= MIN_RECOMMENDATION_CHOICES:
                off_role_picks = [
                    r.champion_name
                    for r in payload.recommendations
                    if r.champion_name.lower() not in role_pool_allowed
                ]
                if off_role_picks:
                    violations.append(
                        f"Draft pick recommendation included off-role / non-OP.GG {role} champion(s): {', '.join(off_role_picks)}."
                    )

        compliance_notes: list[str] = []
        if violations:
            logger.warning("LLM output failed compliance post-check (%s); sanitizing via statistical engine.", violations)
            compliance_notes.append("Filtered & re-verified options to enforce Riot decision-diversity and draft legality.")
            fallback = await self._fallback_engine.generate_recommendations(
                system_instruction, user_prompt, context
            )
            if game_mode in {"aram", "aram_mayhem"} and pool_status_map:
                allowed_pool: set[str] | None = set(pool_status_map.keys())
            elif (
                game_mode == "draft"
                and turn_type == "pick"
                and len(role_pool_allowed - unavailable_low_set) >= MIN_RECOMMENDATION_CHOICES
            ):
                allowed_pool = role_pool_allowed
            else:
                allowed_pool = None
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
                fb_raw = (fb_rec.champion_name or "").strip()
                fb_info = self.ddragon.get_by_name(fb_raw) if fb_raw else None
                if fb_info is None:
                    continue
                fb_rec.champion_name = fb_info.name
                fb_low = fb_info.name.lower()
                if allowed_pool is not None and fb_low not in allowed_pool:
                    continue
                if fb_low not in seen and fb_low not in unavailable_low_set:
                    clean_recs.append(fb_rec)
                    seen.add(fb_low)
            if len(clean_recs) < MIN_RECOMMENDATION_CHOICES and allowed_pool is not None:
                for fb_rec in fallback.payload.recommendations:
                    if len(clean_recs) >= 4:
                        break
                    fb_raw = (fb_rec.champion_name or "").strip()
                    fb_info = self.ddragon.get_by_name(fb_raw) if fb_raw else None
                    if fb_info is None:
                        continue
                    fb_rec.champion_name = fb_info.name
                    fb_low = fb_info.name.lower()
                    if fb_low not in seen and fb_low not in unavailable_low_set:
                        clean_recs.append(fb_rec)
                        seen.add(fb_low)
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
            has_explicit_skew = "damage_skew_severity" in comp_needs
            is_crit_ap = skew_sev == "critical" or (not has_explicit_skew and pure_ap_cnt >= 3)
            is_crit_ad = skew_sev == "critical" or (not has_explicit_skew and pure_ad_cnt >= 3)
            unavailable_low_chk = {u.lower() for u in unavailable}

            def _dmg_of(cname: str) -> str:
                d_info = self.ddragon.get_by_name(cname)
                return d_info.damage_type if d_info else ""

            def _has_trait(cname: str, trait: str) -> bool:
                d_info = self.ddragon.get_by_name(cname)
                return bool(d_info and trait in d_info.traits)

            bad_dmg_type = ""
            if needed_dmg == "AD" and is_crit_ap and role != "UTILITY":
                avail_good = [
                    m for m in full_lane_meta
                    if m.champion_name.lower() not in unavailable_low_chk
                    and _dmg_of(m.champion_name) in {"AD", "MIXED"}
                ]
                if len(avail_good) >= 3 and any(_dmg_of(r.champion_name) == "AP" for r in payload.recommendations):
                    bad_dmg_type = "AP"
            elif needed_dmg == "AP" and is_crit_ad and role in {"MIDDLE", "JUNGLE", "TOP"}:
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
                replaced_cnt = len(payload.recommendations) - len(kept)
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
                    if replaced_cnt >= 2:
                        payload.strategic_summary = comp_fb.payload.strategic_summary
                        payload.team_comp_gap = comp_fb.payload.team_comp_gap
                    compliance_notes.append(
                        f"Enforced {needed_dmg} team-comp balance to avoid stacking 4+ {bad_dmg_type} champions."
                    )
            elif role == "BOTTOM" and needed_dmg == "AP" and is_crit_ad:
                enemy_comp = context.get("enemy_comp_threats") or {}
                enemy_threats = set(enemy_comp.get("threat_tags") or [])
                has_anti_ad_or_tanks = "Multi-Tank" in enemy_threats or any(
                    _has_trait(e, "anti_ad") for e in enemy_champs
                )

                def _is_bot_armor_pierce(cname: str) -> bool:
                    return _dmg_of(cname) in {"AP", "MIXED"} or _has_trait(cname, "anti_tank")

                if has_anti_ad_or_tanks and not any(
                    _is_bot_armor_pierce(r.champion_name) for r in payload.recommendations
                ):
                    avail_pierce = [
                        m for m in full_lane_meta
                        if m.champion_name.lower() not in unavailable_low_chk
                        and _is_bot_armor_pierce(m.champion_name)
                    ]
                    if len(avail_pierce) >= 2:
                        comp_fb = await self._fallback_engine.generate_recommendations(
                            system_instruction, user_prompt, context
                        )
                        existing_names = {r.champion_name.lower() for r in payload.recommendations}
                        inject = [
                            r for r in comp_fb.payload.recommendations
                            if _is_bot_armor_pierce(r.champion_name)
                            and r.champion_name.lower() not in existing_names
                        ][:2]
                        if inject:
                            merged = [*inject, *payload.recommendations][:4]
                            for i, rec in enumerate(merged, start=1):
                                rec.rank = i
                            payload.recommendations = merged
                            injected_names = ", ".join(r.champion_name for r in inject)
                            payload.strategic_summary = (
                                f"Prioritized {injected_names} in Bot to pierce enemy armor stacking "
                                f"alongside your {max(pure_ad_cnt, 2)}+ AD squad."
                            )
                            payload.team_comp_gap = comp_fb.payload.team_comp_gap
                            compliance_notes.append(
                                "Injected AP/MIXED/anti-tank Bot options to pierce enemy armor stacking."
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
        enemy_delta_by_champ: dict[str, dict[str, float]] = {}
        for weak_map in (
            context.get("enemy_board_weaknesses", {}),
            context.get("predicted_enemy_weaknesses", {}),
        ):
            for enemy_name, edges in weak_map.items():
                e_low = enemy_name.lower()
                for edge in edges:
                    opp = str(edge.get("opponent", "")).lower()
                    if not opp:
                        continue
                    raw_d = float(edge.get("delta", 0.0) or 0.0)
                    cand_wr = 100.0 - float(edge.get("win_rate", 50.0))
                    if cand_wr <= 50.0 or raw_d >= 0.0:
                        continue
                    adv = abs(raw_d) if raw_d != 0.0 else max(0.0, cand_wr - 50.0)
                    if adv > 0.0:
                        enemy_delta_by_champ.setdefault(opp, {}).setdefault(e_low, adv)
        for strong_map in (
            context.get("enemy_board_strengths", {}),
            context.get("predicted_enemy_strengths", {}),
        ):
            for enemy_name, edges in strong_map.items():
                e_low = enemy_name.lower()
                for edge in edges:
                    opp = str(edge.get("opponent", "")).lower()
                    if not opp:
                        continue
                    raw_d = float(edge.get("delta", 0.0) or 0.0)
                    cand_wr = 100.0 - float(edge.get("win_rate", 50.0))
                    if cand_wr >= 50.0 or raw_d <= 0.0:
                        continue
                    disadv = -(abs(raw_d) if raw_d != 0.0 else max(0.0, 50.0 - cand_wr))
                    if disadv < 0.0:
                        enemy_delta_by_champ.setdefault(opp, {}).setdefault(e_low, disadv)

        # Compute deterministic 5-pillar fit badges once for draft Pick & Ban turns (0 LLM tokens, <1ms)
        _FIT_TAG_LABELS: dict[str, str] = {
            "FIX_AD": "AD Balance",
            "FIX_AP": "AP Balance",
            "BOT_DUO": "Bot+Sup Duo",
            "BOT_2V2_CTR": "2v2 Counter",
            "MID_JGL_DUO": "Mid+Jgl Duo",
            "TOP_JGL_DUO": "Top+Jgl Duo",
            "WOMBO": "Wombo Combo",
            "FRONTLINE": "Frontline",
            "ENGAGE": "Primary Engage",
            "HARD_CC": "Hard CC",
            "ANTI_TANK": "Anti-Tank",
            "ANTI_DIVE": "Anti-Dive",
            "ANTI_AD": "Anti-AD",
            "ANTI_AP": "Anti-AP",
            "ANTI_HEAL": "Anti-Heal",
            "ANTI_SHIELD": "Anti-Shield",
            "ANTI_CC": "Anti-CC",
            "WAVECLEAR": "Waveclear",
            "TEMPO_FIX": "Tempo Fix",
            "YASUO_WOMBO": "Yasuo Wombo",
            "BLIND_SAFE": "Blind-Safe",
            "COUNTER_PICK": "Lane Counter",
            "COMFORT_HOT": "Hot Streak",
            "MASTERY_COMFORT": "Proven Main",
            "COLD_FORM": "⚠ Cold Form",
            "RUSTY_MASTERY": "Rusty",
            "ALL_IN_ONE": "All-Around Fit",
            "CHANNEL_STOP": "Channel Stop",
            "PROJ_DENY": "Projectile Deny",
            "ANTI_MELEE": "Anti-Melee",
            "ANTI_SPLIT": "Anti-Split",
            "WINCON_FIT": "Win-Con Fit",
            "COMP_CTR": "Comp Counter",
            "GANK_SAFE": "Gank-Safe",
            "GANK_SYNERGY": "Gank Synergy",
            "FLEX_PICK": "Flex Blind",
            "FIRST_PICK_DENY": "B1 Power Ban",
            "FLEX_THREAT": "Flex Threat",
            "WARN_4AP": "⚠ 4+ AP Risk",
            "WARN_4AD": "⚠ 4+ AD Risk",
            "WEAK_DUO": "⚠ Weak Duo",
            "NO_PEEL_DIVE": "⚠ Dive Risk",
            "BLIND_RISK": "⚠ Blind Risk",
            "HOVER_CTR": "Hover Counter",
            "ALLY_SHIELD": "Ally Shield",
            "COMBO_DENY": "Combo Deny",
            "COMP_PUNISHER": "Comp Threat",
            "TOP_WR_BAN": "Top WR Threat",
            "HIGH_PRESENCE": "High Presence",
            "POOL_PROTECT": "Pool Shield",
            "STYLE_FIT": "Style Fit",
            "STYLE_SHIELD": "Style Shield",
            "SUSTAIN": "Sustain",
        }
        scored_picks: list[dict[str, Any]] = []
        scored_bans: list[dict[str, Any]] = []
        scored_fit_by_low: dict[str, list[str]] = {}
        scored_ban_delta_by_low: dict[str, float] = {}
        if game_mode == "draft" and turn_type == "pick":
            try:
                scored_picks = (
                    scored_candidates
                    if scored_candidates is not None
                    else StatisticalFallbackProvider.score_pick_candidates(context)
                )
                for item in scored_picks:
                    raw_tags = prioritize_fit_tags(list(item.get("fit_tags") or []))
                    labels = [_FIT_TAG_LABELS[t] for t in raw_tags if t in _FIT_TAG_LABELS]
                    if labels:
                        scored_fit_by_low[item["name"].lower()] = labels[:3]
            except Exception:
                scored_picks = []
        elif game_mode == "draft" and turn_type == "ban":
            try:
                scored_bans = (
                    scored_candidates
                    if scored_candidates is not None
                    else StatisticalFallbackProvider.score_ban_candidates(context)
                )
                for item in scored_bans:
                    raw_tags = prioritize_fit_tags(list(item.get("fit_tags") or []))
                    labels = [_FIT_TAG_LABELS[t] for t in raw_tags if t in _FIT_TAG_LABELS]
                    cname_low = str((item.get("stat") or {}).get("champion_name", "") or "").lower()
                    if labels and cname_low:
                        scored_fit_by_low[cname_low] = labels[:3]
                    d_val = round(float(item.get("delta", 0.0) or 0.0), 1)
                    if cname_low and d_val > 0.0:
                        scored_ban_delta_by_low[cname_low] = d_val
            except Exception:
                scored_bans = []

        scored_aram: list[dict[str, Any]] = []
        if game_mode in {"aram", "aram_mayhem"}:
            try:
                scored_aram = (
                    scored_candidates
                    if scored_candidates is not None
                    else StatisticalFallbackProvider.score_aram_candidates(context)
                )
                for item in scored_aram:
                    raw_tags = prioritize_fit_tags(list(item.get("fit_tags") or []))
                    labels = [_FIT_TAG_LABELS[t] for t in raw_tags if t in _FIT_TAG_LABELS]
                    cname_low = str(item.get("name", "") or "").lower()
                    if labels and cname_low:
                        scored_fit_by_low[cname_low] = labels[:3]
            except Exception:
                scored_aram = []

        # Stage 2 Anti-Trap Rank-1 Guard: never leave a high-risk trap pick (no-peel dive, blind suicide, weak duo, or hard-countered non-comp fit) at #1 when a much safer pick exists
        if (
            game_mode == "draft"
            and turn_type == "pick"
            and not is_preliminary
            and (provider_override or llm_result.provider_id) != "statistical_fallback"
            and len(payload.recommendations) >= 2
            and scored_picks
        ):
            _TRAP_FLAGS = {"NO_PEEL_DIVE", "BLIND_RISK", "WEAK_DUO"}
            _ALL_RED_FLAGS = _TRAP_FLAGS | {"WARN_4AP", "WARN_4AD"}
            scored_by_low = {item["name"].lower(): item for item in scored_picks}

            def _canon_low(name: str) -> str:
                d_i = self.ddragon.get_by_name(name)
                return (d_i.name if d_i else name).lower()

            s1 = scored_by_low.get(_canon_low(payload.recommendations[0].champion_name))
            if s1 is not None:
                s1_tags = set(s1.get("fit_tags") or [])
                s1_is_trap = bool(s1_tags & _TRAP_FLAGS) or (
                    float(s1.get("weighted_counter_pts", 0.0)) <= -4.0
                    and float(s1.get("comp_bonus", 0.0)) < 5.0
                )
                if s1_is_trap:
                    s1_score = float(s1["score"])
                    best_idx = -1
                    best_llm_score = s1_score + 8.0
                    for idx_r, alt_rec in enumerate(payload.recommendations[1:], start=1):
                        alt_s = scored_by_low.get(_canon_low(alt_rec.champion_name))
                        if not alt_s:
                            continue
                        alt_tags = set(alt_s.get("fit_tags") or [])
                        if alt_tags & _ALL_RED_FLAGS:
                            continue
                        alt_score = float(alt_s["score"])
                        if alt_score >= best_llm_score:
                            best_llm_score = alt_score
                            best_idx = idx_r
                    if best_idx >= 1:
                        promoted = payload.recommendations.pop(best_idx)
                        payload.recommendations.insert(0, promoted)
                        for idx_n, rec_n in enumerate(payload.recommendations, start=1):
                            rec_n.rank = idx_n
                        compliance_notes.append(
                            "Guardrail: promoted safer high-value option over flagged trap pick."
                        )
                    else:
                        has_clean_scored = any(
                            not (set(it.get("fit_tags") or []) & _ALL_RED_FLAGS)
                            and float(it["score"]) >= s1_score + 8.0
                            for it in scored_picks
                        )
                        if has_clean_scored:
                            trap_fb = await self._fallback_engine.generate_recommendations(
                                system_instruction, user_prompt, context
                            )
                            top_clean = next(
                                (
                                    fb_r
                                    for fb_r in trap_fb.payload.recommendations
                                    if not (
                                        set((scored_by_low.get(_canon_low(fb_r.champion_name)) or {}).get("fit_tags") or [])
                                        & _ALL_RED_FLAGS
                                    )
                                ),
                                None,
                            )
                            if top_clean is not None:
                                top_clean_low = _canon_low(top_clean.champion_name)
                                remaining = [
                                    r for r in payload.recommendations
                                    if _canon_low(r.champion_name) != top_clean_low
                                ]
                                merged = [top_clean, *remaining][:4]
                                for idx_n, rec_n in enumerate(merged, start=1):
                                    rec_n.rank = idx_n
                                payload.recommendations = merged
                                compliance_notes.append(
                                    "Guardrail: promoted safer high-value option over flagged trap pick."
                                )

        scored_picks_by_low = {item["name"].lower(): item for item in scored_picks}
        scored_bans_by_low = {
            str((it.get("stat") or {}).get("champion_name", "") or "").lower(): it
            for it in scored_bans
        }
        scored_aram_by_low = {
            str(it.get("name", "") or "").lower(): it
            for it in scored_aram
        }
        for rec in payload.recommendations:
            info = self.ddragon.get_by_name(rec.champion_name)
            if info:
                rec.champion_name = info.name
                rec.champion_key = info.key
                rec.icon_url = info.icon_url
                if not rec.damage_type:
                    rec.damage_type = info.damage_type
            low = rec.champion_name.lower()
            if not rec.signal_badges and low in scored_fit_by_low:
                rec.signal_badges = list(scored_fit_by_low[low])
            if low in pool_status_map and not rec.pool_status:
                rec.pool_status = pool_status_map[low]
            if low in recent_lookup and rec.personal_games == 0:
                rc = recent_lookup[low]
                rec.personal_win_rate = rc.win_rate
                rec.personal_games = rc.games
            if low in mastery_lookup and rec.mastery_points == 0:
                rec.mastery_points = mastery_lookup[low].mastery_points
            sc_item = scored_picks_by_low.get(low)
            if game_mode == "draft" and turn_type == "pick" and sc_item is not None:
                if not rec.synergy_notes and sc_item.get("synergy_notes"):
                    rec.synergy_notes = list(sc_item["synergy_notes"])[:2]
                if not rec.counter_notes and sc_item.get("counter_notes"):
                    rec.counter_notes = list(sc_item["counter_notes"])[:2]
                if (
                    sc_item.get("is_cold_form")
                    and "⚠ Cold Form" not in rec.signal_badges
                    and len(rec.signal_badges) < 3
                ):
                    rec.signal_badges.append("⚠ Cold Form")
                elif (
                    sc_item.get("is_proven_main")
                    and "Hot Streak" not in rec.signal_badges
                    and "Proven Main" not in rec.signal_badges
                    and len(rec.signal_badges) < 3
                ):
                    rec.signal_badges.append("Proven Main")
            elif game_mode == "draft" and turn_type == "ban":
                b_item = scored_bans_by_low.get(low)
                if b_item is not None:
                    if not rec.counter_notes:
                        c_notes = [
                            *(b_item.get("counters_hover") or [])[:1],
                            *(b_item.get("counters_pool") or [])[:1],
                            *(b_item.get("ally_threats") or [])[:1],
                            *(b_item.get("comp_denial") or [])[:1],
                        ][:2]
                        if c_notes:
                            rec.counter_notes = c_notes
                    if not rec.synergy_notes and b_item.get("synergy_denial"):
                        rec.synergy_notes = list(b_item["synergy_denial"])[:2]
            elif game_mode in {"aram", "aram_mayhem"}:
                a_item = scored_aram_by_low.get(low)
                if a_item is not None:
                    if not rec.synergy_notes and a_item.get("synergy_notes"):
                        rec.synergy_notes = list(a_item["synergy_notes"])[:2]
                    if not rec.counter_notes and a_item.get("bridge_notes"):
                        rec.counter_notes = list(a_item["bridge_notes"])[:2]
            if (
                rec.matchup_delta == 0.0
                and game_mode == "draft"
                and turn_type == "pick"
                and sc_item is not None
                and "matchup_delta_mean" in sc_item
            ):
                rec.matchup_delta = round(float(sc_item["matchup_delta_mean"]), 1)
            if low in meta_lookup:
                ms = meta_lookup[low]
                if rec.meta_win_rate == 50.0:
                    rec.meta_win_rate = ms.win_rate
                if rec.win_rate_rank == 0:
                    rec.win_rate_rank = ms.win_rate_rank
                if rec.opgg_tier == 0:
                    rec.opgg_tier = ms.tier
                if (
                    rec.matchup_delta == 0.0
                    and game_mode == "draft"
                    and turn_type == "pick"
                    and all_target_enemies_low
                    and not (sc_item is not None and "matchup_delta_mean" in sc_item)
                ):
                    per_enemy: dict[str, float] = dict(enemy_delta_by_champ.get(low, {}))
                    for edge in ms.strong_against:
                        e_low = edge.opponent.lower()
                        if e_low in all_target_enemies_low and e_low not in per_enemy:
                            per_enemy[e_low] = float(edge.delta or (edge.win_rate - 50.0))
                    for edge in ms.weak_against:
                        e_low = edge.opponent.lower()
                        if e_low in all_target_enemies_low and e_low not in per_enemy:
                            per_enemy[e_low] = float(edge.delta or (edge.win_rate - 50.0))
                    if per_enemy:
                        rec.matchup_delta = round(sum(per_enemy.values()) / len(per_enemy), 1)
            if (
                rec.matchup_delta == 0.0
                and game_mode == "draft"
                and turn_type == "ban"
                and scored_ban_delta_by_low.get(low, 0.0) > 0.0
            ):
                rec.matchup_delta = scored_ban_delta_by_low[low]
            if game_mode == "aram_mayhem":
                augs = augment_lookup.get(low, [])
                if not rec.recommended_augments:
                    rec.recommended_augments = [
                        AramAugmentRecommendation(
                            id=a.id,
                            name=a.name,
                            rarity=a.rarity,
                            tier=a.tier,
                            grade=a.grade,
                            description=a.description,
                        )
                        for a in augs[:4]
                    ]
                elif augs:
                    rarity_by_name = {a.name.lower(): a.rarity for a in augs if a.rarity}
                    for rec_aug in rec.recommended_augments:
                        if not rec_aug.rarity:
                            rec_aug.rarity = rarity_by_name.get(rec_aug.name.lower(), "")

        final_violations = validate_recommendation_bundle(
            recommendations=[r.model_dump() for r in payload.recommendations],
            unavailable_champion_names=unavailable_canonical,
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

    def has_eligible_remote_llm(self) -> bool:
        fn = getattr(self.router, "has_eligible_remote_provider", None)
        if callable(fn):
            return bool(fn())
        return self.has_remote_llm_enabled()

    async def prewarm_draft_matchups(
        self,
        draft: DraftState,
        profile: PlayerProfile | None = None,
    ) -> None:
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
            if key in seen_analysis or len(seen_analysis) >= 8:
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
        else:
            if direct_enemy and direct_enemy.get("banned_champion"):
                # Pre-warm enemy lane ban-counter clue BEFORE our turn begins!
                _queue_analysis(str(direct_enemy["banned_champion"]), role)
            # Also warm top 2 predicted lane opponents so blind-pick and ban turns hit 0ms OP.GG cache!
            unavail_lows = {
                b.champion_name.lower()
                for b in (*draft.my_bans, *draft.their_bans)
                if b.champion_name
            } | {
                s.champion_name.lower()
                for s in (*draft.my_team, *draft.their_team)
                if s.champion_name and not (s.is_self and not s.locked_in)
            }
            role_meta_pred = sorted(
                [
                    m
                    for m in all_roles_meta.get(role, [])
                    if m.champion_name.lower() not in unavail_lows
                ],
                key=lambda m: (m.pick_rate * 0.7 + max(0.0, m.win_rate - 48.0) * 1.4, m.win_rate),
                reverse=True,
            )
            for m in role_meta_pred[:2]:
                _queue_analysis(m.champion_name, role)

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

        # 2. Ally duo partner FIRST + revealed/hovered allies + player hover + top recent role mains
        if is_bot_duo and partner_role:
            ally_partner = ally_inferences.get(partner_role)
            if ally_partner and ally_partner.get("champion"):
                _queue_syn(str(ally_partner["champion"]), partner_role, role)
        prewarm_ally_cnt = 0
        prewarm_ally_seen: set[str] = set()
        for r_key, info_dict in ally_inferences.items():
            cname = str(info_dict.get("champion", "") or "")
            if cname and r_key != role:
                _queue_syn(cname, r_key, role)
                if (
                    draft.phase.upper() in {"PLANNING", "BAN_PICK"}
                    and len(enemy_inferences) == 0
                    and prewarm_ally_cnt < 2
                    and cname.lower() not in prewarm_ally_seen
                ):
                    prewarm_ally_seen.add(cname.lower())
                    _queue_analysis(cname, r_key)
                    prewarm_ally_cnt += 1
        self_slot = next((s for s in draft.my_team if s.is_self), None)
        self_intent_name = (
            self_slot.intent_champion_name if self_slot and self_slot.intent_champion_name else ""
        )
        if self_intent_name:
            _queue_analysis(self_intent_name, role)

        if (
            profile is not None
            and draft.phase.upper() in {"PLANNING", "BAN_PICK"}
            and len(enemy_inferences) == 0
        ):
            lane_meta_lows_pw = {
                m.champion_name.lower() for m in all_roles_meta.get(role, []) if m.champion_name
            }
            for rt in _select_recent_pool_targets(
                profile=profile,
                role=role,
                self_intent_champion=self_intent_name,
                ddragon=self.ddragon,
                lane_meta_lows=lane_meta_lows_pw,
                max_targets=3,
            ):
                _queue_analysis(str(rt.get("champion") or ""), role)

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
            if s.champion_name and not (s.is_self and not s.locked_in):
                live_unavailable.add(s.champion_name.lower())
        self_slot = next((s for s in live_draft.my_team if s.is_self), None)
        self_intent_low = (
            (self_slot.intent_champion_name if self_slot and not self_slot.locked_in else "") or ""
        ).lower()
        if rec.turn_type == "ban":
            for s in live_draft.my_team:
                if s.intent_champion_name:
                    live_unavailable.add(s.intent_champion_name.lower())
        elif rec.turn_type == "pick":
            ally_hover_lows = {
                s.intent_champion_name.lower()
                for s in live_draft.my_team
                if not s.is_self
                and not s.champion_name
                and s.intent_champion_name
                and s.intent_champion_name.lower() != self_intent_low
            }
            if ally_hover_lows and any(
                r.champion_name.lower() in ally_hover_lows for r in rec.recommendations
            ):
                raw_lr = (live_draft.local_role or "").strip().upper()
                raw_pr = (profile.primary_role or "").strip().upper()
                if raw_lr in _ROLES:
                    eff_role = raw_lr
                elif raw_pr in _ROLES:
                    eff_role = raw_pr
                else:
                    taken_r = {
                        (s.assigned_role or "").strip().upper()
                        for s in live_draft.my_team
                        if not s.is_self and (s.assigned_role or "").strip().upper() in _ROLES
                    }
                    open_r = [r for r in _ROLES if r not in taken_r]
                    eff_role = open_r[0] if len(open_r) == 1 else "MIDDLE"
                all_roles_meta = await self.opgg.get_all_roles_meta()
                role_pool_lows = {
                    m.champion_name.lower() for m in all_roles_meta.get(eff_role, []) if m.champion_name
                }
                if not role_pool_lows or len(role_pool_lows - live_unavailable - ally_hover_lows) >= MIN_RECOMMENDATION_CHOICES:
                    live_unavailable |= ally_hover_lows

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
        updated.board_picks_considered.pop("allies", None)
        updated.board_picks_considered.pop("enemies", None)
        updated.board_picks_considered["bans"] = sorted(
            {b.champion_name for b in (*live_draft.my_bans, *live_draft.their_bans) if b.champion_name}
        )
        updated.board_picks_considered["allies_locked"] = sorted(
            {s.champion_name for s in live_draft.my_team if not s.is_self and s.champion_name}
        )
        updated.board_picks_considered["allies_hovered"] = sorted(
            {
                s.intent_champion_name
                for s in live_draft.my_team
                if not s.is_self and not s.champion_name and s.intent_champion_name
            }
        )
        updated.board_picks_considered["enemies_revealed"] = sorted(
            {
                s.champion_name or s.intent_champion_name
                for s in live_draft.their_team
                if s.champion_name or s.intent_champion_name
            }
        )
        live_note = "Updated live after simultaneous ban/pick so all options remain 100% available."
        if live_note not in updated.compliance_notes:
            updated.compliance_notes.append(live_note)
        return updated

    @staticmethod
    def _compute_scored_candidates(context: dict[str, Any]) -> list[dict[str, Any]] | None:
        if context.get("game_mode", "draft") != "draft":
            return None
        turn_type = context.get("turn_type", "pick")
        if turn_type == "ban":
            return StatisticalFallbackProvider.score_ban_candidates(context)
        if turn_type == "pick":
            return StatisticalFallbackProvider.score_pick_candidates(context)
        return None

    def has_uncached_critical_opgg(self, prep: dict[str, Any]) -> bool:
        """Return True if any critical OP.GG matchup/synergy target in prep is missing from memory cache."""
        if prep.get("game_mode", "draft") != "draft":
            return False
        role = str(prep.get("role", "MIDDLE") or "MIDDLE").upper()
        turn_type = str(prep.get("turn_type", "pick") or "pick")
        lane_read = prep.get("lane_matchup_read") or {}
        context = prep.get("context") or {}
        partner_role = str(
            lane_read.get("partner_role") or _DUO_PARTNER_ROLE.get(role, "") or ""
        ).upper()
        is_bot_duo = bool(lane_read.get("is_bot_duo"))

        enemy_lane_status = str(lane_read.get("enemy_lane_status", "") or "")
        enemy_lane_opp = str(lane_read.get("enemy_lane_opponent", "") or "")
        if enemy_lane_opp and enemy_lane_status.startswith("revealed"):
            if self.opgg.get_cached_champion_analysis(enemy_lane_opp, role) is None:
                return True

        enemy_partner = str(lane_read.get("enemy_lane_partner", "") or "")
        if is_bot_duo and enemy_partner and partner_role:
            if self.opgg.get_cached_champion_analysis(enemy_partner, partner_role) is None:
                return True

        enemy_role_map = lane_read.get("enemy_role_assignments") or {}
        if isinstance(enemy_role_map, dict):
            for e_role, e_name in enemy_role_map.items():
                if e_name and e_role:
                    if self.opgg.get_cached_champion_analysis(str(e_name), str(e_role).upper()) is None:
                        return True

        ally_partner = str(lane_read.get("ally_lane_partner", "") or "")
        if ally_partner and partner_role and partner_role != role:
            if self.opgg.get_cached_champion_synergies(ally_partner, partner_role, role) is None:
                return True

        self_intent = str(
            context.get("self_intent_champion") or lane_read.get("self_intent_champion") or ""
        )
        if turn_type == "ban" and self_intent:
            if self.opgg.get_cached_champion_analysis(self_intent, role) is None:
                return True
        elif turn_type == "ban":
            for rt in (context.get("recent_pool_targets") or [])[:2]:
                rt_name = str((rt or {}).get("champion") or "")
                if rt_name and self.opgg.get_cached_champion_analysis(rt_name, role) is None:
                    return True

        if turn_type == "ban":
            ally_roles_map = context.get("ally_roles") or {}
            if isinstance(ally_roles_map, dict):
                self_intent_low = self_intent.lower()
                checked_allies: set[str] = set()
                for a_role, a_name in ally_roles_map.items():
                    a_role_up = str(a_role or "").upper()
                    a_name_s = str(a_name or "")
                    a_low = a_name_s.lower()
                    if (
                        not a_name_s
                        or not a_role_up
                        or a_role_up == role
                        or a_low == self_intent_low
                        or a_low in checked_allies
                    ):
                        continue
                    checked_allies.add(a_low)
                    if self.opgg.get_cached_champion_analysis(a_name_s, a_role_up) is None:
                        return True
                    if len(checked_allies) >= 4:
                        break

        return False

    async def recommend_non_llm_with_prep(
        self,
        draft: DraftState,
        profile: PlayerProfile,
        turn_override: str | None = None,
        auto_pushed: bool = False,
        refining_with_ai: bool = False,
    ) -> tuple[DraftRecommendationResponse, dict[str, Any], list[dict[str, Any]] | None]:
        """Compute an instant non-LLM recommendation and return (response, prep, scored_candidates)."""
        t0 = time.perf_counter()
        prep = await self._prepare_context(
            draft,
            profile,
            turn_override=turn_override,
            enrich_live_matchups=not refining_with_ai,
        )
        scored_candidates = self._compute_scored_candidates(prep["context"])
        instant_result = await self._fallback_engine.generate_recommendations(
            prep["system_instruction"],
            "",
            prep["context"],
            precomputed_scored=scored_candidates,
        )
        resp = await self._finalize_response(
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
            scored_candidates=scored_candidates,
        )
        return resp, prep, scored_candidates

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
        resp, _, _ = await self.recommend_non_llm_with_prep(
            draft=draft,
            profile=profile,
            turn_override=turn_override,
            auto_pushed=auto_pushed,
            refining_with_ai=refining_with_ai,
        )
        return resp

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

    async def prefetch_ban_llm(self, draft: DraftState, profile: PlayerProfile) -> None:
        """Silently warm the semantic LLM response cache for the upcoming Ban turn during PLANNING."""
        if not self.has_eligible_remote_llm():
            return
        prep = await self._prepare_context(
            draft, profile, turn_override="ban", enrich_live_matchups=True
        )
        context = prep["context"]
        scored_candidates = self._compute_scored_candidates(context)
        user_prompt = self._build_user_prompt(context, profile, scored_candidates=scored_candidates)
        route_context = context
        if draft.source == "lcu" and draft.time_left_ms > 0:
            route_context = {
                **context,
                "turn_time_budget_s": max(6.0, (draft.time_left_ms / 1000.0) - 5.5),
            }
        await self.router.route_recommendation(
            system_instruction=prep["system_instruction"],
            user_prompt=user_prompt,
            context=route_context,
            use_cache=True,
        )

    async def recommend_with_llm(
        self,
        draft: DraftState,
        profile: PlayerProfile,
        turn_override: str | None = None,
        auto_pushed: bool = False,
        precomputed_prep: dict[str, Any] | None = None,
        precomputed_scored: list[dict[str, Any]] | None = None,
    ) -> DraftRecommendationResponse:
        """Run the configured LLM provider chain in the background with ALL draft/ARAM information."""
        t0 = time.perf_counter()
        if precomputed_prep is not None and not self.has_uncached_critical_opgg(precomputed_prep):
            prep = precomputed_prep
            scored_candidates = (
                precomputed_scored
                if precomputed_scored is not None
                else self._compute_scored_candidates(prep["context"])
            )
        else:
            prep = await self._prepare_context(
                draft, profile, turn_override=turn_override, enrich_live_matchups=True
            )
            scored_candidates = self._compute_scored_candidates(prep["context"])
        context = prep["context"]
        user_prompt = self._build_user_prompt(context, profile, scored_candidates=scored_candidates)
        route_context = context
        if draft.source == "lcu" and draft.time_left_ms > 0:
            route_context = {
                **context,
                "turn_time_budget_s": max(6.0, (draft.time_left_ms / 1000.0) - 5.5),
            }

        llm_result, failovers = await self.router.route_recommendation(
            system_instruction=prep["system_instruction"],
            user_prompt=user_prompt,
            context=route_context,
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
            scored_candidates=scored_candidates,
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
        scored_candidates = self._compute_scored_candidates(context)

        if on_preliminary is not None and self.has_eligible_remote_llm():
            instant_result = await self._fallback_engine.generate_recommendations(
                prep["system_instruction"],
                "",
                context,
                precomputed_scored=scored_candidates,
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
                scored_candidates=scored_candidates,
            )
            try:
                await on_preliminary(prelim_resp)
            except Exception as exc:
                logger.debug("Preliminary recommendation callback failed: %s", exc)

        user_prompt = self._build_user_prompt(context, profile, scored_candidates=scored_candidates)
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
            scored_candidates=scored_candidates,
        )

    @staticmethod
    def _shortlist_draft_candidates(
        available_meta: list[dict[str, Any]],
        context: dict[str, Any],
        target_enemies_low: set[str],
        allies_low: set[str],
        max_candidates: int = 9,
        scored_candidates: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Select the highest-signal 9 candidates across all 5 draft pillars.

        Evaluates the entire lane pool via the unified holistic scoring engine first so the LLM
        receives 100% strategic coverage across Team Comp/Damage Balance, Direct & 2v2 Counters,
        Bot/Support Duo & Team Synergy, OP.GG Win Rate, and Comfort tie-breakers without wasting tokens.
        """
        turn_type = context.get("turn_type", "pick")
        by_low: dict[str, dict[str, Any]] = {
            m["champion_name"].lower(): m for m in available_meta
        }

        if len(available_meta) <= max_candidates:
            if turn_type == "pick":
                scored_list = (
                    scored_candidates
                    if scored_candidates is not None
                    else StatisticalFallbackProvider.score_pick_candidates(context)
                )
                order = [s["name"].lower() for s in scored_list if s["name"].lower() in by_low]
                for m in available_meta:
                    low = m["champion_name"].lower()
                    if low not in order:
                        order.append(low)
                return [by_low[low] for low in order]
            return available_meta

        personal_lows = {
            c["champion_name"].lower() for c in context.get("recent_champions", [])
        } | {
            m["champion_name"].lower() for m in context.get("masteries", [])
        }

        champ_traits: dict[str, dict[str, Any]] = context.get("champion_traits", {})
        comp_needs: dict[str, Any] = context.get("team_comp_needs", {})
        needed_dmg = str(comp_needs.get("needed_damage_type", "") or "")
        skew_sev = str(comp_needs.get("damage_skew_severity", "") or "")
        pure_ap_cnt = int(comp_needs.get("pure_ap_count", comp_needs.get("ap_count", 0)) or 0)
        pure_ad_cnt = int(comp_needs.get("pure_ad_count", comp_needs.get("ad_count", 0)) or 0)
        role = str(context.get("role", "MIDDLE") or "MIDDLE").upper()

        def _cand_dmg(low: str) -> str:
            return str(champ_traits.get(low, {}).get("damage_type", ""))

        has_explicit_skew = "damage_skew_severity" in comp_needs
        is_crit_ap = skew_sev == "critical" or (not has_explicit_skew and pure_ap_cnt >= 3)
        is_crit_ad = skew_sev == "critical" or (not has_explicit_skew and pure_ad_cnt >= 3)
        # Avoid flooding shortlist with 4th-AP / 4th-AD picks when critical comp skew exists
        critical_avoid_dmg = ""
        if turn_type == "pick":
            if needed_dmg == "AD" and is_crit_ap and role != "UTILITY":
                non_ap_avail = [m for m in available_meta if _cand_dmg(m["champion_name"].lower()) != "AP"]
                if len(non_ap_avail) >= 6:
                    critical_avoid_dmg = "AP"
            elif needed_dmg == "AP" and is_crit_ad and role in {"MIDDLE", "JUNGLE", "TOP"}:
                non_ad_avail = [m for m in available_meta if _cand_dmg(m["champion_name"].lower()) != "AD"]
                if len(non_ad_avail) >= 6:
                    critical_avoid_dmg = "AD"

        picked_order: list[str] = []

        def _add(low: str, allow_avoided: bool = False) -> bool:
            if low not in by_low or low in picked_order or len(picked_order) >= max_candidates:
                return False
            if critical_avoid_dmg and not allow_avoided and _cand_dmg(low) == critical_avoid_dmg:
                return False
            picked_order.append(low)
            return True

        if turn_type == "ban":
            scored_bans = (
                scored_candidates
                if scored_candidates is not None
                else StatisticalFallbackProvider.score_ban_candidates(context)
            )
            ban_by_low: dict[str, dict[str, Any]] = dict(by_low)
            for item in scored_bans:
                st = item.get("stat")
                if isinstance(st, dict) and st.get("champion_name"):
                    ban_by_low.setdefault(st["champion_name"].lower(), st)

            # 1. Top 6 holistic ban targets (hover/ally counter shield, combo denial, comp punisher, presence EV)
            for item in scored_bans:
                if len(picked_order) >= min(6, max_candidates):
                    break
                st = item.get("stat") or {}
                low = str(st.get("champion_name", "") or "").lower()
                if low and low in ban_by_low and low not in picked_order:
                    picked_order.append(low)

            # 2. Top raw lane win-rate threats (ensure OP.GG WR coverage)
            for m in available_meta[:5]:
                if len(picked_order) >= max_candidates:
                    break
                low = m["champion_name"].lower()
                if low in ban_by_low and low not in picked_order:
                    picked_order.append(low)

            # 3. Fill remaining slots up to max_candidates from scored_bans -> available_meta
            for item in scored_bans:
                if len(picked_order) >= max_candidates:
                    break
                st = item.get("stat") or {}
                low = str(st.get("champion_name", "") or "").lower()
                if low and low in ban_by_low and low not in picked_order:
                    picked_order.append(low)
            for m in available_meta:
                if len(picked_order) >= max_candidates:
                    break
                low = m["champion_name"].lower()
                if low in ban_by_low and low not in picked_order:
                    picked_order.append(low)
            return [ban_by_low[low] for low in picked_order]

        # Pick turns: drive shortlisting directly from the unified holistic 5-pillar scorer!
        scored_list = (
            scored_candidates
            if scored_candidates is not None
            else StatisticalFallbackProvider.score_pick_candidates(context)
        )
        scored_avail = [s for s in scored_list if s["name"].lower() in by_low]
        scored_by_low = {s["name"].lower(): s for s in scored_avail}

        # 1. Top 4 holistic multi-factor picks (balancing Comp Fix + Counters + Bot/Sup Duo + OP.GG WR + Harmony)
        for s in scored_avail[:4]:
            _add(s["name"].lower())

        # 2. Top 2 direct/team enemy counters (guarantee enemy-counter representation!)
        counters_added = 0
        for s in sorted(scored_avail, key=lambda x: (x.get("weighted_counter_pts", 0.0), x["score"]), reverse=True):
            if float(s.get("weighted_counter_pts", 0.0)) <= 0.5:
                break
            if _add(s["name"].lower()):
                counters_added += 1
            if counters_added >= 2 or len(picked_order) >= min(6, max_candidates):
                break

        # 3. Top 1 Bot/Sup duo or ally synergy pick
        duos_added = 0
        for s in sorted(scored_avail, key=lambda x: (x.get("weighted_synergy_pts", 0.0), x["score"]), reverse=True):
            if float(s.get("weighted_synergy_pts", 0.0)) <= 0.5:
                break
            if _add(s["name"].lower()):
                duos_added += 1
            if duos_added >= 1 or len(picked_order) >= min(7, max_candidates):
                break

        # 4. Competitive mastery/history candidates (only enter shortlist if genuinely competitive — never force bad mains)
        ps_data = context.get("player_playstyle")
        _, ps_conf = resolve_role_playstyle_axes(ps_data, str(context.get("role", "MIDDLE") or "MIDDLE"))
        need_discovery = False
        discovery_cand: str = ""
        if ps_conf >= 0.45 and scored_avail:
            ref_score_d = float(scored_avail[min(3, len(scored_avail) - 1)]["score"])
            has_unplayed_style = any(
                low in scored_by_low
                and int(scored_by_low[low].get("personal_games", 0) or 0) < 3
                and int(scored_by_low[low].get("mastery_pts", 0) or 0) < 15_000
                and "STYLE_FIT" in (scored_by_low[low].get("fit_tags") or [])
                for low in picked_order
            )
            if not has_unplayed_style:
                _disc_red = {"WARN_4AP", "WARN_4AD", "NO_PEEL_DIVE", "BLIND_RISK", "WEAK_DUO", "COLD_FORM"}
                for s in scored_avail:
                    low = s["name"].lower()
                    if low in picked_order or low not in by_low:
                        continue
                    if (
                        int(s.get("personal_games", 0) or 0) < 3
                        and int(s.get("mastery_pts", 0) or 0) < 15_000
                        and float(s.get("style_score", 0.0) or 0.0) >= 3.0
                        and not (set(s.get("fit_tags") or ()) & _disc_red)
                        and float(s.get("meta_wr", 0.0) or 0.0) >= 50.0
                        and float(s.get("weighted_counter_pts", 0.0) or 0.0) > -2.0
                        and float(s.get("score", 0.0) or 0.0) >= (ref_score_d - 14.0)
                    ):
                        discovery_cand = low
                        need_discovery = True
                        break

        mastery_cap = max_candidates - 1 if need_discovery else max_candidates
        if personal_lows and scored_avail:
            ref_score = float(scored_avail[min(3, len(scored_avail) - 1)]["score"])
            mastery_in_shortlist = sum(
                1
                for low in picked_order
                if low in scored_by_low
                and StatisticalFallbackProvider.is_competitive_mastery_candidate(
                    scored_by_low[low], ref_score=ref_score
                )
            )
            if mastery_in_shortlist < 2:
                for s in scored_avail:
                    if mastery_in_shortlist >= 2 or len(picked_order) >= mastery_cap:
                        break
                    low = s["name"].lower()
                    if low not in personal_lows:
                        continue
                    if not StatisticalFallbackProvider.is_competitive_mastery_candidate(
                        s, ref_score=ref_score
                    ):
                        continue
                    if _add(low):
                        mastery_in_shortlist += 1

        # 4B. 1-slot Playstyle Discovery reserve (transfers DNA to unplayed meta+comp fits)
        if need_discovery and discovery_cand and len(picked_order) < max_candidates:
            _add(discovery_cand)

        # 5. Top raw OP.GG win rate in role (respecting comp guard)
        for m in available_meta[:4]:
            if len(picked_order) >= max_candidates:
                break
            _add(m["champion_name"].lower())

        # 6. Fill remaining slots up to max_candidates in holistic score order, then raw available_meta
        if len(picked_order) < max_candidates:
            for s in scored_avail:
                _add(s["name"].lower())
                if len(picked_order) >= max_candidates:
                    break
        if len(picked_order) < max_candidates:
            for m in available_meta:
                _add(m["champion_name"].lower())
                if len(picked_order) >= max_candidates:
                    break
        if len(picked_order) < max_candidates:
            for s in scored_avail:
                _add(s["name"].lower(), allow_avoided=True)
                if len(picked_order) >= max_candidates:
                    break
        if len(picked_order) < max_candidates:
            for m in available_meta:
                _add(m["champion_name"].lower(), allow_avoided=True)
                if len(picked_order) >= max_candidates:
                    break

        return [by_low[low] for low in picked_order]

    @staticmethod
    def _build_user_prompt(
        context: dict[str, Any],
        profile: PlayerProfile,
        scored_candidates: list[dict[str, Any]] | None = None,
    ) -> str:
        """Build a token-efficient, high-signal JSON prompt for Draft, ARAM, or ARAM: Mayhem."""
        game_mode = context.get("game_mode", "draft")
        if game_mode in {"aram", "aram_mayhem"}:
            pool_status_map = context.get("pool_status_map", {})
            cur_low = str(context.get("current_champion", "") or "").lower()
            aram_scored = (
                scored_candidates
                if scored_candidates is not None
                else StatisticalFallbackProvider.score_aram_candidates(context)
            )
            aram_by_low = {s["name"].lower(): s for s in aram_scored}

            pinned_meta: list[dict[str, Any]] = []
            extra_meta: list[dict[str, Any]] = []
            for m in context["lane_meta"]:
                low = m["champion_name"].lower()
                p_st = pool_status_map.get(low, "bench")
                if (cur_low and low == cur_low) or p_st in {"current", "bench"}:
                    pinned_meta.append(m)
                else:
                    extra_meta.append(m)
            selected_meta = [*pinned_meta, *extra_meta][: max(len(pinned_meta), 14)]

            compact_pool = []
            for m in selected_meta:
                low = m["champion_name"].lower()
                p_st = pool_status_map.get(low, "bench")
                p_label = (
                    "cur"
                    if p_st == "current" or (cur_low and low == cur_low)
                    else ("trade_target" if p_st == "trade_target" else "bench")
                )
                row: dict[str, Any] = {
                    "c": m["champion_name"],
                    "p": p_label,
                    "wr": round(float(m["win_rate"]), 1),
                    "rk": m.get("win_rate_rank", 0),
                }
                traits_info = context.get("champion_traits", {}).get(low, {})
                if traits_info:
                    row["d"] = traits_info.get("damage_type", "")
                    tags = traits_info.get("traits", [])[:4]
                    if tags:
                        row["tags"] = tags
                a_item = aram_by_low.get(low)
                if a_item:
                    c_delta = round(float(a_item.get("comp_bonus", 0.0) or 0.0), 1)
                    if c_delta != 0.0:
                        row["delta"] = c_delta
                    a_fit = prioritize_fit_tags(list(a_item.get("fit_tags") or []))[:2]
                    if a_fit:
                        row["fit"] = a_fit
                    if a_item.get("my_tag"):
                        row["my"] = str(a_item["my_tag"])
                if game_mode == "aram_mayhem" and m.get("top_augments"):
                    row["augs"] = [_short_aug_tag(a) for a in m["top_augments"][:3] if a.get("name")]
                compact_pool.append(row)

            t_needs = context.get("team_comp_needs") or {}
            aram_comp: dict[str, Any] = {
                "ad": int(t_needs.get("pure_ad_count", t_needs.get("ad_count", 0)) or 0),
                "ap": int(t_needs.get("pure_ap_count", t_needs.get("ap_count", 0)) or 0),
                "tk": int(t_needs.get("tank_count", 0) or 0),
                "eng": int(t_needs.get("engage_count", 0) or 0),
                "wc": int(t_needs.get("waveclear_count", 0) or 0),
                "cc": int(t_needs.get("hard_cc_count", 0) or 0),
                "hl": int(t_needs.get("healing_count", 0) or 0),
            }
            if t_needs.get("needed_damage_type"):
                aram_comp["need"] = t_needs["needed_damage_type"]

            prompt_obj: dict[str, Any] = {
                "mode": game_mode,
                "cur": context.get("current_champion", ""),
                "allies": [
                    f"{s['champion']}({s['damage_type']},{','.join(s['traits'][:2])})"
                    for s in context.get("ally_board_slots", [])
                ],
                "comp": aram_comp,
                "gap": t_needs.get("gap_summary", ""),
                "pool": compact_pool,
            }
            return json.dumps(prompt_obj, separators=(",", ":"))

        turn_type = context.get("turn_type", "pick")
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

        scored_list: list[dict[str, Any]] | None = None
        scored_by_low: dict[str, dict[str, Any]] = {}
        if turn_type == "ban":
            scored_list = (
                scored_candidates
                if scored_candidates is not None
                else StatisticalFallbackProvider.score_ban_candidates(context)
            )
            scored_by_low = {item["stat"]["champion_name"].lower(): item for item in scored_list}
        elif turn_type == "pick":
            scored_list = (
                scored_candidates
                if scored_candidates is not None
                else StatisticalFallbackProvider.score_pick_candidates(context)
            )
            scored_by_low = {item["name"].lower(): item for item in scored_list}

        shortlisted = DraftAdvisorAgent._shortlist_draft_candidates(
            available_meta=available_meta,
            context=context,
            target_enemies_low=target_enemies_low,
            allies_low=allies_low,
            max_candidates=9,
            scored_candidates=scored_list,
        )
        shortlisted_lows = {m["champion_name"].lower() for m in shortlisted}
        champ_traits_map: dict[str, dict[str, Any]] = context.get("champion_traits", {})

        compact_meta = []
        sb_emitted = 0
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
                if t in {
                    "tank", "frontline", "engage", "peel", "hard_cc",
                    "anti_tank", "anti_dive", "anti_dash", "anti_assassin",
                    "anti_ad", "anti_ap", "anti_heal", "anti_shield", "anti_cc",
                    "hypercarry", "immobile", "waveclear", "enchanter", "sustain",
                    "knockup", "poke", "blind_safe",
                    "early", "scaling", "splitpush", "diver", "assassin",
                    "mobility", "counter_vulnerable", "global",
                }
            ][:3]
            if cand_tags:
                row["t"] = cand_tags

            if turn_type == "ban":
                row["br"] = round(float(m.get("ban_rate", 0.0)), 1)
                b_item = scored_by_low.get(low)
                if b_item:
                    row["sc"] = int(round(float(b_item["score"])))
                    if b_item.get("counters_hover"):
                        raw_h = b_item["counters_hover"][0].split("(")[0].strip()
                        row["ctr_hover"] = [raw_h.removeprefix("Hard-counters your hovered ").strip()]
                    if b_item.get("ally_threats"):
                        raw_a = b_item["ally_threats"][0].split("(")[0].strip()
                        row["ctr_ally"] = [raw_a.removeprefix("Counters ally ").strip()]
                    if b_item.get("counters_pool"):
                        pool_hits = list(dict.fromkeys(b_item.get("pool_targets_hit") or []))
                        if pool_hits:
                            row["pool_ctr"] = ["+".join(str(p) for p in pool_hits[:2])]
                        else:
                            raw_p = b_item["counters_pool"][0].split("(")[0].strip()
                            row["pool_ctr"] = [
                                raw_p.removeprefix("Hard-counters your recent ").removeprefix("Counters your ").strip()
                            ]
                    if b_item.get("comp_denial") and "COMP_PUNISHER" in (b_item.get("fit_tags") or []):
                        row["comp_deny"] = [b_item["comp_denial"][0][:36]]
                    if b_item.get("synergy_denial"):
                        raw_s = b_item["synergy_denial"][0].split("(")[0].strip()
                        row["vs+"] = [raw_s.removeprefix("Denies ").removesuffix(" combo").strip()]
                    if b_item.get("fit_tags"):
                        row["fit"] = prioritize_fit_tags(list(b_item["fit_tags"]))[:2]
                    if (
                        sb_emitted < 3
                        and "STYLE_SHIELD" in (b_item.get("fit_tags") or [])
                        and b_item.get("short_reason")
                    ):
                        row["sb"] = str(b_item["short_reason"])[:22]
                        sb_emitted += 1
                elif target_enemies_low:
                    rel_strong = [
                        f"{e['opponent']}({e['win_rate']}%)"
                        for e in m.get("strong_against", [])
                        if str(e.get("opponent", "")).lower() in target_enemies_low
                    ][:1]
                    if rel_strong:
                        row["vs+"] = rel_strong
            else:
                # Emit pre-synthesized per-candidate multi-factor signals across ALL live OP.GG tables!
                s_item = scored_by_low.get(low)
                if s_item:
                    row["sc"] = int(round(float(s_item["score"])))
                    if s_item.get("vs_pos"):
                        row["vs+"] = s_item["vs_pos"][:2]
                    if s_item.get("vs_neg"):
                        row["vs-"] = s_item["vs_neg"][:2]
                    if s_item.get("syn_pos"):
                        row["syn+"] = s_item["syn_pos"][:2]
                    if s_item.get("syn_neg"):
                        row["syn-"] = s_item["syn_neg"][:2]
                    if s_item.get("fit_tags"):
                        row["fit"] = prioritize_fit_tags(list(s_item["fit_tags"]))[:3]
                    my_parts = [p for p in (s_item.get("my_tag"), s_item.get("style_tag")) if p]
                    if my_parts:
                        row["my"] = ",".join(dict.fromkeys(my_parts))
            compact_meta.append(row)

        # Keep compact lane_read with only populated tactical fields
        compact_lane: dict[str, Any] = {}
        if lane_read.get("pick_position_mode"):
            compact_lane["pos"] = lane_read["pick_position_mode"]
        if context.get("self_intent_champion"):
            compact_lane["hover"] = context["self_intent_champion"]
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
        if t_needs.get("needs_cc"):
            comp_brief["cc"] = 0
        early_cnt = int(t_needs.get("early_count", 0) or 0)
        scaling_cnt = int(t_needs.get("scaling_count", 0) or 0)
        if scaling_cnt >= 3 and early_cnt == 0:
            comp_brief["tempo"] = "need_early"
        elif early_cnt >= 3 and scaling_cnt == 0:
            comp_brief["tempo"] = "need_scaling"
        if t_needs.get("needed_damage_type"):
            sev = t_needs.get("damage_skew_severity", "")
            comp_brief["need"] = (
                f"{t_needs['needed_damage_type']}({sev})" if sev else t_needs["needed_damage_type"]
            )
        if context.get("allies_remaining_to_pick") == 0:
            comp_brief["last"] = 1
        board["comp"] = comp_brief

        _ARCH_SHORT = {
            "Teamfight / Wombo": "Wombo",
            "Protect Carry": "Protect",
            "Poke / Siege": "Poke",
            "Pick / Dive": "Dive",
            "Splitpush": "Split",
            "Balanced": "Bal",
        }
        ally_arch = str(context.get("ally_comp_archetype") or t_needs.get("comp_archetype") or "")
        enemy_arch = str(
            context.get("enemy_comp_archetype")
            or context["enemy_comp_threats"].get("comp_archetype")
            or ""
        )
        if ally_arch or enemy_arch:
            board["arch"] = (
                f"{_ARCH_SHORT.get(ally_arch, ally_arch) or '?'}"
                f"v{_ARCH_SHORT.get(enemy_arch, enemy_arch) or '?'}"
            )

        if t_needs.get("gap_summary"):
            board["gap"] = t_needs["gap_summary"]
        if context["enemy_comp_threats"].get("threat_tags"):
            board["threats"] = context["enemy_comp_threats"]["threat_tags"]
        enemy_melee = int(context["enemy_comp_threats"].get("melee_count", 0) or 0)
        if enemy_melee >= 3:
            board["melee"] = enemy_melee
        chan_cnt = sum(1 for e in enemies_low if e in _CHANNEL_RESET_THREATS)
        dash_cnt = sum(1 for e in enemies_low if e in _HIGH_MOBILITY_DASH_THREATS)
        proj_cnt = sum(1 for e in enemies_low if e in _KEY_PROJECTILE_THREATS)
        stl_cnt = sum(1 for e in enemies_low if e in _STEALTH_AMBUSH_THREATS)
        if chan_cnt >= 1:
            board["chan"] = chan_cnt
        if dash_cnt >= 1:
            board["dash"] = dash_cnt
        if proj_cnt >= 1:
            board["proj"] = proj_cnt
        if stl_cnt >= 1:
            board["stl"] = stl_cnt

        # For ban turns, include compact board threat context; for pick turns, all matchup/synergy
        # edges are already pre-synthesized directly onto each candidate in `cands` (`vs+`/`vs-`/`syn+`/`syn-`/`fit`).
        if turn_type == "ban":
            compact_ally_syn = {
                ally: [
                    f"{s['ally']}({s['win_rate']}%)"
                    for s in edges
                    if str(s.get("ally", "")).lower() not in unavailable_low
                    and float(s.get("synergy_delta", float(s.get("win_rate", 50.0)) - 50.0)) > 0
                ][:4]
                for ally, edges in context["ally_board_synergies"].items()
                if edges
            }
            compact_ally_syn = {k: v for k, v in compact_ally_syn.items() if v}
            if compact_ally_syn:
                board["ally_syn"] = compact_ally_syn

        # Trim personal stats: on pick turns shortlisted champs carry compact `my` inline,
        # so only emit non-shortlisted role-relevant recent picks (<=3) to keep prompt well under token budget.
        if turn_type == "ban":
            compact_recent = [
                f"{c['champion_name']}({c['games']}g,{c['win_rate']}%)"
                for c in context["recent_champions"]
                if c["champion_name"].lower() in shortlisted_lows
                or (c.get("primary_role", "").upper() == context["role"])
            ][:5]
            role_up = str(context.get("role", "") or "").upper()
            role_masteries = [
                m
                for m in context["masteries"]
                if role_up
                in {
                    str(r).upper()
                    for r in (
                        champ_traits_map.get(m["champion_name"].lower(), {}).get("roles") or []
                    )
                }
                and int(m.get("mastery_points", 0) or 0) >= 1_000
            ]
            chosen_masteries = role_masteries or [
                m
                for m in context["masteries"]
                if int(m.get("mastery_points", 0) or 0) >= 1_000
            ]
            compact_mastery = [
                f"{m['champion_name']}({round(int(m['mastery_points']) / 1000)}k)"
                for m in chosen_masteries
            ][:5]
        else:
            compact_recent = [
                f"{c['champion_name']}({c['games']}g,{round(float(c['win_rate']))}%)"
                for c in context["recent_champions"]
                if c["champion_name"].lower() in shortlisted_lows
                and c.get("primary_role", "").upper() == context["role"]
            ][:3]
            compact_mastery = []

        prompt_obj = {
            "turn": turn_type,
            "role": context["role"],
            "side": context["my_side"],
            "board": board,
            "cands": compact_meta,
        }
        if compact_lane:
            prompt_obj["lane"] = compact_lane
        dna_compact = format_playstyle_for_prompt(
            context.get("player_playstyle"), context["role"], turn_type
        )
        if dna_compact:
            prompt_obj["dna"] = dna_compact
        if compact_recent or compact_mastery:
            tie: dict[str, Any] = {}
            if compact_recent:
                tie["recent"] = compact_recent
            if compact_mastery:
                tie["mastery"] = compact_mastery
            prompt_obj["tie"] = tie
        encoded = json.dumps(prompt_obj, separators=(",", ":"))
        if len(encoded) > 2920:
            for row in reversed(compact_meta):
                if len(encoded) <= 2920:
                    break
                if len(row.get("t", [])) > 2:
                    row["t"] = row["t"][:2]
                    encoded = json.dumps(prompt_obj, separators=(",", ":"))
            if len(encoded) > 2920:
                for row in reversed(compact_meta):
                    if len(encoded) <= 2920:
                        break
                    if len(row.get("fit", [])) > 2:
                        row["fit"] = row["fit"][:2]
                        encoded = json.dumps(prompt_obj, separators=(",", ":"))
            if len(encoded) > 2920 and "tie" in prompt_obj:
                prompt_obj.pop("tie", None)
                encoded = json.dumps(prompt_obj, separators=(",", ":"))
            if len(encoded) > 2920 and "gap" in board:
                board["gap"] = board["gap"][:64]
                encoded = json.dumps(prompt_obj, separators=(",", ":"))
            if len(encoded) > 2920 and "ally_syn" in board:
                board.pop("ally_syn", None)
                encoded = json.dumps(prompt_obj, separators=(",", ":"))
            if len(encoded) > 2920:
                for row in reversed(compact_meta):
                    if len(encoded) <= 2920:
                        break
                    if "sb" in row:
                        row.pop("sb", None)
                        encoded = json.dumps(prompt_obj, separators=(",", ":"))
            if len(encoded) > 2920 and "dna" in prompt_obj:
                prompt_obj.pop("dna", None)
                encoded = json.dumps(prompt_obj, separators=(",", ":"))
        return encoded
