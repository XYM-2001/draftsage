"""100% Non-LLM deterministic ARAM: Mayhem In-Game Augment & Refresh Decision Engine.

Zero LLM calls, zero AI tokens, sub-5ms execution:
- Evaluates the 3 offered augments against the champion's live OP.GG ARAM: Mayhem
  strength catalog (true OP.GG tiers 0=S+ .. 5=D across Silver / Gold / Prismatic).
- Models exact ARAM: Mayhem mechanics:
    1. Per-slot independent refreshes (1 refresh per offered slot, reset each screen).
    2. No-duplicate pool removal (offered + already-seen/picked augments removed).
    3. Optional Command Line Headliner rarity upgrade on refresh (Silver -> Gold, Gold -> Prismatic).
- Computes exact closed-form hypergeometric upgrade probability, S+/S hit chance,
  and order-statistic expected strength gain with zero randomness.
- Strictly Riot Games compliant: NEVER exposes augment win rates or placements,
  and always presents ranked multi-option tradeoffs preserving player agency.
"""

from __future__ import annotations

import difflib
import math
import re
from typing import Literal

from pydantic import BaseModel, Field

from draftsage.services.opgg_mcp import AramAugmentInfo

RarityType = Literal["auto", "silver", "gold", "prismatic", "all", "unknown"]
RefreshVerdict = Literal[
    "LOCK_IN",
    "KEEP_OR_FREE_ROLL",
    "REFRESH_WEAK_SLOTS",
    "REFRESH_ALL",
    "PICK_BEST_NO_REFRESH",
]
SlotAction = Literal[
    "LOCK_IN",
    "KEEP_BACKUP",
    "FREE_ROLL",
    "REFRESH",
    "NO_REFRESH_LEFT",
]

_RARITY_UPGRADE_NEXT: dict[str, str] = {
    "silver": "gold",
    "gold": "prismatic",
    "prismatic": "prismatic",
}


class EvaluatedAugmentOption(BaseModel):
    """Ranked evaluation of one offered in-game augment card."""

    rank: int  # 1 = best, 2 = runner-up, 3 = weakest
    slot_index: int  # Original 0-indexed slot position on screen
    query: str
    matched: bool = True
    id: int = 0
    name: str
    rarity: str = "unknown"
    tier: int = 3
    grade: str = "B"
    strength_score: float = 50.0
    percentile: float = 50.0
    pool_rank: int = 0
    pool_total: int = 0
    popular: float = 0.0
    icon_url: str = ""
    description: str = ""
    refresh_available: bool = True
    slot_action: SlotAction = "KEEP_BACKUP"
    reason: str = ""


class ChaseTargetAugment(BaseModel):
    """High-value remaining unseen augment in the refresh pool."""

    id: int = 0
    name: str
    rarity: str = "unknown"
    tier: int = 0
    grade: str = "S+"
    strength_score: float = 95.0
    percentile: float = 98.0
    icon_url: str = ""
    description: str = ""


class MayhemAugmentEvaluation(BaseModel):
    """Complete deterministic non-LLM augment pick + refresh recommendation."""

    champion_name: str
    data_source: str = "opgg_live"
    uses_llm: bool = False
    engine: str = "opgg_augment_math"
    active_rarity: str = "unknown"
    refresh_target_rarity: str = "unknown"
    command_line_headliner: bool = False
    verdict: RefreshVerdict
    should_refresh: bool
    recommended_pick: str = ""
    recommended_pick_grade: str = ""
    recommended_pick_slot: int = 0
    slots_to_refresh: list[int] = Field(default_factory=list)
    headline: str
    detail: str
    pool_total: int = 0
    pool_remaining: int = 0
    better_remaining_count: int = 0
    s_plus_remaining_count: int = 0
    s_or_better_remaining_count: int = 0
    upgrade_probability_pct: float = 0.0
    single_slot_upgrade_pct: float = 0.0
    top_tier_hit_pct: float = 0.0  # Chance to hit S+ or S across recommended refreshes
    s_plus_hit_pct: float = 0.0
    expected_strength_gain: float = 0.0
    ranked_options: list[EvaluatedAugmentOption] = Field(default_factory=list)
    top_chase_targets: list[ChaseTargetAugment] = Field(default_factory=list)
    compliance_verified: bool = True


_NORM_KEY_RE = re.compile(r"[^a-z0-9]+")
_WIN_RATE_RE = re.compile(r"\bwin\s*rate\b", re.I)


def _norm_key(text: str) -> str:
    return _NORM_KEY_RE.sub("", (text or "").strip().lower())


def match_augment_in_catalog(
    query: str,
    catalog: list[AramAugmentInfo],
    preferred_rarity: str = "auto",
    _index: dict[str, tuple[dict[str, AramAugmentInfo], dict[str, AramAugmentInfo], list[tuple[str, AramAugmentInfo]]]] | None = None,
) -> AramAugmentInfo | None:
    """Resolve an augment name, key, or partial typing to its catalog entry."""
    raw = (query or "").strip()
    if not raw or not catalog:
        return None
    low = raw.lower()
    nk = _norm_key(raw)

    def _search_indexed(
        exact_map: dict[str, AramAugmentInfo],
        norm_map: dict[str, AramAugmentInfo],
        lowered_items: list[tuple[str, AramAugmentInfo]],
    ) -> AramAugmentInfo | None:
        # 1. O(1) exact name or key match
        hit_exact = exact_map.get(low)
        if hit_exact is not None:
            return hit_exact
        # 2. O(1) normalized alphanumeric exact match
        if nk:
            hit_norm = norm_map.get(nk)
            if hit_norm is not None:
                return hit_norm
        # 3. Prefix match (sorted by strongest tier first so fast typing resolves cleanly)
        for name_low, aug in lowered_items:
            if name_low.startswith(low):
                return aug
        # 4. Substring match
        if len(low) >= 3:
            for name_low, aug in lowered_items:
                if low in name_low:
                    return aug
        # 5. Fuzzy fallback
        names_map = {name_low: aug for name_low, aug in lowered_items}
        close = difflib.get_close_matches(low, list(names_map.keys()), n=1, cutoff=0.68)
        if close:
            return names_map[close[0]]
        return None

    if _index is not None:
        pref_key = preferred_rarity if preferred_rarity in {"silver", "gold", "prismatic"} else "all"
        bucket = _index.get(pref_key) or _index.get("all")
        if bucket is not None:
            hit = _search_indexed(*bucket)
            if hit is not None:
                return hit
            if pref_key != "all" and "all" in _index:
                return _search_indexed(*_index["all"])
        return None

    # Fallback path for direct standalone callers without a pre-built index
    pool = catalog
    if preferred_rarity in {"silver", "gold", "prismatic"}:
        filtered = [a for a in catalog if a.rarity == preferred_rarity]
        if filtered:
            pool = filtered

    def _search_in(items: list[AramAugmentInfo]) -> AramAugmentInfo | None:
        lowered = [(a.name.lower(), a) for a in items]
        for name_low, aug in lowered:
            if name_low == low or (aug.key and aug.key.lower() == low):
                return aug
        if nk:
            for _, aug in lowered:
                if _norm_key(aug.name) == nk or (aug.key and _norm_key(aug.key) == nk):
                    return aug
        for name_low, aug in lowered:
            if name_low.startswith(low):
                return aug
        if len(low) >= 3:
            for name_low, aug in lowered:
                if low in name_low:
                    return aug
        names_map = {name_low: aug for name_low, aug in lowered}
        close = difflib.get_close_matches(low, list(names_map.keys()), n=1, cutoff=0.68)
        if close:
            return names_map[close[0]]
        return None

    hit = _search_in(pool)
    if hit is None and pool is not catalog:
        hit = _search_in(catalog)
    return hit


def _build_catalog_index(
    catalog: list[AramAugmentInfo],
) -> dict[str, tuple[dict[str, AramAugmentInfo], dict[str, AramAugmentInfo], list[tuple[str, AramAugmentInfo]]]]:
    """Build O(1) exact/normalized lookup maps partitioned by rarity for fast repeated matching."""
    buckets: dict[str, list[AramAugmentInfo]] = {"all": catalog}
    for aug in catalog:
        if aug.rarity in {"silver", "gold", "prismatic"}:
            buckets.setdefault(aug.rarity, []).append(aug)
    result: dict[str, tuple[dict[str, AramAugmentInfo], dict[str, AramAugmentInfo], list[tuple[str, AramAugmentInfo]]]] = {}
    for bkey, items in buckets.items():
        exact_map: dict[str, AramAugmentInfo] = {}
        norm_map: dict[str, AramAugmentInfo] = {}
        lowered: list[tuple[str, AramAugmentInfo]] = []
        for aug in items:
            nl = aug.name.lower()
            lowered.append((nl, aug))
            exact_map.setdefault(nl, aug)
            if aug.key:
                kl = aug.key.lower()
                exact_map.setdefault(kl, aug)
                norm_map.setdefault(_norm_key(aug.key), aug)
            norm_map.setdefault(_norm_key(aug.name), aug)
        result[bkey] = (exact_map, norm_map, lowered)
    return result


_CATALOG_INDEX_CACHE: dict[tuple[int, int, str, str], dict[str, tuple[dict[str, AramAugmentInfo], dict[str, AramAugmentInfo], list[tuple[str, AramAugmentInfo]]]]] = {}


def _get_cached_catalog_index(
    catalog: list[AramAugmentInfo],
) -> dict[str, tuple[dict[str, AramAugmentInfo], dict[str, AramAugmentInfo], list[tuple[str, AramAugmentInfo]]]]:
    if not catalog:
        return {}
    key = (id(catalog), len(catalog), catalog[0].name, catalog[-1].name)
    cached = _CATALOG_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_CATALOG_INDEX_CACHE) >= 24:
        _CATALOG_INDEX_CACHE.pop(next(iter(_CATALOG_INDEX_CACHE)))
    built = _build_catalog_index(catalog)
    _CATALOG_INDEX_CACHE[key] = built
    return built


def _hypergeom_at_least_one(pool_size: int, target_count: int, draws: int) -> float:
    """Exact probability (0..100%) of drawing >= 1 target in `draws` draws without replacement."""
    n = max(0, int(pool_size))
    m = max(0, min(n, int(target_count)))
    k = max(0, min(n, int(draws)))
    if n == 0 or m == 0 or k == 0:
        return 0.0
    if k > (n - m):
        return 100.0
    miss_prob = math.comb(n - m, k) / math.comb(n, k)
    return round(max(0.0, min(100.0, (1.0 - miss_prob) * 100.0)), 1)


def _expected_best_strength_gain(
    current_best_score: float,
    remaining_scores: list[float],
    draws: int,
) -> float:
    """Exact expected gain E[max(current_best, max(X_1..X_k)) - current_best] without replacement."""
    n = len(remaining_scores)
    k = max(0, min(n, int(draws)))
    if n == 0 or k == 0:
        return 0.0
    sorted_scores = sorted(remaining_scores)
    denom = math.comb(n, k)
    if denom <= 0:
        return 0.0
    expected_best = 0.0
    for j in range(k - 1, n):
        prob_max_is_j = math.comb(j, k - 1) / denom
        expected_best += max(current_best_score, sorted_scores[j]) * prob_max_is_j
    return round(max(0.0, expected_best - current_best_score), 1)


def _infer_active_rarity(
    matched_augs: list[AramAugmentInfo | None],
    requested_rarity: str,
) -> str:
    req = (requested_rarity or "auto").strip().lower()
    if req in {"silver", "gold", "prismatic"}:
        return req
    counts: dict[str, int] = {}
    for aug in matched_augs:
        if aug is not None and aug.rarity in {"silver", "gold", "prismatic"}:
            counts[aug.rarity] = counts.get(aug.rarity, 0) + 1
    if counts:
        return max(counts.items(), key=lambda kv: kv[1])[0]
    return "unknown"


def _scrub_compliance_text(text: str) -> str:
    if not text or ("win" not in text and "Win" not in text and "WIN" not in text):
        return text
    return _WIN_RATE_RE.sub("strength", text)


def evaluate_augment_offer(
    champion_name: str,
    catalog: list[AramAugmentInfo],
    offered: list[str],
    data_source: str = "opgg_live",
    rarity: str = "auto",
    refreshes_available: list[bool] | None = None,
    already_seen: list[str] | None = None,
    command_line_headliner: bool = False,
) -> MayhemAugmentEvaluation:
    """Evaluate 1-3 offered ARAM: Mayhem augments and give an exact non-LLM pick + refresh plan."""
    # Preserve real 0..2 screen slot positions even when a slot is temporarily empty
    # (e.g. ["", "Vulnerability", "Bread And Jam"] -> slots 1 & 2 = "Slot 2" & "Slot 3").
    indexed_offered: list[tuple[int, str]] = [
        (idx, str(o or "").strip())
        for idx, o in enumerate(offered[:3])
        if str(o or "").strip()
    ]
    if not indexed_offered:
        return MayhemAugmentEvaluation(
            champion_name=champion_name,
            data_source=data_source,
            active_rarity=rarity if rarity in {"silver", "gold", "prismatic"} else "unknown",
            refresh_target_rarity=rarity if rarity in {"silver", "gold", "prismatic"} else "unknown",
            command_line_headliner=command_line_headliner,
            verdict="PICK_BEST_NO_REFRESH",
            should_refresh=False,
            headline="Select or type your 3 offered augments",
            detail="Enter the 3 augments shown on your screen for instant OP.GG tier ranking and refresh math.",
        )

    # Normalize per-slot refresh flags matching original screen slot positions
    slot_refresh_map: dict[int, bool] = {}
    for pos_in_list, (screen_idx, _) in enumerate(indexed_offered):
        if refreshes_available is not None and screen_idx < len(refreshes_available):
            slot_refresh_map[screen_idx] = bool(refreshes_available[screen_idx])
        elif refreshes_available is not None and pos_in_list < len(refreshes_available):
            slot_refresh_map[screen_idx] = bool(refreshes_available[pos_in_list])
        else:
            slot_refresh_map[screen_idx] = True

    # Match offered cards against catalog using O(1) cached index
    cat_index = _get_cached_catalog_index(catalog)
    matched_list: list[AramAugmentInfo | None] = [
        match_augment_in_catalog(q, catalog, preferred_rarity=rarity, _index=cat_index)
        for _, q in indexed_offered
    ]
    active_rarity = _infer_active_rarity(matched_list, rarity)

    # Build active rarity pool & per-rarity rank lookup
    if active_rarity in {"silver", "gold", "prismatic"}:
        active_pool = [a for a in catalog if a.rarity == active_rarity]
        if not active_pool:
            active_pool = list(catalog)
    else:
        active_pool = list(catalog)

    pool_rank_map: dict[str, int] = {a.name.lower(): i + 1 for i, a in enumerate(active_pool)}
    pool_total = len(active_pool)

    # Build refresh destination pool (handles Command Line Headliner rarity upgrade!)
    refresh_target_rarity = active_rarity
    if command_line_headliner and active_rarity in _RARITY_UPGRADE_NEXT:
        refresh_target_rarity = _RARITY_UPGRADE_NEXT[active_rarity]
        refresh_pool = [a for a in catalog if a.rarity == refresh_target_rarity]
        if not refresh_pool:
            refresh_pool = list(active_pool)
            refresh_target_rarity = active_rarity
    else:
        refresh_pool = list(active_pool)

    # Remove all offered + already-seen/picked augments (no-duplicate rule)
    excluded_keys: set[str] = set()
    for aug in matched_list:
        if aug is not None:
            excluded_keys.add(aug.name.lower())
    for seen_name in already_seen or []:
        s_clean = str(seen_name or "").strip()
        if not s_clean:
            continue
        excluded_keys.add(s_clean.lower())
        seen_hit = match_augment_in_catalog(
            s_clean, catalog, preferred_rarity="auto", _index=cat_index
        )
        if seen_hit is not None:
            excluded_keys.add(seen_hit.name.lower())

    remaining_pool = [a for a in refresh_pool if a.name.lower() not in excluded_keys]
    pool_remaining = len(remaining_pool)

    # Build evaluated options and sort strongest-first
    raw_options: list[EvaluatedAugmentOption] = []
    for (slot_idx, query), aug in zip(indexed_offered, matched_list):
        can_refresh = slot_refresh_map.get(slot_idx, True)
        if aug is not None:
            p_rank = pool_rank_map.get(aug.name.lower(), 0)
            p_total = pool_total if p_rank > 0 else len(catalog)
            if p_rank == 0:
                # Matched from another rarity (e.g., mixed selection); find rank in its own rarity
                own_pool = [a for a in catalog if a.rarity == aug.rarity] if aug.rarity in {"silver", "gold", "prismatic"} else catalog
                p_total = len(own_pool)
                for idx_own, item in enumerate(own_pool, start=1):
                    if item.name.lower() == aug.name.lower():
                        p_rank = idx_own
                        break
            raw_options.append(
                EvaluatedAugmentOption(
                    rank=0,
                    slot_index=slot_idx,
                    query=query,
                    matched=True,
                    id=aug.id,
                    name=aug.name,
                    rarity=aug.rarity,
                    tier=aug.tier,
                    grade=aug.grade,
                    strength_score=aug.strength_score,
                    percentile=aug.percentile,
                    pool_rank=p_rank,
                    pool_total=p_total,
                    popular=aug.popular,
                    icon_url=aug.icon_url,
                    description=_scrub_compliance_text(aug.description),
                    refresh_available=can_refresh,
                )
            )
        else:
            raw_options.append(
                EvaluatedAugmentOption(
                    rank=0,
                    slot_index=slot_idx,
                    query=query,
                    matched=False,
                    name=query,
                    rarity=active_rarity,
                    tier=3,
                    grade="B",
                    strength_score=50.0,
                    percentile=45.0,
                    pool_rank=0,
                    pool_total=pool_total,
                    description="Not listed in this champion's live OP.GG sample yet — pick from autocomplete or verify spelling.",
                    refresh_available=can_refresh,
                )
            )

    ranked = sorted(
        raw_options,
        key=lambda o: (0 if o.matched else 1, o.tier, -o.strength_score, -o.popular, o.slot_index),
    )
    for idx, opt in enumerate(ranked, start=1):
        opt.rank = idx

    # If none of the typed inputs matched any augment in the catalog, guide the user cleanly
    if not any(opt.matched for opt in ranked):
        for opt in ranked:
            opt.slot_action = "KEEP_BACKUP" if opt.refresh_available else "NO_REFRESH_LEFT"
            opt.reason = "No matching OP.GG augment found yet — keep typing or click a suggestion from the dropdown."
        chase_candidates = [a for a in remaining_pool if a.tier <= 1] or remaining_pool
        return MayhemAugmentEvaluation(
            champion_name=champion_name,
            data_source=data_source,
            uses_llm=False,
            engine="opgg_augment_math",
            active_rarity=active_rarity,
            refresh_target_rarity=refresh_target_rarity,
            command_line_headliner=command_line_headliner,
            verdict="PICK_BEST_NO_REFRESH",
            should_refresh=False,
            recommended_pick="",
            recommended_pick_grade="",
            recommended_pick_slot=ranked[0].slot_index,
            slots_to_refresh=[],
            headline="Pick matching augments from autocomplete or tier list",
            detail=(
                f"None of the entered names matched {champion_name}'s live OP.GG augment catalog yet. "
                "Select from the autocomplete dropdown or click '+ Slot' below."
            ),
            pool_total=pool_total,
            pool_remaining=pool_remaining,
            ranked_options=ranked,
            top_chase_targets=[
                ChaseTargetAugment(
                    id=a.id,
                    name=a.name,
                    rarity=a.rarity,
                    tier=a.tier,
                    grade=a.grade,
                    strength_score=a.strength_score,
                    percentile=a.percentile,
                    icon_url=a.icon_url,
                    description=_scrub_compliance_text(a.description),
                )
                for a in chase_candidates[:5]
            ],
            compliance_verified=True,
        )

    best = ranked[0]
    best_tier = best.tier
    best_score = best.strength_score

    # Count upgrades in remaining unseen refresh pool
    # If Command Line Headliner upgrades rarity (e.g., Silver -> Gold, Gold -> Prismatic),
    # higher-rarity Tier 0/1/2 cards represent a real power upgrade over lower-rarity cards.
    rarity_step_bonus = 7.0 if (command_line_headliner and refresh_target_rarity != active_rarity) else 0.0
    better_remaining = [
        a
        for a in remaining_pool
        if (a.strength_score + rarity_step_bonus) > (best_score + 1.5)
        or (a.tier < best_tier)
        or (rarity_step_bonus > 0 and a.tier <= 1 and best_tier >= 1)
    ]
    s_plus_remaining = [a for a in remaining_pool if a.tier == 0]
    s_or_better_remaining = [a for a in remaining_pool if a.tier <= 1]

    available_refresh_slots = [o.slot_index for o in ranked if o.refresh_available]
    weak_refresh_slots = [o.slot_index for o in ranked[1:] if o.refresh_available]

    single_slot_upgrade_pct = _hypergeom_at_least_one(pool_remaining, len(better_remaining), 1)
    remaining_effective_scores = [min(99.5, a.strength_score + rarity_step_bonus) for a in remaining_pool]

    # Decide exact verdict & per-slot actions using ARAM: Mayhem per-slot refresh strategy
    slots_to_refresh: list[int] = []
    verdict: RefreshVerdict
    should_refresh: bool

    if not available_refresh_slots:
        verdict = "PICK_BEST_NO_REFRESH"
        should_refresh = False
        slots_to_refresh = []
        for opt in ranked:
            opt.slot_action = "LOCK_IN" if opt.rank == 1 else "NO_REFRESH_LEFT"
    elif best_tier == 0:
        # Best card is already OP.GG Tier 0 (S+)!
        # Lock it in! Never risk the S+ slot. If weak slots have unused refreshes and
        # strictly better S+ cards still exist, note the free-roll upside ONLY if top-3 isn't hit yet.
        verdict = "LOCK_IN"
        should_refresh = False
        slots_to_refresh = []
        for opt in ranked:
            if opt.rank == 1:
                opt.slot_action = "LOCK_IN"
            elif opt.tier == 0:
                opt.slot_action = "KEEP_BACKUP"
            elif opt.refresh_available and len(better_remaining) > 0 and best.pool_rank > 3:
                opt.slot_action = "FREE_ROLL"
            else:
                opt.slot_action = "KEEP_BACKUP" if opt.refresh_available else "NO_REFRESH_LEFT"
    elif best_tier == 1:
        # Best card is strong S-tier (Tier 1). Keep it safe!
        # Since per-slot refreshes don't carry over to future rounds, free-rolling weak slots
        # to fish for an S+ (or higher-rarity upgrade) is strictly free expected value.
        s_plus_free_prob = _hypergeom_at_least_one(pool_remaining, len(better_remaining), len(weak_refresh_slots))
        if weak_refresh_slots and len(better_remaining) > 0 and s_plus_free_prob >= 10.0:
            verdict = "KEEP_OR_FREE_ROLL"
            should_refresh = True
            slots_to_refresh = sorted(weak_refresh_slots)
            for opt in ranked:
                if opt.rank == 1:
                    opt.slot_action = "KEEP_BACKUP"
                elif opt.slot_index in slots_to_refresh:
                    opt.slot_action = "FREE_ROLL"
                else:
                    opt.slot_action = "NO_REFRESH_LEFT"
        elif command_line_headliner and refresh_target_rarity != active_rarity and best.refresh_available:
            verdict = "KEEP_OR_FREE_ROLL"
            should_refresh = True
            slots_to_refresh = sorted(available_refresh_slots)
            for opt in ranked:
                opt.slot_action = "KEEP_BACKUP" if opt.rank == 1 else ("FREE_ROLL" if opt.refresh_available else "NO_REFRESH_LEFT")
        else:
            verdict = "LOCK_IN"
            should_refresh = False
            slots_to_refresh = []
            for opt in ranked:
                if opt.rank == 1:
                    opt.slot_action = "LOCK_IN"
                else:
                    opt.slot_action = "KEEP_BACKUP" if opt.refresh_available else "NO_REFRESH_LEFT"
    elif best_tier == 2:
        # Best card is solid A-tier (Tier 2).
        # Hold the A card as a safety net while refreshing the weaker slots FIRST!
        if weak_refresh_slots:
            verdict = "REFRESH_WEAK_SLOTS"
            should_refresh = True
            slots_to_refresh = sorted(weak_refresh_slots)
            for opt in ranked:
                if opt.rank == 1:
                    opt.slot_action = "KEEP_BACKUP"
                elif opt.slot_index in slots_to_refresh:
                    opt.slot_action = "REFRESH"
                else:
                    opt.slot_action = "NO_REFRESH_LEFT"
        else:
            # Only the A-tier slot still has a refresh — check if refreshing it beats holding A
            if single_slot_upgrade_pct >= 52.0 or (command_line_headliner and refresh_target_rarity != active_rarity):
                verdict = "REFRESH_ALL"
                should_refresh = True
                slots_to_refresh = [best.slot_index]
                for opt in ranked:
                    opt.slot_action = "REFRESH" if opt.slot_index == best.slot_index else "NO_REFRESH_LEFT"
            else:
                verdict = "LOCK_IN"
                should_refresh = False
                slots_to_refresh = []
                for opt in ranked:
                    opt.slot_action = "LOCK_IN" if opt.rank == 1 else "NO_REFRESH_LEFT"
    else:
        # Best card is B / C / D (Tier 3-5) -> REFRESH!
        if len(better_remaining) == 0 and not (command_line_headliner and refresh_target_rarity != active_rarity):
            verdict = "LOCK_IN"
            should_refresh = False
            slots_to_refresh = []
            for opt in ranked:
                opt.slot_action = "LOCK_IN" if opt.rank == 1 else "NO_REFRESH_LEFT"
        else:
            verdict = "REFRESH_ALL"
            should_refresh = True
            # Recommend refreshing weakest slots first, then best slot if needed
            slots_to_refresh = [o.slot_index for o in reversed(ranked) if o.refresh_available]
            for opt in ranked:
                if not opt.refresh_available:
                    opt.slot_action = "NO_REFRESH_LEFT"
                elif opt.rank == 1 and len(slots_to_refresh) > 1:
                    # Refresh the weaker slots before risking the fallback slot
                    opt.slot_action = "KEEP_BACKUP"
                else:
                    opt.slot_action = "REFRESH"

    # Compute exact probabilities across the recommended refresh count (or available slots for reference)
    eval_draws = len(slots_to_refresh) if slots_to_refresh else len(weak_refresh_slots or available_refresh_slots)
    upgrade_prob_pct = _hypergeom_at_least_one(pool_remaining, len(better_remaining), eval_draws) if eval_draws > 0 else 0.0
    top_tier_hit_pct = _hypergeom_at_least_one(pool_remaining, len(s_or_better_remaining), eval_draws) if eval_draws > 0 else 0.0
    s_plus_hit_pct = _hypergeom_at_least_one(pool_remaining, len(s_plus_remaining), eval_draws) if eval_draws > 0 else 0.0
    expected_gain = (
        _expected_best_strength_gain(best_score, remaining_effective_scores, eval_draws)
        if eval_draws > 0
        else 0.0
    )

    # Generate concise per-option reasons (zero win-rate phrasing)
    for opt in ranked:
        rank_note = f"#{opt.pool_rank}/{opt.pool_total} {opt.rarity.title()}" if opt.pool_rank and opt.rarity != "unknown" else f"OP.GG {opt.grade}"
        if not opt.matched:
            opt.reason = "Unlisted in live OP.GG sample; refresh if you want a proven S+/S synergy."
        elif opt.slot_action == "LOCK_IN":
            opt.reason = f"Top OP.GG pick ({opt.grade} · {rank_note} · top {max(1, round(100 - opt.percentile))}%). Lock this in."
        elif opt.slot_action == "KEEP_BACKUP":
            if verdict == "KEEP_OR_FREE_ROLL":
                opt.reason = f"Strong {opt.grade} fallback ({rank_note}). Keep safe while free-rolling weaker slot(s) for S+."
            elif verdict == "REFRESH_WEAK_SLOTS":
                opt.reason = f"Solid {opt.grade} safety net ({rank_note}). Keep safe while refreshing weaker slots first."
            elif verdict == "REFRESH_ALL":
                opt.reason = f"Best of current weak hand ({opt.grade}). Refresh the weaker slots first, then refresh this if they miss."
            elif verdict == "LOCK_IN":
                if opt.tier <= 1:
                    opt.reason = f"Runner-up {opt.grade} ({rank_note}) — solid alternative, though {best.name} ranks higher."
                else:
                    opt.reason = f"Outranked by Slot {best.slot_index + 1} ({best.name}, {best.grade}) — skip and lock in #1."
            else:
                opt.reason = f"OP.GG {opt.grade} option ({rank_note})."
        elif opt.slot_action == "FREE_ROLL":
            opt.reason = f"Weaker than #{1} ({opt.grade} vs {best.grade}). Per-slot refresh is free upside without risking {best.name}."
        elif opt.slot_action == "REFRESH":
            opt.reason = f"Underperforms on {champion_name} ({opt.grade} · {rank_note}). Refresh this slot ({single_slot_upgrade_pct:.0f}% single-roll upgrade)."
        else:
            opt.reason = f"OP.GG {opt.grade} ({rank_note}). Refresh already used on this slot."

    # Build crisp, glanceable headline + actionable 1-sentence detail
    rarity_label = (
        f"{active_rarity.title()} -> {refresh_target_rarity.title()} (Command Line)"
        if command_line_headliner and refresh_target_rarity != active_rarity
        else (active_rarity.title() if active_rarity != "unknown" else "Pool")
    )
    slot_labels = ", ".join(f"Slot {s + 1}" for s in slots_to_refresh)

    if verdict == "LOCK_IN":
        headline = f"LOCK IN {best.name} ({best.grade})"
        if best_tier == 0 and any(o.slot_action == "FREE_ROLL" for o in ranked):
            free_slots = ", ".join(f"Slot {o.slot_index + 1}" for o in ranked if o.slot_action == "FREE_ROLL")
            detail = (
                f"{best.name} is an OP.GG S+ carry augment for {champion_name} (#{best.pool_rank}/{best.pool_total} {rarity_label}). "
                f"Pick it now — or optionally free-roll {free_slots} ({s_plus_hit_pct:.0f}% S+ chance) without risking {best.name}."
            )
        else:
            detail = (
                f"{best.name} ranks OP.GG {best.grade} (#{best.pool_rank}/{best.pool_total} {rarity_label}, "
                f"strength {best.strength_score:.0f}/100) for {champion_name}. No refresh needed."
            )
    elif verdict == "KEEP_OR_FREE_ROLL":
        headline = f"HOLD {best.name} ({best.grade}) · FREE-ROLL {slot_labels}"
        detail = (
            f"{best.name} is a strong OP.GG {best.grade} pick. Keep Slot {best.slot_index + 1} untouched and spend your "
            f"per-slot refresh on {slot_labels} for a {upgrade_prob_pct:.0f}% chance to upgrade ({s_plus_hit_pct:.0f}% to hit S+)."
        )
    elif verdict == "REFRESH_WEAK_SLOTS":
        headline = f"REFRESH {slot_labels} · HOLD {best.name} ({best.grade}) AS BACKUP"
        detail = (
            f"Hold Slot {best.slot_index + 1} ({best.name}, {best.grade}) as backup and refresh {slot_labels} first "
            f"for a {upgrade_prob_pct:.0f}% upgrade chance "
            f"({top_tier_hit_pct:.0f}% S+/S hit across {len(s_or_better_remaining)} top targets left in {rarity_label})."
        )
    elif verdict == "REFRESH_ALL":
        headline = f"USE REFRESH! ({upgrade_prob_pct:.0f}% UPGRADE CHANCE)"
        detail = (
            f"Current best is only {best.name} ({best.grade}). {len(better_remaining)}/{pool_remaining} unseen {rarity_label} augments "
            f"rank stronger ({top_tier_hit_pct:.0f}% chance to hit S+/S across {len(slots_to_refresh)} refresh{'es' if len(slots_to_refresh) != 1 else ''}). "
            f"Refresh weakest slots first: {slot_labels}."
        )
    else:
        headline = f"PICK {best.name} ({best.grade}) · NO REFRESHES LEFT"
        detail = (
            f"All slot refreshes are spent. {best.name} ({best.grade}, strength {best.strength_score:.0f}/100) is the highest-value "
            f"choice for {champion_name} out of the {len(ranked)} offered augment{'s' if len(ranked) != 1 else ''}."
        )

    # Top chase targets remaining in the refresh pool
    chase_candidates = [a for a in remaining_pool if a.tier <= 1] or remaining_pool
    top_chase = [
        ChaseTargetAugment(
            id=a.id,
            name=a.name,
            rarity=a.rarity,
            tier=a.tier,
            grade=a.grade,
            strength_score=a.strength_score,
            percentile=a.percentile,
            icon_url=a.icon_url,
            description=_scrub_compliance_text(a.description),
        )
        for a in chase_candidates[:5]
    ]

    return MayhemAugmentEvaluation(
        champion_name=champion_name,
        data_source=data_source,
        uses_llm=False,
        engine="opgg_augment_math",
        active_rarity=active_rarity,
        refresh_target_rarity=refresh_target_rarity,
        command_line_headliner=command_line_headliner,
        verdict=verdict,
        should_refresh=should_refresh,
        recommended_pick=best.name,
        recommended_pick_grade=best.grade,
        recommended_pick_slot=best.slot_index,
        slots_to_refresh=slots_to_refresh,
        headline=_scrub_compliance_text(headline),
        detail=_scrub_compliance_text(detail),
        pool_total=pool_total,
        pool_remaining=pool_remaining,
        better_remaining_count=len(better_remaining),
        s_plus_remaining_count=len(s_plus_remaining),
        s_or_better_remaining_count=len(s_or_better_remaining),
        upgrade_probability_pct=upgrade_prob_pct,
        single_slot_upgrade_pct=single_slot_upgrade_pct,
        top_tier_hit_pct=top_tier_hit_pct,
        s_plus_hit_pct=s_plus_hit_pct,
        expected_strength_gain=expected_gain,
        ranked_options=ranked,
        top_chase_targets=top_chase,
        compliance_verified=True,
    )
