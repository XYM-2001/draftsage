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
from functools import lru_cache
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
    base_strength_score: float = 50.0
    effective_strength_score: float = 50.0
    effective_grade: str = "B"
    context_delta: float = 0.0
    synergy_delta: float = 0.0
    build_delta: float = 0.0
    matchup_delta: float = 0.0
    timing_delta: float = 0.0
    sample_confidence: Literal["high", "medium", "low"] = "medium"
    strength_band: str = "Solid"
    factor_tags: list[str] = Field(default_factory=list)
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
    context_summary: list[str] = Field(default_factory=list)
    refresh_factors: list[str] = Field(default_factory=list)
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


def _infer_effective_tier_and_grade(score: float) -> tuple[int, str]:
    if score >= 88.0:
        return 0, "S+"
    if score >= 76.0:
        return 1, "S"
    if score >= 64.0:
        return 2, "A"
    if score >= 48.0:
        return 3, "B"
    if score >= 34.0:
        return 4, "C"
    return 5, "D"


def _compute_strength_band(score: float) -> str:
    if score >= 88.0:
        return "Godlike"
    if score >= 76.0:
        return "Strong"
    if score >= 64.0:
        return "Solid"
    if score >= 48.0:
        return "Average"
    return "Weak"


def _compute_sample_confidence(popular: float, tier: int) -> Literal["high", "medium", "low"]:
    if popular >= 4.0 or (tier <= 1 and popular >= 3.0):
        return "high"
    if 0.0 < popular < 1.2:
        return "low"
    if popular == 0.0 and tier >= 4:
        return "low"
    return "medium"


_AUGMENT_TAG_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("crit_spell", ("jeweled gauntlet", "abilities can critically strike", "spells can crit", "magic damage can crit")),
    ("crit_auto", ("critical strike", "crit chance", "infinity edge", "soul siphon", "critical rhythm", "it's critical", "vulnerability")),
    ("burn_dot", ("infernal conduit", "burn", "damage-over-time", "damage over time", "dots can crit", "vulnerability")),
    ("onhit_as", ("on-hit", "on hit", "attack speed", "dual wield", "tap dancer", "deft", "double tap", "typhoon", "twice thrice", "lightning strikes", "tickle monster", "light 'em up")),
    ("ability_haste", ("ability haste", "cooldown", "eureka", "recursion", "skilled sniper", "bread and", "mystic punch", "dashing", "apex inventor", "item haste")),
    ("range", ("attack range", "scoped", "scopier", "scopiest", "skilled sniper")),
    ("tank_hp", ("max health", "1250 health", "goliath", "tank engine", "heavy hitter", "mind to matter", "celestial body", "mountain soul", "rabble rousing")),
    ("shield_heal", ("heal", "shield", "courage of the colossus", "first-aid kit", "ocean soul", "rabble rousing", "windspeaker", "circle of death", "holy fire")),
    ("snowball_engage", ("snowball", "dashing", "earthwake", "blade waltz", "dash, blink")),
    ("scaling_stack", ("permanently gain", "stacking", "across takedowns", "phenomenal evil", "tank engine", "tap dancer", "stackosaurus", "heartsteel")),
    ("economy", ("stat anvil", "gold", "prismatic egg")),
    ("burst_exec", ("executioner", "below 50% health", "back to basics", "jeweled gauntlet", "double tap", "slash nearby", "deals bonus")),
    ("mobility_kite", ("move speed", "tap dancer", "shadow runner", "dash", "blink")),
    ("defensive_survival", ("courage of the colossus", "shrink ray", "frost wraith", "mountain soul", "celestial body", "goliath", "reducing their damage", "untargetable", "root nearby", "immobilize")),
    ("autocast_proc", ("omni soul", "dragon soul", "earthwake", "fire a bolt", "seismic explosions", "autocast")),
    ("anti_tank", ("armor penetration", "magic penetration", "thread the needle", "infernal conduit", "dual wield", "percent health", "max hp", "heavy hitter", "stacking burns")),
    ("ap_scaling", ("ability power", "witchful", "phenomenal evil", "eureka", "jeweled gauntlet", "archmage", "mind to matter", "skilled sniper")),
    ("ad_scaling", ("attack damage", "attack speed", "attack range", "critical strike", "dual wield", "tap dancer", "deft", "infinity edge", "soul siphon", "critical rhythm", "double tap", "typhoon", "tickle monster")),
)


@lru_cache(maxsize=512)
def _classify_augment_tags_cached(name_low: str, desc_low: str) -> frozenset[str]:
    blob = f"{name_low} {desc_low}"
    tags: set[str] = set()
    for tag, keywords in _AUGMENT_TAG_PATTERNS:
        if any(kw in blob for kw in keywords):
            tags.add(tag)
    return frozenset(tags)


def _classify_augment_tags(name: str, description: str) -> set[str]:
    return set(_classify_augment_tags_cached(name.lower(), description.lower()))


_COMBO_PAIRS: tuple[tuple[frozenset[str], float, str], ...] = (
    (frozenset({"jeweled gauntlet", "it's critical"}), 8.5, "+Combo: Spell Crit"),
    (frozenset({"jeweled gauntlet", "soul siphon"}), 8.5, "+Combo: Spell Lifesteal Crit"),
    (frozenset({"jeweled gauntlet", "vulnerability"}), 8.5, "+Combo: DoT Crit Multiply"),
    (frozenset({"jeweled gauntlet", "critical rhythm"}), 6.5, "+Combo: Crit Stack"),
    (frozenset({"jeweled gauntlet", "phenomenal evil"}), 7.0, "+Combo: Crit Scaling AP"),
    (frozenset({"infernal conduit", "phenomenal evil"}), 8.5, "+Combo: Burn AP Loop"),
    (frozenset({"infernal conduit", "vulnerability"}), 8.0, "+Combo: Crit Burn"),
    (frozenset({"infernal conduit", "skilled sniper"}), 6.5, "+Combo: Poke Cooldown Loop"),
    (frozenset({"infernal conduit", "eureka"}), 6.5, "+Combo: Hyper Burn Haste"),
    (frozenset({"infernal conduit", "recursion"}), 6.0, "+Combo: Burn Haste"),
    (frozenset({"scopier weapons", "dual wield"}), 8.0, "+Combo: Long-Range On-Hit"),
    (frozenset({"scopiest weapons", "dual wield"}), 8.5, "+Combo: Hyper-Range On-Hit"),
    (frozenset({"scoped weapons", "dual wield"}), 7.0, "+Combo: Range + Dual Bolt"),
    (frozenset({"scopier weapons", "tap dancer"}), 7.5, "+Combo: Safe Kite Speed"),
    (frozenset({"scopiest weapons", "tap dancer"}), 8.0, "+Combo: Untouchable Kite"),
    (frozenset({"scopier weapons", "deft"}), 6.0, "+Combo: Range DPS"),
    (frozenset({"dual wield", "tap dancer"}), 7.5, "+Combo: Attack Speed + MS"),
    (frozenset({"dual wield", "double tap"}), 7.5, "+Combo: On-Hit Echo"),
    (frozenset({"dual wield", "deft"}), 6.5, "+Combo: Hyper Attack Speed"),
    (frozenset({"goliath", "courage of the colossus"}), 7.5, "+Combo: Mega Shield Tank"),
    (frozenset({"goliath", "tank engine"}), 7.5, "+Combo: Infinite HP Stack"),
    (frozenset({"goliath", "heavy hitter"}), 8.0, "+Combo: HP-to-Damage"),
    (frozenset({"tank engine", "heavy hitter"}), 7.5, "+Combo: Stacking HP Bruiser"),
    (frozenset({"apex inventor", "courage of the colossus"}), 6.0, "+Combo: Item+Shield Tank"),
    (frozenset({"eureka", "phenomenal evil"}), 7.5, "+Combo: Infinite AP -> Haste"),
    (frozenset({"eureka", "witchful thinking"}), 6.0, "+Combo: Bonus AP -> Haste"),
    (frozenset({"first-aid kit", "rabble rousing"}), 6.5, "+Combo: Heal Engine"),
    (frozenset({"first-aid kit", "ocean soul"}), 6.0, "+Combo: Sustain Boost"),
    (frozenset({"first-aid kit", "courage of the colossus"}), 6.5, "+Combo: Giant Shield"),
    (frozenset({"dashing", "earthwake"}), 8.0, "+Combo: Dash Bomb Loop"),
)

_COMBO_PAIR_MAP: dict[frozenset[str], tuple[float, str]] = {
    pair: (bonus, label) for pair, bonus, label in _COMBO_PAIRS
}


def _score_augment_context(
    aug_name: str,
    aug_desc: str,
    base_tier: int,
    base_score: float,
    popular: float,
    *,
    has_context: bool,
    picked_names_low: set[str],
    picked_tags_list: list[set[str]] | list[frozenset[str]],
    player_level: int,
    game_time_seconds: float,
    items_joined: str,
    build_archetype: str,
    enemy_tank_count: int,
    enemy_ranged_count: int,
    enemy_assassin_dive_count: int,
    enemy_healer_count: int,
    picked_tags_union: frozenset[str] | None = None,
    picked_defense_count: int | None = None,
) -> tuple[float, float, float, float, float, float, int, str, list[str]]:
    """Compute contextual deltas and effective strength score/grade (zero LLM)."""
    if not has_context:
        eff_score = round(base_score, 1)
        return (eff_score, 0.0, 0.0, 0.0, 0.0, 0.0, base_tier, "", [])

    low_name = aug_name.strip().lower()
    tags = _classify_augment_tags_cached(low_name, aug_desc.lower())
    factors_weighted: list[tuple[float, str]] = []

    # 1. Picked-Augment Synergy & Anti-Redundancy
    synergy_delta = 0.0
    best_combo_label = ""
    if picked_names_low:
        for p_low in picked_names_low:
            if p_low == low_name:
                continue
            combo = _COMBO_PAIR_MAP.get(frozenset((low_name, p_low)))
            if combo is not None and combo[0] > synergy_delta:
                synergy_delta, best_combo_label = combo
    if best_combo_label:
        factors_weighted.append((abs(synergy_delta), best_combo_label))
    elif picked_tags_list or picked_tags_union:
        all_picked_tags: frozenset[str] | set[str] = (
            picked_tags_union
            if picked_tags_union is not None
            else set().union(*picked_tags_list)
        )
        if "burn_dot" in tags and ("ability_haste" in all_picked_tags or "ap_scaling" in all_picked_tags):
            synergy_delta += 3.5
            factors_weighted.append((3.5, "+Synergy: Spell/Haste Fit"))
        elif "crit_auto" in tags and ("onhit_as" in all_picked_tags or "range" in all_picked_tags):
            synergy_delta += 3.5
            factors_weighted.append((3.5, "+Synergy: DPS Multiplier"))
        elif "tank_hp" in tags and ("shield_heal" in all_picked_tags or "defensive_survival" in all_picked_tags):
            synergy_delta += 3.5
            factors_weighted.append((3.5, "+Synergy: Frontline Scale"))
        elif "ap_scaling" in tags and "ability_haste" in all_picked_tags:
            synergy_delta += 3.0
            factors_weighted.append((3.0, "+Synergy: Caster Loop"))

        defense_picks = (
            picked_defense_count
            if picked_defense_count is not None
            else sum(1 for pt in picked_tags_list if "defensive_survival" in pt and "burst_exec" not in pt)
        )
        if defense_picks >= 2 and "defensive_survival" in tags and not (tags & {"burst_exec", "anti_tank", "onhit_as", "ap_scaling"}):
            synergy_delta -= 3.5
            factors_weighted.append((3.5, "Redundant Defense"))

    synergy_delta = round(max(-5.0, min(10.0, synergy_delta)), 1)

    # 2. Item & Build Archetype Alignment
    build_delta = 0.0
    if "upgrade infinity edge" in low_name and "infinity edge" in items_joined:
        build_delta += 6.0
        factors_weighted.append((6.0, "+Owned IE Upgrade"))
    elif "apex inventor" in low_name and any(kw in items_joined for kw in ("heartsteel", "unending despair", "fimbulwinter", "zhonya")):
        build_delta += 5.5
        factors_weighted.append((5.5, "+Active Item Fit"))
    elif "mind to matter" in low_name and any(kw in items_joined for kw in ("archangel", "seraph", "rod of ages", "malignance", "luden", "fimbulwinter")):
        build_delta += 4.5
        factors_weighted.append((4.5, "+Mana Item Scale"))

    arch = build_archetype.strip().lower()
    if arch == "ap_caster":
        if tags & {"ap_scaling", "burn_dot", "crit_spell"}:
            build_delta += 4.5
            factors_weighted.append((4.5, "+AP Build Fit"))
        elif "ability_haste" in tags:
            build_delta += 2.5
            factors_weighted.append((2.5, "+Caster Haste Fit"))
        elif (tags & {"ad_scaling", "onhit_as", "crit_auto"}) and not (tags & {"crit_spell", "ap_scaling", "burn_dot"}):
            build_delta -= 4.5
            factors_weighted.append((4.5, "-Off-Build (AD Card)"))
    elif arch == "ad_crit":
        if tags & {"crit_auto", "range"}:
            build_delta += 4.5
            factors_weighted.append((4.5, "+Crit Carry Fit"))
        elif tags & {"onhit_as", "burst_exec"}:
            build_delta += 2.5
            factors_weighted.append((2.5, "+AD DPS Fit"))
        elif "celestial body" in low_name or ((tags & {"ap_scaling"}) and not (tags & {"crit_auto", "ad_scaling"})):
            build_delta -= 5.0
            factors_weighted.append((5.0, "-Off-Build (AP/Dmg Cut)"))
    elif arch == "ad_onhit":
        if tags & {"onhit_as", "range", "anti_tank"}:
            build_delta += 5.0
            factors_weighted.append((5.0, "+On-Hit Synergy"))
        elif (tags & {"ap_scaling", "tank_hp"}) and not (tags & {"onhit_as", "anti_tank"}):
            build_delta -= 4.0
            factors_weighted.append((4.0, "-Off-Build Fit"))
    elif arch == "ad_lethality":
        if tags & {"burst_exec", "snowball_engage", "ability_haste"}:
            build_delta += 4.5
            factors_weighted.append((4.5, "+Burst Assassin Fit"))
        elif (tags & {"ap_scaling", "shield_heal"}) and not (tags & {"burst_exec"}):
            build_delta -= 4.0
            factors_weighted.append((4.0, "-Off-Build Fit"))
    elif arch == "tank_hp":
        if tags & {"tank_hp", "defensive_survival"}:
            build_delta += 5.0
            factors_weighted.append((5.0, "+Tank Scaling"))
        elif tags & {"shield_heal", "snowball_engage"}:
            build_delta += 3.0
            factors_weighted.append((3.0, "+Frontline Fit"))
        elif (tags & {"crit_auto", "onhit_as", "ad_scaling"}) and "heavy hitter" not in low_name:
            build_delta -= 4.5
            factors_weighted.append((4.5, "-Squishy Carry Card"))
    elif arch == "bruiser":
        if tags & {"tank_hp", "defensive_survival", "snowball_engage", "ability_haste", "burst_exec"}:
            build_delta += 3.5
            factors_weighted.append((3.5, "+Bruiser Skirmish"))
        elif "ap_scaling" in tags and not (tags & {"ability_haste", "tank_hp"}):
            build_delta -= 3.5
            factors_weighted.append((3.5, "-Off-Build (Pure AP)"))
    elif arch == "enchanter":
        if tags & {"shield_heal", "ability_haste"}:
            build_delta += 5.5
            factors_weighted.append((5.5, "+Enchanter Core"))
        elif (tags & {"ad_scaling", "onhit_as", "crit_auto"}) and not (tags & {"shield_heal", "ability_haste"}):
            build_delta -= 5.0
            factors_weighted.append((5.0, "-Off-Build (AD Card)"))
    elif arch == "hybrid":
        if tags & {"ap_scaling", "onhit_as", "crit_spell", "ability_haste"}:
            build_delta += 3.5
            factors_weighted.append((3.5, "+Hybrid Scaling"))

    build_delta = round(max(-5.5, min(7.0, build_delta)), 1)

    # 3. Anonymized Enemy Team Composition Adaptation
    matchup_delta = 0.0
    if enemy_tank_count >= 2:
        if tags & {"anti_tank"}:
            bonus = 6.5 if enemy_tank_count >= 3 else 5.0
            matchup_delta += bonus
            factors_weighted.append((bonus, f"+Anti-Tank (vs {enemy_tank_count})"))
        elif tags & {"burn_dot", "onhit_as", "range"}:
            matchup_delta += 3.0
            factors_weighted.append((3.0, f"+Shreds {enemy_tank_count} Tanks"))
        elif "burst_exec" in tags and not (tags & {"anti_tank", "burn_dot", "onhit_as"}):
            matchup_delta -= 2.0
            factors_weighted.append((2.0, "-Weak vs Heavy Tanks"))

    if enemy_ranged_count >= 3:
        if "range" in tags:
            matchup_delta += 4.5
            factors_weighted.append((4.5, f"+Outranges {enemy_ranged_count} Poke"))
        elif "snowball_engage" in tags:
            matchup_delta += 4.0
            factors_weighted.append((4.0, f"+Gap-Close vs {enemy_ranged_count} Ranged"))
        elif tags & {"mobility_kite", "shield_heal"}:
            matchup_delta += 2.5
            factors_weighted.append((2.5, "+Anti-Poke Sustain"))

    if enemy_assassin_dive_count >= 2:
        if tags & {"defensive_survival", "shield_heal"}:
            matchup_delta += 4.0
            factors_weighted.append((4.0, f"+Anti-Dive (vs {enemy_assassin_dive_count})"))
        elif "burst_exec" in tags:
            matchup_delta += 2.0
            factors_weighted.append((2.0, "+Counter-Burst"))

    if enemy_healer_count >= 2:
        if tags & {"burst_exec", "burn_dot", "onhit_as"}:
            matchup_delta += 3.5
            factors_weighted.append((3.5, f"+Cuts Healing (vs {enemy_healer_count})"))

    matchup_delta = round(max(-4.0, min(7.0, matchup_delta)), 1)

    # 4. Game Timing / Augment Round (Level 3 Early Scaling vs Level 15 Late Spike)
    timing_delta = 0.0
    is_early = (0 < player_level <= 7) or (0.0 < game_time_seconds < 420.0)
    is_late = (player_level >= 14) or (game_time_seconds >= 720.0)
    if is_early:
        if tags & {"scaling_stack", "economy"}:
            timing_delta += 4.5
            factors_weighted.append((4.5, "+Early Scaling Spike"))
    elif is_late:
        if "economy" in tags:
            timing_delta -= 7.5
            factors_weighted.append((7.5, f"-Too Late (Lvl {player_level or 15})"))
        elif "scaling_stack" in tags:
            timing_delta -= 6.5
            factors_weighted.append((6.5, f"-Late Stack (Lvl {player_level or 15})"))
        elif tags & {"burst_exec", "range", "defensive_survival", "crit_spell", "onhit_as"}:
            timing_delta += 2.5
            factors_weighted.append((2.5, "+Instant Late Power"))

    timing_delta = round(max(-8.0, min(5.0, timing_delta)), 1)

    context_delta = round(synergy_delta + build_delta + matchup_delta + timing_delta, 1)
    effective_score = round(max(5.0, min(99.5, base_score + context_delta)), 1)

    if abs(context_delta) < 0.5:
        eff_tier = base_tier
        eff_grade = ""
    else:
        eff_tier, eff_grade = _infer_effective_tier_and_grade(effective_score)

    factors_weighted.sort(key=lambda pair: pair[0], reverse=True)
    top_tags = [lbl for _, lbl in factors_weighted[:3]]

    return (
        effective_score,
        context_delta,
        synergy_delta,
        build_delta,
        matchup_delta,
        timing_delta,
        eff_tier,
        eff_grade,
        top_tags,
    )


def evaluate_augment_offer(
    champion_name: str,
    catalog: list[AramAugmentInfo],
    offered: list[str],
    data_source: str = "opgg_live",
    rarity: str = "auto",
    refreshes_available: list[bool] | None = None,
    already_seen: list[str] | None = None,
    command_line_headliner: bool = False,
    picked_augments: list[str] | None = None,
    player_level: int | None = 0,
    game_time_seconds: float | None = 0.0,
    items: list[str] | None = None,
    build_archetype: str = "",
    enemy_champions: list[str] | None = None,
    enemy_tank_count: int | None = 0,
    enemy_ranged_count: int | None = 0,
    enemy_assassin_dive_count: int | None = 0,
    enemy_healer_count: int | None = 0,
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

    player_level = int(player_level or 0)
    game_time_seconds = float(game_time_seconds or 0.0)
    enemy_tank_count = int(enemy_tank_count or 0)
    enemy_ranged_count = int(enemy_ranged_count or 0)
    enemy_assassin_dive_count = int(enemy_assassin_dive_count or 0)
    enemy_healer_count = int(enemy_healer_count or 0)
    clean_picked = [str(p).strip() for p in (picked_augments or []) if str(p or "").strip()]
    clean_items = [str(i).strip() for i in (items or []) if str(i or "").strip()]
    clean_enemies = [str(e).strip() for e in (enemy_champions or []) if str(e or "").strip()]
    has_context = bool(
        clean_picked
        or player_level > 0
        or game_time_seconds > 0.0
        or clean_items
        or (build_archetype or "").strip()
        or clean_enemies
        or enemy_tank_count > 0
        or enemy_ranged_count > 0
        or enemy_assassin_dive_count > 0
        or enemy_healer_count > 0
    )

    # Match offered cards against catalog using O(1) cached index
    cat_index = _get_cached_catalog_index(catalog)
    matched_list: list[AramAugmentInfo | None] = [
        match_augment_in_catalog(q, catalog, preferred_rarity=rarity, _index=cat_index)
        for _, q in indexed_offered
    ]
    active_rarity = _infer_active_rarity(matched_list, rarity)

    # Classify picked augments for combo/tag synergy checks
    picked_names_low: set[str] = set()
    picked_tags_list: list[frozenset[str]] = []
    for pname in clean_picked:
        p_hit = match_augment_in_catalog(pname, catalog, preferred_rarity="auto", _index=cat_index)
        if p_hit is not None:
            p_low = p_hit.name.lower()
            picked_names_low.add(p_low)
            picked_tags_list.append(_classify_augment_tags_cached(p_low, p_hit.description.lower()))
        else:
            p_low = pname.lower()
            picked_names_low.add(p_low)
            picked_tags_list.append(_classify_augment_tags_cached(p_low, ""))
    picked_tags_union: frozenset[str] = frozenset().union(*picked_tags_list) if picked_tags_list else frozenset()
    picked_defense_count: int = sum(
        1 for pt in picked_tags_list if "defensive_survival" in pt and "burst_exec" not in pt
    )

    items_joined = " | ".join(clean_items).lower()

    # Build context summary chips (purely anonymized champion/build/round metadata)
    context_summary: list[str] = []
    if player_level > 0:
        phase_lbl = "Early" if player_level <= 7 else ("Late" if player_level >= 14 else "Mid")
        context_summary.append(f"Lvl {player_level} ({phase_lbl})")
    elif game_time_seconds > 0:
        mins = int(game_time_seconds // 60)
        context_summary.append(f"{mins}m Game")
    if build_archetype:
        arch_labels = {
            "ap_caster": "AP Build",
            "ad_crit": "Crit Carry",
            "ad_onhit": "On-Hit DPS",
            "ad_lethality": "Lethality Burst",
            "tank_hp": "Tank Frontline",
            "bruiser": "Bruiser",
            "enchanter": "Enchanter",
            "hybrid": "Hybrid Build",
        }
        context_summary.append(arch_labels.get(build_archetype, build_archetype.replace("_", " ").title()))
    if enemy_tank_count >= 2:
        context_summary.append(f"vs {enemy_tank_count} Tanks")
    if enemy_ranged_count >= 3:
        context_summary.append(f"vs {enemy_ranged_count} Ranged/Poke")
    if enemy_assassin_dive_count >= 2:
        context_summary.append(f"vs {enemy_assassin_dive_count} Dive")
    if enemy_healer_count >= 2:
        context_summary.append(f"vs {enemy_healer_count} Healers")
    if clean_picked:
        context_summary.append(f"{len(clean_picked)} Picked")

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

    # Remove all offered + picked + already-seen augments (no-duplicate rule)
    excluded_keys: set[str] = set(picked_names_low)
    for aug in matched_list:
        if aug is not None:
            excluded_keys.add(aug.name.lower())
    for seen_name in [*(already_seen or []), *clean_picked]:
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
                own_pool = [a for a in catalog if a.rarity == aug.rarity] if aug.rarity in {"silver", "gold", "prismatic"} else catalog
                p_total = len(own_pool)
                for idx_own, item in enumerate(own_pool, start=1):
                    if item.name.lower() == aug.name.lower():
                        p_rank = idx_own
                        break
            (
                eff_score,
                ctx_delta,
                syn_delta,
                bld_delta,
                mup_delta,
                tmg_delta,
                eff_tier,
                eff_grade_override,
                factor_tags,
            ) = _score_augment_context(
                aug.name,
                aug.description,
                aug.tier,
                aug.strength_score,
                aug.popular,
                has_context=has_context,
                picked_names_low=picked_names_low,
                picked_tags_list=picked_tags_list,
                player_level=player_level,
                game_time_seconds=game_time_seconds,
                items_joined=items_joined,
                build_archetype=build_archetype,
                enemy_tank_count=enemy_tank_count,
                enemy_ranged_count=enemy_ranged_count,
                enemy_assassin_dive_count=enemy_assassin_dive_count,
                enemy_healer_count=enemy_healer_count,
                picked_tags_union=picked_tags_union,
                picked_defense_count=picked_defense_count,
            )
            eff_grade = eff_grade_override or aug.grade
            sample_conf = _compute_sample_confidence(aug.popular, aug.tier)
            band = _compute_strength_band(eff_score)
            raw_options.append(
                EvaluatedAugmentOption(
                    rank=0,
                    slot_index=slot_idx,
                    query=query,
                    matched=True,
                    id=aug.id,
                    name=aug.name,
                    rarity=aug.rarity,
                    tier=eff_tier if has_context else aug.tier,
                    grade=eff_grade if has_context else aug.grade,
                    strength_score=eff_score if has_context else aug.strength_score,
                    base_strength_score=round(aug.strength_score, 1),
                    effective_strength_score=eff_score,
                    effective_grade=eff_grade,
                    context_delta=ctx_delta,
                    synergy_delta=syn_delta,
                    build_delta=bld_delta,
                    matchup_delta=mup_delta,
                    timing_delta=tmg_delta,
                    sample_confidence=sample_conf,
                    strength_band=band,
                    factor_tags=factor_tags,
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
                    base_strength_score=50.0,
                    effective_strength_score=50.0,
                    effective_grade="B",
                    sample_confidence="low",
                    strength_band="Average",
                    percentile=45.0,
                    pool_rank=0,
                    pool_total=pool_total,
                    description="Not listed in this champion's live OP.GG sample yet — pick from autocomplete or verify spelling.",
                    refresh_available=can_refresh,
                )
            )

    ranked = sorted(
        raw_options,
        key=lambda o: (
            0 if o.matched else 1,
            o.tier,
            -o.effective_strength_score if has_context else -o.strength_score,
            -o.popular,
            o.slot_index,
        ),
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
            context_summary=context_summary,
            compliance_verified=True,
        )

    best = ranked[0]
    best_tier = best.tier
    best_score = best.effective_strength_score if has_context else best.strength_score

    # Evaluate remaining pool with identical contextual rules
    rarity_step_bonus = 7.0 if (command_line_headliner and refresh_target_rarity != active_rarity) else 0.0
    remaining_scored: list[tuple[AramAugmentInfo, float, int]] = []
    for rem_aug in remaining_pool:
        if has_context:
            r_eff, _, _, _, _, _, r_tier, _, _ = _score_augment_context(
                rem_aug.name,
                rem_aug.description,
                rem_aug.tier,
                rem_aug.strength_score,
                rem_aug.popular,
                has_context=True,
                picked_names_low=picked_names_low,
                picked_tags_list=picked_tags_list,
                player_level=player_level,
                game_time_seconds=game_time_seconds,
                items_joined=items_joined,
                build_archetype=build_archetype,
                enemy_tank_count=enemy_tank_count,
                enemy_ranged_count=enemy_ranged_count,
                enemy_assassin_dive_count=enemy_assassin_dive_count,
                enemy_healer_count=enemy_healer_count,
                picked_tags_union=picked_tags_union,
                picked_defense_count=picked_defense_count,
            )
            remaining_scored.append((rem_aug, r_eff, r_tier))
        else:
            remaining_scored.append((rem_aug, rem_aug.strength_score, rem_aug.tier))

    better_remaining = [
        a
        for a, r_score, r_tier in remaining_scored
        if (r_score + rarity_step_bonus) > (best_score + 1.5)
        or (r_tier < best_tier)
        or (rarity_step_bonus > 0 and r_tier <= 1 and best_tier >= 1)
    ]
    s_plus_remaining = [a for a, _, r_tier in remaining_scored if r_tier == 0]
    s_or_better_remaining = [a for a, _, r_tier in remaining_scored if r_tier <= 1]

    available_refresh_slots = [o.slot_index for o in ranked if o.refresh_available]
    weak_refresh_slots = [o.slot_index for o in ranked[1:] if o.refresh_available]

    single_slot_upgrade_pct = _hypergeom_at_least_one(pool_remaining, len(better_remaining), 1)
    remaining_effective_scores = [min(99.5, r_score + rarity_step_bonus) for _, r_score, _ in remaining_scored]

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
        if len(better_remaining) == 0 and not (command_line_headliner and refresh_target_rarity != active_rarity):
            verdict = "LOCK_IN"
            should_refresh = False
            slots_to_refresh = []
            for opt in ranked:
                opt.slot_action = "LOCK_IN" if opt.rank == 1 else "NO_REFRESH_LEFT"
        else:
            verdict = "REFRESH_ALL"
            should_refresh = True
            slots_to_refresh = [o.slot_index for o in reversed(ranked) if o.refresh_available]
            for opt in ranked:
                if not opt.refresh_available:
                    opt.slot_action = "NO_REFRESH_LEFT"
                elif opt.rank == 1 and len(slots_to_refresh) > 1:
                    opt.slot_action = "KEEP_BACKUP"
                else:
                    opt.slot_action = "REFRESH"

    eval_draws = len(slots_to_refresh) if slots_to_refresh else len(weak_refresh_slots or available_refresh_slots)
    upgrade_prob_pct = _hypergeom_at_least_one(pool_remaining, len(better_remaining), eval_draws) if eval_draws > 0 else 0.0
    top_tier_hit_pct = _hypergeom_at_least_one(pool_remaining, len(s_or_better_remaining), eval_draws) if eval_draws > 0 else 0.0
    s_plus_hit_pct = _hypergeom_at_least_one(pool_remaining, len(s_plus_remaining), eval_draws) if eval_draws > 0 else 0.0
    expected_gain = (
        _expected_best_strength_gain(best_score, remaining_effective_scores, eval_draws)
        if eval_draws > 0
        else 0.0
    )

    for opt in ranked:
        rank_note = f"#{opt.pool_rank}/{opt.pool_total} {opt.rarity.title()}" if opt.pool_rank and opt.rarity != "unknown" else f"OP.GG {opt.grade}"
        ctx_note = f" [{', '.join(opt.factor_tags)}]" if opt.factor_tags and has_context else ""
        if not opt.matched:
            opt.reason = "Unlisted in live OP.GG sample; refresh if you want a proven S+/S synergy."
        elif opt.slot_action == "LOCK_IN":
            opt.reason = f"Top OP.GG pick ({opt.grade} · {opt.strength_band} {opt.effective_strength_score:.0f}/100 · {rank_note}).{ctx_note} Lock this in."
        elif opt.slot_action == "KEEP_BACKUP":
            if verdict == "KEEP_OR_FREE_ROLL":
                opt.reason = f"Strong {opt.grade} fallback ({rank_note}).{ctx_note} Keep safe while free-rolling weaker slot(s) for S+."
            elif verdict == "REFRESH_WEAK_SLOTS":
                opt.reason = f"Solid {opt.grade} safety net ({rank_note}).{ctx_note} Keep safe while refreshing weaker slots first."
            elif verdict == "REFRESH_ALL":
                opt.reason = f"Best of current weak hand ({opt.grade} · {opt.effective_strength_score:.0f}/100).{ctx_note} Refresh weaker slots first, then this if they miss."
            elif verdict == "LOCK_IN":
                if opt.tier <= 1:
                    opt.reason = f"Runner-up {opt.grade} ({rank_note}) — solid alternative, though {best.name} ranks higher."
                else:
                    opt.reason = f"Outranked by Slot {best.slot_index + 1} ({best.name}, {best.grade}) — skip and lock in #1."
            else:
                opt.reason = f"OP.GG {opt.grade} option ({rank_note}).{ctx_note}"
        elif opt.slot_action == "FREE_ROLL":
            opt.reason = f"Weaker than #{1} ({opt.grade} vs {best.grade}). Per-slot refresh is free upside without risking {best.name}."
        elif opt.slot_action == "REFRESH":
            opt.reason = f"Underperforms here ({opt.grade} · {opt.effective_strength_score:.0f}/100 · {rank_note}).{ctx_note} Refresh this slot ({single_slot_upgrade_pct:.0f}% single-roll upgrade)."
        else:
            opt.reason = f"OP.GG {opt.grade} ({rank_note}). Refresh already used on this slot."
        opt.reason = _scrub_compliance_text(opt.reason)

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
                f"{best.name} ranks OP.GG {best.grade} ({best.strength_band}, {best_score:.0f}/100 in {rarity_label}) "
                f"for {champion_name}. No refresh needed."
            )
    elif verdict == "KEEP_OR_FREE_ROLL":
        headline = f"HOLD {best.name} ({best.grade}) · FREE-ROLL {slot_labels}"
        detail = (
            f"{best.name} is a strong OP.GG {best.grade} pick ({best_score:.0f}/100). Keep Slot {best.slot_index + 1} untouched and spend your "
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
            f"Current best is only {best.name} ({best.grade}, {best_score:.0f}/100). {len(better_remaining)}/{pool_remaining} unseen {rarity_label} augments "
            f"rank stronger ({top_tier_hit_pct:.0f}% chance to hit S+/S across {len(slots_to_refresh)} refresh{'es' if len(slots_to_refresh) != 1 else ''}). "
            f"Refresh weakest slots first: {slot_labels}."
        )
    else:
        headline = f"PICK {best.name} ({best.grade}) · NO REFRESHES LEFT"
        detail = (
            f"All slot refreshes are spent. {best.name} ({best.grade}, strength {best_score:.0f}/100) is the highest-value "
            f"choice for {champion_name} out of the {len(ranked)} offered augment{'s' if len(ranked) != 1 else ''}."
        )

    # Human-readable refresh factor breakdown
    refresh_factors: list[str] = [
        f"Best card: {best.name} — {best.strength_band} ({best_score:.0f}/100, {best.grade})"
        + (f" ({best.context_delta:+.0f} context fit)" if has_context and abs(best.context_delta) >= 0.5 else "")
    ]
    if eval_draws > 0 and pool_remaining > 0:
        refresh_factors.append(
            f"Pool odds ({eval_draws} refresh{'es' if eval_draws != 1 else ''}): {upgrade_prob_pct:.0f}% to beat {best.name}, "
            f"{top_tier_hit_pct:.0f}% S+/S hit across {pool_remaining} remaining cards."
        )
    else:
        refresh_factors.append("Zero remaining per-slot refreshes or pool exhausted; lock strongest available option.")
    if context_summary:
        refresh_factors.append("Live factors: " + " · ".join(context_summary))

    # Top chase targets remaining in the refresh pool (contextually sorted when context active)
    remaining_sorted = sorted(
        remaining_scored,
        key=lambda item: (item[2], -item[1], -item[0].popular),
    )
    chase_candidates = [a for a, _, rt in remaining_sorted if rt <= 1] or [a for a, _, _ in remaining_sorted]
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
        context_summary=[_scrub_compliance_text(s) for s in context_summary],
        refresh_factors=[_scrub_compliance_text(f) for f in refresh_factors],
        compliance_verified=True,
    )
