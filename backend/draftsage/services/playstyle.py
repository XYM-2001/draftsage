"""Player Playstyle DNA: 6-axis longitudinal profiling, zero-shot pick transfer & playstyle-shield bans.

Riot Games Compliance guarantees:
- Strictly self-only profiling (never queries or profiles teammates/opponents).
- Excludes Custom (0), Arena (1700/1710), and Brawl (2300) queues from match extraction.
- Zero MMR/ELO estimation, zero alternative ranked ladder, zero augment win-rate text.
- Purely descriptive playstyle tendencies supporting 3-5 diverse draft choices.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from draftsage.compliance.policy import EXCLUDED_QUEUE_IDS
from draftsage.services.ddragon import DataDragonService, _CORE_CHAMPIONS

logger = logging.getLogger(__name__)

_SR_ROLES: frozenset[str] = frozenset({"TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"})
_SR_QUEUES: frozenset[int] = frozenset({400, 420, 430, 440, 480, 490, 700})
ARAM_MAYHEM_QUEUE_IDS: frozenset[int] = frozenset({2400, 3270, 930})
_ARAM_LIKE_QUEUES: frozenset[int] = frozenset({450}) | ARAM_MAYHEM_QUEUE_IDS
_OPGG_SR_TYPES: frozenset[str] = frozenset(
    {"SOLORANKED", "FLEXRANKED", "NORMAL", "SWIFTPLAY", "CLASH", "DRAFT"}
)
_EXCLUDED_OPGG_TYPES: frozenset[str] = frozenset(
    {"CUSTOM", "CUSTOM_GAME", "ARENA", "CHERRY", "BRAWL"}
)
_MATCH_ID_PREFIXES: tuple[str, ...] = (
    "OPGG_", "NA1_", "EUW1_", "EUN1_", "KR_", "JP1_", "BR1_", "LA1_", "LA2_",
    "OC1_", "TR1_", "RU_", "SG2_", "TW2_", "VN2_", "ME1_", "PH2_", "TH2_",
)
_OPGG_QUEUE_MAP: dict[str, int] = {
    "SOLORANKED": 420,
    "RANKED_SOLO_5X5": 420,
    "FLEXRANKED": 440,
    "RANKED_FLEX_SR": 440,
    "ARAM": 450,
    "KIWI": 2400,
    "KIWI_JADE": 2400,
    "ARAM_MAYHEM": 2400,
    "ARAM: MAYHEM": 2400,
    "NORMAL": 400,
    "DRAFT": 400,
    "QUICKPLAY": 490,
    "SWIFTPLAY": 480,
    "CLASH": 700,
}

_FORBIDDEN_AI_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\baugment\b.{0,30}\bwin\s*rate\b", re.I),
    re.compile(r"\b(estimated|calculated|hidden)?\s*(mmr|elo)\b", re.I),
    re.compile(r"\benemy\s+(ult|ultimate|flash|summoner)\s+timer\b", re.I),
    re.compile(r"\bdodge\b", re.I),
)


def _clamp(val: Any, lo: float = -1.0, hi: float = 1.0) -> float:
    if val is None or isinstance(val, bool):
        return 0.0
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(f):
        return 0.0
    return max(lo, min(hi, f))


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _normalize_role(raw_role: Any, queue_id: int = 0) -> str:
    if queue_id in _ARAM_LIKE_QUEUES:
        return "ARAM"
    r = str(raw_role or "").strip().upper()
    if r in {"TOP"}:
        return "TOP"
    if r in {"JUNGLE", "JGL", "JG"}:
        return "JUNGLE"
    if r in {"MIDDLE", "MID"}:
        return "MIDDLE"
    if r in {"BOTTOM", "BOT", "ADC", "MARKSMAN"}:
        return "BOTTOM"
    if r in {"UTILITY", "SUPPORT", "SUP"}:
        return "UTILITY"
    if r == "ARAM":
        return "ARAM"
    return ""


class PlaystyleAxes(BaseModel):
    """Six normalized playstyle axes in [-1.0, +1.0] (0.0 = neutral)."""

    lane: float = 0.0
    scale: float = 0.0
    tf: float = 0.0
    aggro: float = 0.0
    surv: float = 0.0
    macro: float = 0.0

    @field_validator("lane", "scale", "tf", "aggro", "surv", "macro", mode="before")
    @classmethod
    def _clamp_axis(cls, v: Any) -> float:
        return round(_clamp(v, -1.0, 1.0), 4)


class GameLengthBucket(BaseModel):
    """Win-rate & DPM slice for a Summoner's Rift game-duration bucket."""

    games: int = 0
    wins: int = 0
    win_rate: float = 0.0
    avg_dpm: float = 0.0


class WinConditionProfile(BaseModel):
    """Self-only win-vs-loss diagnostic breakdown (how you win lanes & convert leads)."""

    win_games: int = 0
    loss_games: int = 0
    lane_win_method: str = ""
    win_lane_avg: float = 0.0
    loss_lane_avg: float = 0.0
    win_tf_avg: float = 0.0
    loss_tf_avg: float = 0.0
    win_surv_avg: float = 0.0
    loss_surv_avg: float = 0.0
    ahead_lane_games: int = 0
    ahead_lane_win_rate: float | None = None
    behind_lane_games: int = 0
    behind_lane_win_rate: float | None = None
    account_streak: str = ""
    recent_10_win_rate: float | None = None
    momentum_delta: float = 0.0
    primary_win_path: str = ""


class PlayerPlaystyleProfile(BaseModel):
    """Longitudinal descriptive Playstyle DNA computed strictly from the player's own SR matches."""

    archetype: str = ""
    summary: str = ""
    sample_games: int = 0
    confidence: float = 0.0
    axes: PlaystyleAxes = Field(default_factory=PlaystyleAxes)
    by_role: dict[str, PlaystyleAxes] = Field(default_factory=dict)
    by_role_games: dict[str, int] = Field(default_factory=dict)
    duration_curve: dict[str, GameLengthBucket] = Field(
        default_factory=lambda: {
            "early_25": GameLengthBucket(),
            "mid_25_32": GameLengthBucket(),
            "late_32": GameLengthBucket(),
        }
    )
    win_conditions: WinConditionProfile = Field(default_factory=WinConditionProfile)
    highlights: list[str] = Field(default_factory=list)
    preferred_traits: list[str] = Field(default_factory=list)
    ban_vulnerabilities: list[str] = Field(default_factory=list)
    data_fingerprint: str = ""
    ai_refined: bool = False
    ai_model: str = ""
    updated_at: float = 0.0


# Cached read-only lookup of _CORE_CHAMPIONS traits by lowercase name.
_CORE_TRAITS_BY_LOW: dict[str, frozenset[str]] = {
    name.lower(): frozenset(traits) for _, _, name, _, _, traits in _CORE_CHAMPIONS
}

_HEURISTIC_SETS_CACHE: dict[str, set[str]] | None = None


def _get_heuristic_sets() -> dict[str, set[str]]:
    """Lazily import heuristic archetype sets to prevent import cycles."""
    global _HEURISTIC_SETS_CACHE
    if _HEURISTIC_SETS_CACHE is None:
        from draftsage.llm.providers import heuristic as h_mod

        _HEURISTIC_SETS_CACHE = {
            "hook": set(getattr(h_mod, "_HOOK_ENGAGE_SUPPORTS", ())),
            "poke_sup": set(getattr(h_mod, "_POKE_ARTILLERY_SUPPORTS", ())),
            "enchanter": set(getattr(h_mod, "_ENCHANTER_SUSTAIN_SUPPORTS", ())),
            "disengage_sup": set(getattr(h_mod, "_DISENGAGE_WARDEN_SUPPORTS", ())),
            "anti_hook_adc": set(getattr(h_mod, "_ANTI_HOOK_ADCS", ())),
            "immobile_hc": set(getattr(h_mod, "_IMMOBILE_HYPERCARRY_ADCS", ())),
            "allin_short_adc": set(getattr(h_mod, "_ALLIN_SHORT_RANGE_ADCS", ())),
            "allin_bot_adc": set(getattr(h_mod, "_ALLIN_BOT_ADCS", ())),
            "siege_poke_adc": set(getattr(h_mod, "_SIEGE_POKE_ADCS", ())),
            "split_matchers": set(getattr(h_mod, "_SIDELANE_SPLIT_MATCHERS", ())),
            "disengage_tf": set(getattr(h_mod, "_DISENGAGE_TEAMFIGHT_COUNTERS", ())),
            "gank_jgl": set(getattr(h_mod, "_HIGH_PRESSURE_GANK_JUNGLERS", ())),
        }
    return _HEURISTIC_SETS_CACHE


# Curated role-aware 6-axis overrides: (lane, scale, tf, aggro, surv, macro).
# Handles Bot hypercarries vs lane bullies, Support archetypes, Splitpushers, Divers, Mages,
# and critical role splits (Vayne TOP vs BOT, Lucian MID vs BOT, Seraphine BOT vs UTILITY).
_CHAMPION_PLAYSTYLE_OVERRIDES: dict[tuple[str, str], tuple[float, float, float, float, float, float]] = {
    # BOTTOM — Hypercarries / Weak-Lane Scalers
    ("kog'maw", "BOTTOM"): (-0.85, 0.95, 0.90, -0.35, -0.45, -0.30),
    ("jinx", "BOTTOM"): (-0.55, 0.90, 0.95, -0.10, -0.30, -0.35),
    ("smolder", "BOTTOM"): (-0.80, 0.95, 0.80, -0.45, 0.10, -0.25),
    ("twitch", "BOTTOM"): (-0.65, 0.85, 0.85, 0.25, -0.45, -0.35),
    ("vayne", "BOTTOM"): (-0.65, 0.90, 0.20, 0.10, 0.20, -0.40),
    ("zeri", "BOTTOM"): (-0.45, 0.85, 0.85, 0.10, 0.45, -0.30),
    ("aphelios", "BOTTOM"): (-0.45, 0.90, 0.90, -0.20, -0.40, -0.30),
    ("yunara", "BOTTOM"): (-0.50, 0.88, 0.88, -0.15, -0.20, -0.30),
    ("sivir", "BOTTOM"): (-0.15, 0.65, 0.85, -0.30, 0.45, 0.25),
    ("xayah", "BOTTOM"): (-0.10, 0.65, 0.75, 0.05, 0.65, -0.15),
    ("kai'sa", "BOTTOM"): (-0.15, 0.65, 0.55, 0.45, 0.35, -0.35),
    ("nilah", "BOTTOM"): (-0.35, 0.75, 0.70, 0.75, 0.15, -0.30),
    ("tristana", "BOTTOM"): (0.30, 0.55, 0.55, 0.65, 0.45, 0.10),
    ("ezreal", "BOTTOM"): (0.10, 0.25, 0.35, -0.20, 0.75, -0.10),
    ("jhin", "BOTTOM"): (0.30, 0.05, 0.45, -0.25, 0.15, 0.35),
    ("ashe", "BOTTOM"): (0.50, 0.15, 0.60, 0.05, -0.20, 0.55),
    ("miss fortune", "BOTTOM"): (0.55, -0.15, 0.85, 0.25, -0.15, -0.15),
    ("samira", "BOTTOM"): (0.15, 0.10, 0.65, 0.90, -0.10, -0.45),
    # BOTTOM — Lane Bullies & Role Splits
    ("draven", "BOTTOM"): (0.95, -0.85, 0.10, 0.90, -0.25, -0.50),
    ("caitlyn", "BOTTOM"): (0.90, -0.15, 0.40, 0.15, 0.25, 0.15),
    ("lucian", "BOTTOM"): (0.85, -0.60, 0.20, 0.80, 0.25, -0.35),
    ("kalista", "BOTTOM"): (0.90, -0.85, 0.25, 0.85, 0.10, 0.20),
    ("varus", "BOTTOM"): (0.65, 0.05, 0.55, 0.05, -0.35, 0.20),
    ("seraphine", "BOTTOM"): (0.15, 0.65, 0.90, -0.35, 0.25, 0.60),
    ("corki", "BOTTOM"): (0.55, -0.20, 0.45, 0.30, 0.35, -0.10),
    # UTILITY — Hook / Kill / Engage / Poke / Enchanter / Disengage
    ("blitzcrank", "UTILITY"): (0.60, -0.35, 0.10, 0.80, 0.10, 0.80),
    ("nautilus", "UTILITY"): (0.60, -0.25, 0.55, 0.80, 0.10, 0.90),
    ("leona", "UTILITY"): (0.65, -0.35, 0.55, 0.90, 0.10, 0.85),
    ("thresh", "UTILITY"): (0.45, -0.10, 0.45, 0.55, 0.35, 0.90),
    ("pyke", "UTILITY"): (0.75, -0.75, -0.25, 0.90, 0.45, 0.55),
    ("rell", "UTILITY"): (0.35, 0.15, 0.90, 0.80, 0.05, 0.90),
    ("alistar", "UTILITY"): (0.25, 0.10, 0.75, 0.65, 0.45, 0.85),
    ("rakan", "UTILITY"): (0.15, 0.15, 0.80, 0.70, 0.55, 0.85),
    ("lulu", "UTILITY"): (0.15, 0.65, 0.70, -0.45, 0.45, 0.95),
    ("milio", "UTILITY"): (-0.15, 0.80, 0.85, -0.60, 0.65, 0.95),
    ("janna", "UTILITY"): (0.10, 0.45, 0.70, -0.65, 0.75, 0.95),
    ("braum", "UTILITY"): (-0.10, 0.35, 0.75, -0.50, 0.65, 0.90),
    ("renata glasc", "UTILITY"): (0.05, 0.55, 0.85, -0.40, 0.55, 0.95),
    ("sona", "UTILITY"): (-0.55, 0.90, 0.90, -0.55, -0.30, 0.90),
    ("soraka", "UTILITY"): (0.10, 0.70, 0.80, -0.45, -0.15, 0.95),
    ("nami", "UTILITY"): (0.65, -0.15, 0.55, 0.30, 0.10, 0.85),
    ("yuumi", "UTILITY"): (-0.50, 0.85, 0.70, -0.55, 0.75, 0.90),
    ("seraphine", "UTILITY"): (0.05, 0.60, 0.85, -0.30, 0.20, 0.80),
    ("lux", "UTILITY"): (0.70, -0.10, 0.55, 0.20, -0.15, 0.45),
    ("zyra", "UTILITY"): (0.75, -0.15, 0.60, 0.35, -0.25, 0.50),
    ("brand", "UTILITY"): (0.50, 0.20, 0.80, 0.30, -0.35, 0.35),
    ("karma", "UTILITY"): (0.80, -0.25, 0.55, 0.30, 0.25, 0.75),
    ("tahm kench", "UTILITY"): (0.10, 0.30, 0.55, 0.15, 0.70, 0.85),
    ("taric", "UTILITY"): (-0.20, 0.65, 0.90, 0.10, 0.55, 0.90),
    # TOP — Role Splits, Bullies, Splitpushers, Tanks
    ("vayne", "TOP"): (0.65, 0.75, -0.55, 0.35, 0.20, -0.40),
    ("darius", "TOP"): (0.85, -0.45, -0.10, 0.75, 0.10, -0.15),
    ("renekton", "TOP"): (0.80, -0.60, 0.25, 0.80, 0.25, 0.05),
    ("jayce", "TOP"): (0.85, -0.45, -0.15, 0.55, 0.05, -0.15),
    ("fiora", "TOP"): (0.45, 0.60, -0.95, 0.55, 0.35, -0.45),
    ("jax", "TOP"): (-0.10, 0.80, -0.75, 0.45, 0.30, -0.35),
    ("camille", "TOP"): (0.15, 0.55, -0.65, 0.65, 0.35, -0.15),
    ("yorick", "TOP"): (0.10, 0.45, -0.95, 0.10, 0.15, -0.30),
    ("tryndamere", "TOP"): (0.25, 0.35, -0.95, 0.60, 0.45, -0.45),
    ("trundle", "TOP"): (0.35, 0.30, -0.90, 0.45, 0.30, -0.25),
    ("nasus", "TOP"): (-0.75, 0.85, -0.65, -0.35, 0.35, -0.25),
    ("kayle", "TOP"): (-0.85, 0.95, 0.75, -0.45, 0.20, -0.25),
    ("ornn", "TOP"): (-0.15, 0.75, 0.90, 0.15, 0.65, 0.70),
    ("shen", "TOP"): (0.15, 0.15, 0.30, 0.15, 0.55, 0.85),
    ("malphite", "TOP"): (-0.25, 0.50, 0.95, 0.25, 0.60, 0.65),
    ("gragas", "TOP"): (0.10, 0.25, 0.65, 0.10, 0.65, 0.45),
    # JUNGLE — Early Gankers, Divers, Carries, Disengage
    ("elise", "JUNGLE"): (0.75, -0.80, -0.25, 0.90, 0.15, 0.25),
    ("lee sin", "JUNGLE"): (0.70, -0.65, 0.15, 0.85, 0.30, 0.30),
    ("jarvan iv", "JUNGLE"): (0.60, -0.30, 0.70, 0.80, 0.15, 0.55),
    ("nocturne", "JUNGLE"): (0.15, -0.10, -0.25, 0.75, 0.15, 0.20),
    ("vi", "JUNGLE"): (0.45, -0.15, 0.40, 0.80, 0.20, 0.45),
    ("shaco", "JUNGLE"): (0.65, -0.70, -0.55, 0.80, 0.35, 0.10),
    ("karthus", "JUNGLE"): (-0.45, 0.85, 0.90, -0.20, -0.55, -0.20),
    ("master yi", "JUNGLE"): (-0.35, 0.85, -0.15, 0.60, -0.15, -0.55),
    ("poppy", "JUNGLE"): (0.25, 0.05, 0.65, 0.30, 0.65, 0.70),
    # MIDDLE — Mages, Control, Assassins, Role Splits
    ("lucian", "MIDDLE"): (0.80, -0.50, 0.10, 0.75, 0.25, -0.35),
    ("syndra", "MIDDLE"): (0.70, 0.25, 0.60, 0.25, -0.20, 0.05),
    ("leblanc", "MIDDLE"): (0.80, -0.60, -0.45, 0.85, 0.55, -0.15),
    ("orianna", "MIDDLE"): (0.20, 0.65, 0.95, -0.20, 0.15, 0.25),
    ("viktor", "MIDDLE"): (-0.15, 0.80, 0.85, -0.30, 0.10, 0.10),
    ("aurelion sol", "MIDDLE"): (-0.65, 0.95, 0.95, -0.45, 0.15, 0.05),
    ("malzahar", "MIDDLE"): (-0.15, 0.35, 0.55, -0.40, 0.25, 0.50),
    ("anivia", "MIDDLE"): (-0.20, 0.60, 0.80, -0.45, 0.45, 0.35),
    ("galio", "MIDDLE"): (0.15, 0.15, 0.85, 0.40, 0.55, 0.70),
    ("azir", "MIDDLE"): (-0.10, 0.90, 0.90, -0.15, 0.40, 0.10),
    ("twisted fate", "MIDDLE"): (0.05, 0.05, 0.05, 0.15, 0.10, 0.85),
    ("kassadin", "MIDDLE"): (-0.75, 0.95, 0.20, 0.15, 0.40, -0.25),
    ("zed", "MIDDLE"): (0.45, -0.30, -0.55, 0.75, 0.45, -0.30),
    ("katarina", "MIDDLE"): (-0.30, 0.35, 0.55, 0.85, 0.10, -0.40),
    ("vex", "MIDDLE"): (0.25, 0.10, 0.75, 0.45, 0.20, 0.35),
    ("ahri", "MIDDLE"): (0.30, 0.05, 0.35, 0.40, 0.65, 0.25),
    ("hwei", "MIDDLE"): (0.30, 0.45, 0.85, -0.35, 0.10, 0.25),
}


def get_champion_playstyle_vector(
    champion_name: str,
    role: str,
    ddragon: DataDragonService | None = None,
) -> PlaystyleAxes:
    """Return a 6-axis playstyle vector for `(champion_name, role)`.

    Uses curated role-aware overrides first, otherwise derives cleanly from
    `_CORE_CHAMPIONS` traits and `heuristic.py` archetype sets for all 171+ champions.
    """
    info = ddragon.get_by_name(champion_name) if (ddragon is not None and champion_name) else None
    canon_name = info.name if info is not None else str(champion_name or "").strip()
    low = canon_name.lower()
    role_up = _normalize_role(role) or "MIDDLE"

    ov = _CHAMPION_PLAYSTYLE_OVERRIDES.get((low, role_up))
    if ov is not None:
        return PlaystyleAxes(
            lane=ov[0], scale=ov[1], tf=ov[2], aggro=ov[3], surv=ov[4], macro=ov[5]
        )

    traits = frozenset(info.traits) if (info is not None and info.traits) else _CORE_TRAITS_BY_LOW.get(low, frozenset())
    h_sets = _get_heuristic_sets()

    lane = 0.0
    scale = 0.0
    tf = 0.0
    aggro = 0.0
    surv = 0.0
    macro = 0.0

    # Tempo & laning
    if "lane_bully" in traits:
        lane += 0.65
    if "early" in traits:
        lane += 0.35
        scale -= 0.45
        aggro += 0.30
    if "snowball" in traits:
        lane += 0.20
        scale -= 0.40
        aggro += 0.35
    if "scaling" in traits:
        scale += 0.55
        lane -= 0.15
    if "hypercarry" in traits:
        scale += 0.45
        tf += 0.40
        lane -= 0.30
        macro -= 0.20
    if "counter_vulnerable" in traits and "lane_bully" not in traits:
        lane -= 0.20

    # Combat style
    if "teamfight" in traits:
        tf += 0.65
    if "engage" in traits:
        tf += 0.35
        aggro += 0.40
        macro += 0.25
    if "splitpush" in traits:
        tf -= 0.70
        macro -= 0.15
    if "duelist" in traits:
        tf -= 0.35
        aggro += 0.25
    if "pick" in traits:
        tf -= 0.15
        aggro += 0.30
        macro += 0.15
    if "assassin" in traits:
        tf -= 0.35
        aggro += 0.60
        macro -= 0.25
    if "diver" in traits:
        aggro += 0.55
    if "skirmisher" in traits:
        aggro += 0.35
    if "poke" in traits or "artillery" in traits:
        aggro -= 0.30
        tf += 0.20
    if "control_mage" in traits:
        tf += 0.50
        aggro -= 0.20
        macro += 0.15
    if "waveclear" in traits:
        macro += 0.15

    # Survivability & utility/macro
    if "mobility" in traits:
        surv += 0.40
    if "anti_dive" in traits or "anti_assassin" in traits or "anti_cc" in traits:
        surv += 0.35
    if "blind_safe" in traits:
        surv += 0.15
    if "immobile" in traits:
        surv -= 0.40
    if "tank" in traits or "frontline" in traits:
        surv += 0.30
        macro += 0.25
    if "enchanter" in traits:
        macro += 0.85
        aggro -= 0.40
        tf += 0.45
        surv += 0.20
    if "peel" in traits:
        macro += 0.45
        aggro -= 0.25
        surv += 0.25
    if "utility" in traits:
        macro += 0.55
    if "global" in traits:
        macro += 0.45
    if "hard_cc" in traits:
        macro += 0.20
    if "marksman" in traits and "enchanter" not in traits:
        macro -= 0.15
    if "healing" in traits or "shield" in traits or "sustain" in traits:
        macro += 0.15

    # Heuristic archetype sets fallback enrichment
    if low in h_sets["hook"]:
        lane += 0.30
        aggro += 0.40
        macro += 0.50
    if low in h_sets["poke_sup"] and role_up == "UTILITY":
        lane += 0.35
        macro += 0.25
    if low in h_sets["enchanter"] and role_up == "UTILITY":
        macro += 0.30
        scale += 0.25
    if low in h_sets["disengage_sup"] and role_up == "UTILITY":
        surv += 0.35
        aggro -= 0.30
        macro += 0.30
    if low in h_sets["split_matchers"] and role_up == "TOP":
        tf -= 0.25
    if low in h_sets["immobile_hc"] and role_up == "BOTTOM":
        surv -= 0.20
        scale += 0.20
    if low in h_sets["allin_short_adc"] and role_up == "BOTTOM":
        aggro += 0.35
    if low in h_sets["gank_jgl"] and role_up == "JUNGLE":
        aggro += 0.25
        lane += 0.20
    if low in h_sets["disengage_tf"]:
        surv += 0.20
        macro += 0.15

    return PlaystyleAxes(
        lane=lane, scale=scale, tf=tf, aggro=aggro, surv=surv, macro=macro
    )


def extract_riot_match_features(
    match_data: dict[str, Any],
    puuid: str,
    ddragon: DataDragonService,
) -> dict[str, Any] | None:
    """Extract compact Riot Match-V5 playstyle features with zero extra API calls.

    Returns `None` for excluded queues (0, 1700, 1710, 2300), remakes (<300s or
    early surrender), or missing participant.
    """
    if not isinstance(match_data, dict):
        return None
    info = match_data.get("info")
    if not isinstance(info, dict):
        return None
    metadata = match_data.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}

    queue_id = _safe_int(info.get("queueId"), 0)
    if queue_id in EXCLUDED_QUEUE_IDS or (queue_id not in _SR_QUEUES and queue_id not in _ARAM_LIKE_QUEUES):
        return None
    if bool(info.get("gameEndedInEarlySurrender")):
        return None

    dur = _safe_int(info.get("gameDuration"), 0)
    if dur < 300:
        return None

    participants = info.get("participants")
    if not isinstance(participants, list):
        return None

    me: dict[str, Any] | None = None
    for p in participants:
        if isinstance(p, dict) and str(p.get("puuid") or "") == str(puuid):
            me = p
            break
    if me is None or bool(me.get("gameEndedInEarlySurrender")):
        return None

    role = _normalize_role(me.get("teamPosition") or me.get("individualPosition"), queue_id=queue_id)
    dur_min = max(1.0, dur / 60.0)

    cid = _safe_int(me.get("championId"), 0)
    c_info = ddragon.get_by_id(cid) if cid else None
    cname = c_info.name if c_info is not None else str(me.get("championName") or f"Champ {cid}")
    if c_info is None and cname:
        c_info2 = ddragon.get_by_name(cname)
        if c_info2 is not None:
            cid = cid or c_info2.champion_id
            cname = c_info2.name

    kills = _safe_int(me.get("kills"), 0)
    deaths = _safe_int(me.get("deaths"), 0)
    assists = _safe_int(me.get("assists"), 0)
    cs = _safe_int(me.get("totalMinionsKilled"), 0) + _safe_int(me.get("neutralMinionsKilled"), 0)
    gold = _safe_float(me.get("goldEarned"), 0.0)
    dmg = _safe_float(me.get("totalDamageDealtToChampions"), 0.0)
    dmg_taken = _safe_float(me.get("totalDamageTaken"), 0.0)
    turret_dmg = _safe_float(me.get("damageDealtToTurrets"), 0.0)
    obj_dmg = _safe_float(me.get("damageDealtToObjectives"), 0.0)
    cc_time = _safe_float(me.get("timeCCingOthers"), 0.0)
    heal_shield = (
        _safe_float(me.get("totalHealsOnTeammates"), 0.0)
        + _safe_float(me.get("totalDamageShieldedOnTeammates"), 0.0)
    )
    vision_score = _safe_float(me.get("visionScore"), 0.0)

    ch = me.get("challenges")
    ch = ch if isinstance(ch, dict) else {}

    dpm = _safe_float(ch.get("damagePerMinute"), dmg / dur_min if dmg > 0 else 0.0)
    gpm = _safe_float(ch.get("goldPerMinute"), gold / dur_min if gold > 0 else 0.0)
    kp = _safe_float(ch.get("killParticipation"), 0.0)
    if kp == 0.0:
        my_team_id = me.get("teamId")
        if my_team_id is not None:
            team_kills = sum(
                _safe_int(p.get("kills"), 0)
                for p in participants
                if isinstance(p, dict) and p.get("teamId") == my_team_id
            )
            if team_kills > 0:
                kp = min(1.0, (kills + assists) / team_kills)

    dmg_share = _safe_float(ch.get("teamDamagePercentage"), 0.0)
    dmg_taken_share = _safe_float(ch.get("damageTakenOnTeamPercentage"), 0.0)
    if heal_shield == 0.0:
        heal_shield = _safe_float(ch.get("effectiveHealAndShielding"), 0.0)

    takedowns = max(1, kills + assists)
    td_25 = ch.get("takedownsFirst25Minutes")
    if td_25 is not None and (kills + assists) > 0:
        early_td_ratio = max(0.0, min(1.0, _safe_float(td_25, 0.0) / takedowns))
    else:
        early_td_ratio = 0.0

    multikills = _safe_int(
        ch.get("multikills"),
        _safe_int(me.get("doubleKills"), 0)
        + _safe_int(me.get("tripleKills"), 0)
        + _safe_int(me.get("quadraKills"), 0)
        + _safe_int(me.get("pentaKills"), 0),
    )

    opp_cs_diff = 0.0
    opp_gold_diff = 0.0
    opp_dmg_diff = 0.0
    opp_death_diff = 0.0
    my_team_id = me.get("teamId")
    if role in _SR_ROLES and my_team_id is not None:
        for p in participants:
            if not isinstance(p, dict) or p.get("teamId") == my_team_id:
                continue
            p_role = _normalize_role(p.get("teamPosition") or p.get("individualPosition"), queue_id=queue_id)
            if p_role == role:
                opp_cs = _safe_int(p.get("totalMinionsKilled"), 0) + _safe_int(
                    p.get("neutralMinionsKilled"), 0
                )
                opp_gold = _safe_float(p.get("goldEarned"), 0.0)
                opp_dmg = _safe_float(p.get("totalDamageDealtToChampions"), 0.0)
                opp_deaths = _safe_int(p.get("deaths"), 0)
                opp_cs_diff = round(float(cs - opp_cs), 1)
                opp_gold_diff = round(gold - opp_gold, 1)
                opp_dmg_diff = round(dmg - opp_dmg, 1)
                opp_death_diff = round(float(opp_deaths - deaths), 1)
                break

    match_id = str(metadata.get("matchId") or info.get("gameId") or "")
    if not match_id:
        match_id = f"RIOT_{_safe_int(info.get('gameCreation'), 0)}_{cid}"

    stats = {
        "kills": kills,
        "deaths": deaths,
        "assists": assists,
        "cs_per_min": round(cs / dur_min, 2),
        "dpm": round(dpm, 1),
        "gpm": round(gpm, 1),
        "kp": round(max(0.0, min(1.0, kp)), 3),
        "dmg_share": round(max(0.0, min(1.0, dmg_share)), 3),
        "dmg_taken_share": round(max(0.0, min(1.0, dmg_taken_share)), 3),
        "lane_gold_xp_adv": round(_safe_float(ch.get("laningPhaseGoldExpAdvantage"), 0.0), 1),
        "cs_adv_lane": round(_safe_float(ch.get("maxCsAdvantageOnLaneOpponent"), 0.0), 1),
        "cs_at_10": round(
            _safe_float(ch.get("laneMinionsFirst10Minutes"), 0.0)
            + _safe_float(ch.get("jungleCsBefore10Minutes"), 0.0),
            1,
        ),
        "plates": _safe_int(ch.get("turretPlatesTaken"), 0),
        "solo_kills": _safe_int(ch.get("soloKills"), 0),
        "turret_dmg": round(turret_dmg, 1),
        "obj_dmg": round(obj_dmg, 1),
        "cc_time": round(cc_time, 1),
        "heal_shield": round(heal_shield, 1),
        "vision_pm": round(_safe_float(ch.get("visionScorePerMinute"), vision_score / dur_min if vision_score > 0 else 0.0), 2),
        "multikills": multikills,
        "early_takedown_ratio": round(early_td_ratio, 3),
        "opp_cs_diff": opp_cs_diff,
        "opp_gold_diff": opp_gold_diff,
        "opp_dmg_diff": opp_dmg_diff,
        "opp_death_diff": opp_death_diff,
    }
    if dmg_taken > 0 and stats["dmg_taken_share"] == 0.0 and my_team_id is not None:
        team_taken = sum(
            _safe_float(p.get("totalDamageTaken"), 0.0)
            for p in participants
            if isinstance(p, dict) and p.get("teamId") == my_team_id
        )
        if team_taken > 0:
            stats["dmg_taken_share"] = round(min(1.0, dmg_taken / team_taken), 3)

    return {
        "match_id": match_id,
        "source": "riot_api",
        "queue_id": queue_id,
        "game_creation_ms": _safe_int(info.get("gameCreation"), 0),
        "game_duration_s": dur,
        "champion_id": cid,
        "champion_name": cname,
        "role": role,
        "win": bool(me.get("win")),
        "stats": stats,
    }


def _parse_created_at_ms(raw_val: Any) -> int:
    if raw_val is None or isinstance(raw_val, bool):
        return 0
    if isinstance(raw_val, (int, float)):
        val = float(raw_val)
        return int(val * 1000.0) if 0 < val < 1e11 else int(val)
    text = str(raw_val).strip()
    if not text:
        return 0
    try:
        iso = text.replace("Z", "+00:00")
        return int(datetime.fromisoformat(iso).timestamp() * 1000.0)
    except Exception:
        return 0


def _summarize_opgg_timeline(timeline: Any) -> tuple[float, float, float]:
    """Bucket minute-by-minute OP.GG `op_score_timeline` into (early, mid, late) averages."""
    if not isinstance(timeline, list) or not timeline:
        return (0.0, 0.0, 0.0)
    early_s: list[float] = []
    mid_s: list[float] = []
    late_s: list[float] = []
    for pt in timeline:
        if not isinstance(pt, dict):
            continue
        sec = _safe_float(pt.get("second"), -1.0)
        sc = _safe_float(pt.get("score"), -1.0)
        if sec < 0 or sc < 0:
            continue
        if sec <= 600:
            early_s.append(sc)
        elif sec <= 1500:
            mid_s.append(sc)
        else:
            late_s.append(sc)
    e_avg = sum(early_s) / len(early_s) if early_s else 0.0
    m_avg = sum(mid_s) / len(mid_s) if mid_s else 0.0
    l_avg = sum(late_s) / len(late_s) if late_s else 0.0
    return (round(e_avg, 2), round(m_avg, 2), round(l_avg, 2))


def extract_opgg_match_features(
    match_row: dict[str, Any],
    ddragon: DataDragonService,
) -> dict[str, Any] | None:
    """Extract compact match features from an OP.GG MCP `lol_list_summoner_matches` row.

    Excludes CUSTOM/CUSTOM_GAME/ARENA/CHERRY/BRAWL and remakes (<300s). Safely handles
    nested or flat OP.GG field shapes and missing keys.
    """
    if not isinstance(match_row, dict):
        return None
    game_type = str(match_row.get("game_type") or match_row.get("queue_type") or "").strip().upper()
    if game_type in _EXCLUDED_OPGG_TYPES:
        return None
    raw_qid = _safe_int(match_row.get("queue_id"), -1)
    if game_type in _OPGG_QUEUE_MAP:
        queue_id = _OPGG_QUEUE_MAP[game_type]
    elif game_type in _OPGG_SR_TYPES:
        queue_id = raw_qid if raw_qid in _SR_QUEUES else 400
    elif not game_type and raw_qid in (_SR_QUEUES | _ARAM_LIKE_QUEUES):
        queue_id = 2400 if raw_qid in ARAM_MAYHEM_QUEUE_IDS else raw_qid
    else:
        return None
    if queue_id in EXCLUDED_QUEUE_IDS:
        return None

    dur = _safe_int(
        match_row.get("game_length_second") or match_row.get("game_duration") or match_row.get("duration"),
        0,
    )
    if dur < 300:
        return None

    dur_min = max(1.0, dur / 60.0)
    # Support both live nested `game_history[]` rows (`participants[]` + `teams[]`) and flat rows
    p_entry: dict[str, Any] = {}
    participants = match_row.get("participants")
    if isinstance(participants, list) and participants:
        valid_ps = [p for p in participants if isinstance(p, dict)]
        if valid_ps:
            p_entry = next(
                (p for p in valid_ps if p.get("is_self") or p.get("is_focus") or p.get("is_me")),
                valid_ps[0],
            )

    p_stats: dict[str, Any] = {}
    if isinstance(p_entry.get("stats"), dict):
        p_stats = p_entry["stats"]
    elif isinstance(match_row.get("stats"), dict):
        p_stats = match_row["stats"]
    elif isinstance(match_row.get("my_data"), dict):
        p_stats = match_row["my_data"]

    team_game_stat: dict[str, Any] = {}
    if isinstance(match_row.get("game_stat"), dict):
        team_game_stat = match_row["game_stat"]
    elif p_entry and isinstance(match_row.get("teams"), list):
        my_tk = p_entry.get("team_key")
        for tm in match_row["teams"]:
            if isinstance(tm, dict) and my_tk is not None and tm.get("key") == my_tk:
                if isinstance(tm.get("game_stat"), dict):
                    team_game_stat = tm["game_stat"]
                break

    def _pick(*keys: str, default: Any = 0) -> Any:
        for k in keys:
            if k in p_stats and p_stats[k] is not None:
                return p_stats[k]
            if k in p_entry and p_entry[k] is not None:
                return p_entry[k]
            if k in match_row and match_row[k] is not None:
                return match_row[k]
        return default

    cid = _safe_int(_pick("champion_id", "champ_id", default=0), 0)
    raw_cname = str(_pick("champion_name", "champion", default="") or "").strip()
    c_info = ddragon.get_by_id(cid) if cid else None
    if c_info is None and raw_cname:
        c_info = ddragon.get_by_name(raw_cname)
    cname = c_info.name if c_info is not None else (raw_cname or f"Champ {cid}")
    if c_info is not None and not cid:
        cid = c_info.champion_id

    role = _normalize_role(_pick("position", "role", default=""), queue_id=queue_id)
    raw_win = _pick("is_win", "win", "result", default=None)
    if raw_win is None and "is_win" in team_game_stat:
        raw_win = team_game_stat.get("is_win")
    if isinstance(raw_win, str):
        win = raw_win.strip().upper() in {"WIN", "TRUE", "1", "VICTORY"}
    else:
        win = bool(raw_win)

    kills = _safe_int(_pick("kill", "kills", default=0), 0)
    deaths = _safe_int(_pick("death", "deaths", default=0), 0)
    assists = _safe_int(_pick("assist", "assists", default=0), 0)
    cs = _safe_int(_pick("minion_kill", "cs", default=0), 0) + _safe_int(
        _pick("neutral_minion_kill", default=0), 0
    )
    gold = _safe_float(_pick("gold_earned", "gold", default=0.0), 0.0)
    dmg = _safe_float(_pick("total_damage_dealt_to_champions", "damage_to_champion", "damage", default=0.0), 0.0)
    dmg_taken = _safe_float(_pick("total_damage_taken", "damage_taken", default=0.0), 0.0)
    # OP.GG per-match `total_heal` includes self-healing rather than ally heal/shield; leave 0.0.
    heal_shield = 0.0
    cc_time = _safe_float(_pick("time_ccing_others", "cc_time", default=0.0), 0.0)
    wards = _safe_float(_pick("ward_place", "wards_placed", default=0.0), 0.0)
    ctrl_wards = _safe_float(_pick("vision_wards_bought_in_game", "vision_ward", default=0.0), 0.0)
    multikill_max = _safe_int(_pick("largest_multi_kill", "multikills", default=0), 0)
    multikills = max(0, multikill_max - 1) if multikill_max >= 2 else _safe_int(match_row.get("multikills"), 0)

    # Team kill participation from game_stat / teams[].game_stat if present
    kp = _safe_float(_pick("kill_participation", "kp", default=0.0), 0.0)
    if kp > 1.0:
        kp = kp / 100.0
    if kp == 0.0 and team_game_stat:
        team_kills = _safe_int(team_game_stat.get("champion_kill"), 0)
        if team_kills > 0:
            kp = min(1.0, (kills + assists) / team_kills)

    dmg_share = _safe_float(_pick("damage_participation", "dmg_share", default=0.0), 0.0)
    if dmg_share > 1.0:
        dmg_share = dmg_share / 100.0
    dmg_taken_share = _safe_float(_pick("damage_distribution", "dmg_taken_share", default=0.0), 0.0)
    if dmg_taken_share > 1.0:
        dmg_taken_share = dmg_taken_share / 100.0

    # Minute-by-minute OP.GG timeline
    e_sc, m_sc, l_sc = _summarize_opgg_timeline(_pick("op_score_timeline", default=None))
    tl_analysis = _pick("op_score_timeline_analysis", default=None)
    tl_analysis = tl_analysis if isinstance(tl_analysis, dict) else {}
    tl_left = str(tl_analysis.get("left") or "").strip().upper()
    tl_right = str(tl_analysis.get("right") or "").strip().upper()
    tl_last = str(tl_analysis.get("last") or "").strip().upper()

    raw_id = str(match_row.get("game_id") or match_row.get("match_id") or match_row.get("id") or "").strip()
    if raw_id and not raw_id.startswith(_MATCH_ID_PREFIXES):
        match_id = f"OPGG_{raw_id}"
    elif raw_id:
        match_id = raw_id
    else:
        match_id = f"OPGG_{_parse_created_at_ms(match_row.get('created_at'))}_{cid}"

    vision_score_est = _safe_float(_pick("vision_score", default=0.0), 0.0)
    if vision_score_est == 0.0 and (wards > 0 or ctrl_wards > 0):
        vision_score_est = wards * 1.15 + ctrl_wards * 2.5

    stats = {
        "kills": kills,
        "deaths": deaths,
        "assists": assists,
        "cs_per_min": round(cs / dur_min, 2),
        "dpm": round(dmg / dur_min, 1) if dmg > 0 else 0.0,
        "gpm": round(gold / dur_min, 1) if gold > 0 else 0.0,
        "kp": round(max(0.0, min(1.0, kp)), 3),
        "dmg_share": round(max(0.0, min(1.0, dmg_share)), 3),
        "dmg_taken_share": round(max(0.0, min(1.0, dmg_taken_share)), 3),
        "lane_gold_xp_adv": 0.0,
        "cs_adv_lane": 0.0,
        "cs_at_10": 0.0,
        "plates": 0,
        "solo_kills": 0,
        "turret_dmg": round(_safe_float(_pick("damage_to_turret", "turret_dmg", default=0.0), 0.0), 1),
        "obj_dmg": round(_safe_float(_pick("damage_to_objective", "obj_dmg", default=0.0), 0.0), 1),
        "cc_time": round(cc_time, 1),
        "heal_shield": round(heal_shield, 1),
        "vision_pm": round(vision_score_est / dur_min, 2) if vision_score_est > 0 else 0.0,
        "multikills": multikills,
        "early_takedown_ratio": 0.0,
        "opp_cs_diff": 0.0,
        "opp_gold_diff": 0.0,
        "opp_dmg_diff": 0.0,
        "opp_death_diff": 0.0,
        "timeline_early_score": e_sc,
        "timeline_mid_score": m_sc,
        "timeline_late_score": l_sc,
        "timeline_left_slope": tl_left,
        "timeline_right_slope": tl_right,
        "timeline_last": tl_last,
    }
    if dmg_taken > 0 and stats["dmg_taken_share"] == 0.0:
        # Leave 0.0 unless team total available
        pass

    return {
        "match_id": match_id,
        "source": "opgg_mcp",
        "queue_id": queue_id,
        "game_creation_ms": _parse_created_at_ms(match_row.get("created_at")),
        "game_duration_s": dur,
        "champion_id": cid,
        "champion_name": cname,
        "role": role,
        "win": win,
        "stats": stats,
    }


def _extract_match_axes_signals(
    stats: dict[str, Any],
    role: str,
    dur_s: int,
) -> dict[str, list[float]]:
    """Convert one SR match's stats dict into role-aware normalized [-1, +1] axis observations."""
    dur_min = max(5.0, dur_s / 60.0)
    is_sup = role == "UTILITY"
    obs: dict[str, list[float]] = {
        "lane": [], "scale": [], "tf": [], "aggro": [], "surv": [], "macro": []
    }

    # Lane dominance (role-aware: Support avoids CS/DMG!)
    l_gx = _safe_float(stats.get("lane_gold_xp_adv"), 0.0)
    if l_gx != 0.0:
        obs["lane"].append(_clamp(l_gx / 1800.0))
    cs_adv = _safe_float(stats.get("cs_adv_lane"), 0.0)
    if cs_adv != 0.0 and not is_sup:
        obs["lane"].append(_clamp(cs_adv / 24.0))
    cs10 = _safe_float(stats.get("cs_at_10"), 0.0)
    if cs10 > 0 and role in {"TOP", "MIDDLE", "BOTTOM"}:
        obs["lane"].append(_clamp((cs10 - 68.0) / 18.0))
    if not is_sup:
        plates = _safe_float(stats.get("plates"), 0.0)
        if plates > 0:
            obs["lane"].append(_clamp((plates - 0.8) / 2.0))
    tl_early = _safe_float(stats.get("timeline_early_score"), 0.0)
    if tl_early > 0:
        obs["lane"].append(_clamp((tl_early - 5.0) / 2.2))
    lane_score_100 = _safe_float(stats.get("lane_score"), 0.0)
    if lane_score_100 > 0:
        obs["lane"].append(_clamp((lane_score_100 - 50.0) / 14.0))
    # End-of-game opponent diffs conflate late teamfights with early laning; use only
    # as a dampened fallback when no true early-lane signal is available.
    if not obs["lane"]:
        opp_gold = _safe_float(stats.get("opp_gold_diff"), 0.0)
        if opp_gold != 0.0 and not is_sup:
            obs["lane"].append(_clamp(opp_gold / 2400.0) * 0.5)
        opp_death = _safe_float(stats.get("opp_death_diff"), 0.0)
        if opp_death != 0.0:
            obs["lane"].append(_clamp(opp_death / 4.5) * 0.5)
        opp_cs = _safe_float(stats.get("opp_cs_diff"), 0.0)
        if opp_cs != 0.0 and not is_sup:
            obs["lane"].append(_clamp(opp_cs / 40.0) * 0.5)

    # Scale (game-length slope / early-vs-late output)
    early_td = _safe_float(stats.get("early_takedown_ratio"), 0.0)
    if early_td > 0:
        obs["scale"].append(_clamp((0.62 - early_td) / 0.25))
    tl_late = _safe_float(stats.get("timeline_late_score"), 0.0)
    if tl_early > 0 and tl_late > 0:
        obs["scale"].append(_clamp((tl_late - tl_early) / 2.2))
    tl_left = str(stats.get("timeline_left_slope") or "").upper()
    tl_right = str(stats.get("timeline_right_slope") or "").upper()
    if tl_left == "UP" and tl_right == "UP":
        obs["scale"].append(0.55)
    elif tl_left == "DOWN" and tl_right == "DOWN":
        obs["scale"].append(-0.55)
    elif tl_right == "UP":
        obs["scale"].append(0.35)
    elif tl_right == "DOWN":
        obs["scale"].append(-0.35)

    # Teamfight vs Split/Pick
    kp = _safe_float(stats.get("kp"), 0.0)
    if kp > 0:
        base_kp = 0.58 if is_sup else 0.48
        obs["tf"].append(_clamp((kp - base_kp) / 0.18))
    dmg_share = _safe_float(stats.get("dmg_share"), 0.0)
    if dmg_share > 0 and not is_sup:
        obs["tf"].append(_clamp((dmg_share - 0.21) / 0.08))
    mk = _safe_float(stats.get("multikills"), 0.0)
    if mk > 0 and not is_sup:
        obs["tf"].append(_clamp((mk - 0.35) / 1.1))
    solo_kills = _safe_float(stats.get("solo_kills"), 0.0)
    if solo_kills >= 2 and not is_sup:
        obs["tf"].append(_clamp(-0.25 * (solo_kills - 1)))
    turret_dmg = _safe_float(stats.get("turret_dmg"), 0.0)
    if turret_dmg / dur_min > 240.0 and kp > 0 and kp < 0.42 and not is_sup:
        obs["tf"].append(-0.55)

    # Aggression / Skirmish
    kills = _safe_float(stats.get("kills"), 0.0)
    assists = _safe_float(stats.get("assists"), 0.0)
    deaths = _safe_float(stats.get("deaths"), 0.0)
    td_pm = (kills + 0.55 * assists) / dur_min
    if kills + assists > 0:
        base_td_pm = 0.28 if is_sup else 0.34
        obs["aggro"].append(_clamp((td_pm - base_td_pm) / 0.18))
    if solo_kills > 0 and not is_sup:
        obs["aggro"].append(_clamp((solo_kills - 0.3) / 1.2))
    if early_td > 0:
        obs["aggro"].append(_clamp((early_td - 0.60) / 0.25))

    # Survivability (low deaths -> positive!)
    if kills + deaths + assists > 0:
        base_dpm = 0.20 if not is_sup else 0.21
        obs["surv"].append(_clamp((base_dpm - (deaths / dur_min)) / 0.11))

    # Macro / Utility / Objective enabler
    vis_pm = _safe_float(stats.get("vision_pm"), 0.0)
    if vis_pm > 0:
        base_vis = 2.0 if is_sup else (1.05 if role == "JUNGLE" else 0.78)
        obs["macro"].append(_clamp((vis_pm - base_vis) / (0.85 if is_sup else 0.45)))
    cc_pm = _safe_float(stats.get("cc_time"), 0.0) / dur_min
    if cc_pm > 0:
        obs["macro"].append(_clamp((cc_pm - (1.2 if is_sup else 0.7)) / 1.1))
    hs_pm = _safe_float(stats.get("heal_shield"), 0.0) / dur_min
    if hs_pm > 0:
        obs["macro"].append(_clamp((hs_pm - (180.0 if is_sup else 40.0)) / 220.0))
    if kills + assists > 0:
        assist_ratio = assists / (kills + assists)
        base_ar = 0.78 if is_sup else 0.46
        obs["macro"].append(_clamp((assist_ratio - base_ar) / 0.24))
    obj_pm = _safe_float(stats.get("obj_dmg"), 0.0) / dur_min
    if obj_pm > 0 and role in {"JUNGLE", "TOP", "BOTTOM"}:
        base_obj = 650.0 if role == "JUNGLE" else 220.0
        obs["macro"].append(_clamp((obj_pm - base_obj) / (380.0 if role == "JUNGLE" else 220.0)))

    return obs


def _axes_from_season_row(
    row: dict[str, Any],
    ddragon: DataDragonService | None = None,
) -> tuple[str, str, int, int, int, dict[str, float], float]:
    """Normalize one OP.GG `ranked_most_champions.my_champion_stats[]` row (season sums -> per-game)."""
    play = max(0, _safe_int(row.get("play"), 0))
    wins = max(0, _safe_int(row.get("win"), 0))
    game_sec = _safe_int(row.get("game_second") or row.get("game_length_second"), play * 1800)
    cname = str(row.get("champion_name") or "").strip()
    if not cname and ddragon is not None:
        cid = _safe_int(row.get("id") or row.get("champion_id"), 0)
        if cid > 0:
            c_info = ddragon.get_by_id(cid)
            if c_info is not None:
                cname = c_info.name
    role = _normalize_role(row.get("position") or row.get("role") or "")
    if play <= 0:
        return (cname, role, 0, 0, 0, {}, 0.0)

    basic = row.get("basic") if isinstance(row.get("basic"), dict) else row
    ext = row.get("extend") if isinstance(row.get("extend"), dict) else {}
    avg_dur_s = max(600.0, game_sec / play) if game_sec > 0 else 1800.0

    kp = _safe_float(basic.get("kill_participation"), 0.0) / play
    if kp > 1.0:
        kp = kp / 100.0
    dmg_share = _safe_float(basic.get("damage_participation"), 0.0) / play
    if dmg_share > 1.0:
        dmg_share = dmg_share / 100.0
    dmg_taken_share = _safe_float(basic.get("damage_distribution"), 0.0) / play
    if dmg_taken_share > 1.0:
        dmg_taken_share = dmg_taken_share / 100.0
    ls_cnt = max(0, _safe_int(basic.get("lane_score_count"), 0))
    lane_score_100 = (_safe_float(basic.get("lane_score"), 0.0) / ls_cnt) if ls_cnt > 0 else 0.0

    mk_sum = (
        _safe_float(basic.get("double_kill"), 0.0)
        + _safe_float(basic.get("triple_kill"), 0.0)
        + _safe_float(basic.get("quadra_kill"), 0.0)
        + _safe_float(basic.get("penta_kill"), 0.0)
    )
    stats_avg = {
        "kills": _safe_float(basic.get("kill"), 0.0) / play,
        "deaths": _safe_float(basic.get("death"), 0.0) / play,
        "assists": _safe_float(basic.get("assist"), 0.0) / play,
        "kp": kp,
        "dmg_share": dmg_share,
        "dmg_taken_share": dmg_taken_share,
        "lane_score": lane_score_100,
        "cs_at_10": (
            _safe_float(ext.get("lane_cs_10_minute"), 0.0)
            + _safe_float(ext.get("jungle_cs_10_minute"), 0.0)
        )
        / play,
        "solo_kills": _safe_float(ext.get("solo_kill") or ext.get("make_solo_kill"), 0.0) / play,
        "turret_dmg": _safe_float(ext.get("damage_to_turret"), 0.0) / play,
        "obj_dmg": _safe_float(ext.get("damage_to_objective"), 0.0) / play,
        "cc_time": _safe_float(ext.get("cc") or ext.get("cc_score"), 0.0) / play,
        "heal_shield": (
            _safe_float(ext.get("heal_to_team"), 0.0)
            + _safe_float(ext.get("shield_to_team"), 0.0)
        )
        / play,
        "vision_pm": (_safe_float(basic.get("vision_score"), 0.0) / play) / (avg_dur_s / 60.0),
        "multikills": mk_sum / play,
    }
    return (cname, role, play, wins, int(avg_dur_s), stats_avg, (wins / play) * 100.0)


def _derive_descriptors(
    axes: PlaystyleAxes,
    duration_curve: dict[str, GameLengthBucket],
    role_counts: dict[str, int],
    win_conditions: WinConditionProfile | None = None,
) -> tuple[str, str, list[str], list[str], list[str]]:
    """Build deterministic archetype (<=28 chars), summary (<=16 words), <=3 highlights, traits, vulns."""
    # Archetype
    if axes.lane <= -0.25 and axes.scale >= 0.25 and axes.tf >= 0.20:
        archetype = "Scaling Teamfighter"
    elif axes.lane <= -0.25 and axes.scale >= 0.25:
        archetype = "Patient Late Scaler"
    elif axes.lane >= 0.30 and (axes.scale <= -0.15 or axes.aggro >= 0.30):
        archetype = "Lane-Dominant Snowballer"
    elif axes.tf <= -0.30:
        archetype = "Sidelane Duelist"
    elif axes.macro >= 0.40 and axes.tf >= 0.15:
        archetype = "Playmaking Enabler"
    elif axes.aggro >= 0.35 and axes.tf >= 0.15:
        archetype = "Proactive Teamfighter"
    elif axes.aggro >= 0.35:
        archetype = "Aggressive Skirmisher"
    elif axes.surv >= 0.35 and axes.tf >= 0.15:
        archetype = "Disciplined Carry"
    elif axes.tf >= 0.30:
        archetype = "Teamfight Specialist"
    elif axes.scale >= 0.25:
        archetype = "Late-Game Scaler"
    elif axes.lane >= 0.25:
        archetype = "Early Lane Pressurer"
    else:
        archetype = "Balanced Flex"

    # Descriptive summary (<=16 words, strictly zero MMR/ELO/augment WR phrasing)
    phrases: list[str] = []
    if axes.lane <= -0.25:
        phrases.append("Plays safe early")
    elif axes.lane >= 0.25:
        phrases.append("Pressures early lanes")
    if axes.scale >= 0.25:
        phrases.append("peaks in late-game fights")
    elif axes.scale <= -0.25:
        phrases.append("closes games early")
    if axes.tf >= 0.25 and "fights" not in " ".join(phrases):
        phrases.append("thrives in 5v5 teamfights")
    elif axes.tf <= -0.25:
        phrases.append("creates sidelane pressure")
    if axes.macro >= 0.35 and len(phrases) < 2:
        phrases.append("enables teammates with vision and CC")
    if axes.surv <= -0.30 and len(phrases) < 2:
        phrases.append("benefits from extra safety and peel")
    if not phrases:
        summary = "Consistent all-around Summoner's Rift tendencies across draft phases."
    else:
        summary = ", ".join(phrases[:2]) + "."
        summary = summary[0].upper() + summary[1:]
    # Enforce <= 16 words
    words = summary.split()
    if len(words) > 16:
        summary = " ".join(words[:16]).rstrip(",;") + "."

    # Highlights (<=3 concise pills)
    highlights: list[str] = []
    late_b = duration_curve.get("late_32")
    early_b = duration_curve.get("early_25")
    if late_b and late_b.games >= 3 and (axes.scale >= 0.15 or late_b.win_rate >= 55.0):
        highlights.append(f"32m+ {round(late_b.win_rate)}% WR")
    elif early_b and early_b.games >= 3 and (axes.scale <= -0.15 or early_b.win_rate >= 55.0):
        highlights.append(f"<25m {round(early_b.win_rate)}% WR")

    if win_conditions is not None:
        if (
            win_conditions.ahead_lane_games >= 4
            and win_conditions.ahead_lane_win_rate is not None
            and win_conditions.ahead_lane_win_rate >= 68.0
            and len(highlights) < 2
        ):
            highlights.append(f"{round(win_conditions.ahead_lane_win_rate)}% WR ahead")
        elif (
            win_conditions.behind_lane_games >= 4
            and win_conditions.behind_lane_win_rate is not None
            and win_conditions.behind_lane_win_rate >= 55.0
            and len(highlights) < 2
        ):
            highlights.append(f"{round(win_conditions.behind_lane_win_rate)}% comeback")

    axis_labels = [
        ("tf", "Teamfight" if axes.tf >= 0 else "Split/Pick", abs(axes.tf)),
        ("scale", "Scaling" if axes.scale >= 0 else "Early", abs(axes.scale)),
        ("lane", "Lane", abs(axes.lane)),
        ("aggro", "Aggro" if axes.aggro >= 0 else "Tempo", abs(axes.aggro)),
        ("surv", "Safety" if axes.surv >= 0 else "Risk", abs(axes.surv)),
        ("macro", "Utility", abs(axes.macro)),
    ]
    axis_labels.sort(key=lambda x: x[2], reverse=True)
    for key, label, _ in axis_labels:
        if len(highlights) >= 3:
            break
        val_100 = int(round((getattr(axes, key) + 1.0) * 50.0))
        pill = f"{label} {val_100}"
        if pill not in highlights:
            highlights.append(pill)

    # Preferred traits
    pref_traits: list[str] = []
    if axes.scale >= 0.25:
        pref_traits.append("scaling")
    if axes.scale >= 0.45 and axes.tf >= 0.25:
        pref_traits.append("hypercarry")
    if axes.tf >= 0.25:
        pref_traits.append("teamfight")
    elif axes.tf <= -0.25:
        pref_traits.append("splitpush")
    if axes.lane >= 0.25:
        pref_traits.append("lane_bully")
    elif axes.lane <= -0.25:
        pref_traits.append("waveclear")
    if axes.aggro >= 0.30:
        pref_traits.append("engage" if axes.macro >= 0.1 else "diver")
    if axes.surv <= -0.30:
        pref_traits.append("mobility")
    if axes.macro >= 0.35:
        pref_traits.append("peel")

    # Ban vulnerabilities
    main_role = max(role_counts.items(), key=lambda kv: kv[1])[0] if role_counts else ""
    vulns: list[str] = []
    if (axes.lane <= -0.30 and axes.scale >= 0.25) or axes.lane <= -0.45:
        vulns.append("early bullies")
        if main_role == "BOTTOM":
            vulns.append("hook sups")
        elif main_role in {"TOP", "MIDDLE"}:
            vulns.append("early gankers")
    if axes.lane >= 0.35 and (axes.scale <= -0.20 or axes.aggro >= 0.35):
        vulns.append("neutralizers")
        vulns.append("outscalers")
    if (axes.tf >= 0.35 and axes.scale >= 0.25) or axes.surv <= -0.35:
        vulns.append("dive assassins")
    if axes.tf <= -0.35:
        vulns.append("global duelists")
    if axes.aggro >= 0.45 and axes.tf >= 0.0:
        vulns.append("disengage walls")
    vulns = list(dict.fromkeys(vulns))[:3]

    return (archetype[:28], summary, highlights[:3], pref_traits[:5], vulns)


def _compute_fingerprint(sr_matches: list[dict[str, Any]], season_stats: list[dict[str, Any]]) -> str:
    tokens = sorted(
        f"{m.get('match_id','')}:{int(bool(m.get('win')))}:{m.get('game_duration_s',0)}:{m.get('champion_name','')}:{m.get('role','')}"
        for m in sr_matches
    )
    if len(sr_matches) < 10 and season_stats:
        tokens.extend(
            sorted(
                f"S:{r.get('champion_name') or r.get('id','')}:{r.get('play',0)}:{r.get('win',0)}"
                for r in season_stats
                if isinstance(r, dict)
            )
        )
    digest = hashlib.sha256("|".join(tokens).encode("utf-8")).hexdigest()[:24]
    return digest


def _weighted_avg(pairs: list[tuple[float, float]]) -> float:
    w_sum = sum(w for _, w in pairs)
    if w_sum <= 0.0:
        return 0.0
    return sum(v * w for v, w in pairs) / w_sum


def compute_playstyle_profile(
    stored_matches: list[dict[str, Any]],
    season_stats: list[dict[str, Any]] | None = None,
    recent_champions: list[Any] | None = None,
    masteries: list[Any] | None = None,
    ddragon: DataDragonService | None = None,
    is_demo: bool = False,
) -> PlayerPlaystyleProfile:
    """Compute longitudinal Playstyle DNA strictly from Summoner's Rift matches (or season stats)."""
    if is_demo:
        return PlayerPlaystyleProfile(confidence=0.0, updated_at=time.time())

    season_list = list(season_stats or [])
    raw_sr_matches: list[dict[str, Any]] = []
    for m in stored_matches or []:
        if not isinstance(m, dict):
            continue
        qid = _safe_int(m.get("queue_id"), -1)
        if qid in EXCLUDED_QUEUE_IDS or qid not in _SR_QUEUES:
            continue
        dur = _safe_int(m.get("game_duration_s"), 0)
        if dur < 300:
            continue
        role = _normalize_role(m.get("role"), queue_id=qid)
        if role not in _SR_ROLES:
            continue
        raw_sr_matches.append({**m, "role": role, "queue_id": qid, "game_duration_s": dur})

    # Defensive cross-source dedup: prefer riot_api over opgg_mcp on same
    # (champion_id, |ts diff| <= 120_000ms, |dur diff| <= 10s).
    riot_fp_by_champ: dict[int, list[tuple[int, int]]] = {}
    sr_matches: list[dict[str, Any]] = []
    for m in raw_sr_matches:
        src = str(m.get("source") or "")
        if src == "opgg_mcp":
            continue
        sr_matches.append(m)
        if src == "riot_api":
            cid = _safe_int(m.get("champion_id"), 0)
            ts_ms = _safe_int(m.get("game_creation_ms"), 0)
            dur_s = _safe_int(m.get("game_duration_s"), 0)
            if cid > 0 and ts_ms > 0 and dur_s > 0:
                riot_fp_by_champ.setdefault(cid, []).append((ts_ms, dur_s))
    for m in raw_sr_matches:
        if str(m.get("source") or "") != "opgg_mcp":
            continue
        cid = _safe_int(m.get("champion_id"), 0)
        ts_ms = _safe_int(m.get("game_creation_ms"), 0)
        dur_s = _safe_int(m.get("game_duration_s"), 0)
        if cid > 0 and ts_ms > 0 and dur_s > 0 and any(
            abs(ts_ms - r_ts) <= 120_000 and abs(dur_s - r_dur) <= 10
            for r_ts, r_dur in riot_fp_by_champ.get(cid, ())
        ):
            continue
        sr_matches.append(m)

    # Order newest first by game_creation_ms
    sr_matches.sort(key=lambda x: _safe_int(x.get("game_creation_ms"), 0), reverse=True)
    fingerprint = _compute_fingerprint(sr_matches, season_list)

    duration_curve: dict[str, GameLengthBucket] = {
        "early_25": GameLengthBucket(),
        "mid_25_32": GameLengthBucket(),
        "late_32": GameLengthBucket(),
    }
    bucket_dpm_sums: dict[str, float] = {"early_25": 0.0, "mid_25_32": 0.0, "late_32": 0.0}

    axis_names = ("lane", "scale", "tf", "aggro", "surv", "macro")
    stat_obs: dict[str, list[tuple[float, float]]] = {k: [] for k in axis_names}
    pool_obs: dict[str, list[tuple[float, float]]] = {k: [] for k in axis_names}
    role_stat_obs: dict[str, dict[str, list[tuple[float, float]]]] = {}
    role_pool_obs: dict[str, dict[str, list[tuple[float, float]]]] = {}
    by_role_games: dict[str, int] = {}

    win_games = 0
    loss_games = 0
    win_obs: dict[str, list[float]] = {k: [] for k in ("lane", "tf", "surv", "aggro", "macro")}
    loss_obs: dict[str, list[float]] = {k: [] for k in ("lane", "tf", "surv", "aggro", "macro")}
    win_raw_solo: list[float] = []
    win_raw_plates: list[float] = []
    win_raw_cs_adv: list[float] = []
    win_raw_lane_gx: list[float] = []
    win_raw_kp: list[float] = []
    ahead_games = 0
    ahead_wins = 0
    behind_games = 0
    behind_wins = 0

    sample_games = 0
    if sr_matches:
        sample_games = len(sr_matches)
        for idx, m in enumerate(sr_matches):
            w = 0.5 ** (idx / 25.0)
            role = m["role"]
            win = bool(m.get("win"))
            dur_s = m["game_duration_s"]
            cname = str(m.get("champion_name") or "")
            stats = m.get("stats") if isinstance(m.get("stats"), dict) else {}

            by_role_games[role] = by_role_games.get(role, 0) + 1
            b_key = "early_25" if dur_s < 1500 else ("mid_25_32" if dur_s < 1920 else "late_32")
            bucket = duration_curve[b_key]
            bucket.games += 1
            if win:
                bucket.wins += 1
                win_games += 1
            else:
                loss_games += 1
            bucket_dpm_sums[b_key] += _safe_float(stats.get("dpm"), 0.0)

            r_stat = role_stat_obs.setdefault(role, {k: [] for k in axis_names})
            r_pool = role_pool_obs.setdefault(role, {k: [] for k in axis_names})

            per_match_obs = _extract_match_axes_signals(stats, role, dur_s)
            for ax in axis_names:
                vals = per_match_obs[ax]
                if vals:
                    avg_v = sum(vals) / len(vals)
                    stat_obs[ax].append((avg_v, w))
                    r_stat[ax].append((avg_v, w))
                    if ax in win_obs:
                        if win:
                            win_obs[ax].append(avg_v)
                        else:
                            loss_obs[ax].append(avg_v)

            if per_match_obs["lane"]:
                lv = sum(per_match_obs["lane"]) / len(per_match_obs["lane"])
                if lv >= 0.20:
                    ahead_games += 1
                    if win:
                        ahead_wins += 1
                elif lv <= -0.20:
                    behind_games += 1
                    if win:
                        behind_wins += 1

            if win:
                win_raw_solo.append(_safe_float(stats.get("solo_kills"), 0.0))
                win_raw_plates.append(_safe_float(stats.get("plates"), 0.0))
                win_raw_cs_adv.append(_safe_float(stats.get("cs_adv_lane"), 0.0))
                win_raw_lane_gx.append(_safe_float(stats.get("lane_gold_xp_adv"), 0.0))
                kp_v = _safe_float(stats.get("kp"), 0.0)
                if kp_v > 0.0:
                    win_raw_kp.append(kp_v)

            # Pool vector weighted by recency & slight win preference
            c_vec = get_champion_playstyle_vector(cname, role, ddragon)
            pw = w * (1.15 if win else 0.90)
            for ax in axis_names:
                cv = getattr(c_vec, ax)
                pool_obs[ax].append((cv, pw))
                r_pool[ax].append((cv, pw))

        for b_key, bucket in duration_curve.items():
            if bucket.games > 0:
                bucket.win_rate = round((bucket.wins / bucket.games) * 100.0, 1)
                bucket.avg_dpm = round(bucket_dpm_sums[b_key] / bucket.games, 1)

    # Blend season-wide ranked champion stats whenever recent SR matches are absent OR sparse (<10 games)
    if season_list and len(sr_matches) < 10:
        parsed_season: list[tuple[str, str, int, int, int, dict[str, float], float]] = []
        total_play = 0
        for row in season_list:
            if not isinstance(row, dict):
                continue
            parsed = _axes_from_season_row(row, ddragon=ddragon)
            if parsed[2] <= 0 or not parsed[0]:
                continue
            parsed_season.append(parsed)
            total_play += parsed[2]

        # When blending alongside 1..9 recent SR matches, cap season weight so recent games retain ~20-35% voice
        season_scale = (
            min(1.0, 20.0 / float(total_play))
            if (sr_matches and total_play > 20)
            else 1.0
        )
        for cname, role, play, _wins, avg_dur_s, stats_avg, wr_pct in parsed_season:
            eff_role = role if role in _SR_ROLES else ""
            if not eff_role and ddragon is not None:
                c_info = ddragon.get_by_name(cname)
                if c_info and c_info.roles and c_info.roles[0] in _SR_ROLES:
                    eff_role = c_info.roles[0]
            eff_role = eff_role or "MIDDLE"
            by_role_games[eff_role] = by_role_games.get(eff_role, 0) + play
            w = float(play) * max(0.25, 1.0 + (wr_pct - 50.0) / 10.0) * season_scale

            r_stat = role_stat_obs.setdefault(eff_role, {k: [] for k in axis_names})
            r_pool = role_pool_obs.setdefault(eff_role, {k: [] for k in axis_names})
            per_obs = _extract_match_axes_signals(stats_avg, eff_role, avg_dur_s)
            for ax in axis_names:
                if per_obs[ax]:
                    avg_v = sum(per_obs[ax]) / len(per_obs[ax])
                    stat_obs[ax].append((avg_v, w))
                    r_stat[ax].append((avg_v, w))
            c_vec = get_champion_playstyle_vector(cname, eff_role, ddragon)
            for ax in axis_names:
                cv = getattr(c_vec, ax)
                pool_obs[ax].append((cv, w))
                r_pool[ax].append((cv, w))
        sample_games = min(200, sample_games + total_play)
    elif not sr_matches:
        # Fallback if caller only passed recent_champions/masteries (still strictly SR roles)
        for item in recent_champions or []:
            role = _normalize_role(
                item.get("primary_role") if isinstance(item, dict) else getattr(item, "primary_role", "")
            )
            if role not in _SR_ROLES:
                continue
            cname = str(
                item.get("champion_name") if isinstance(item, dict) else getattr(item, "champion_name", "")
            )
            games = _safe_int(
                item.get("games") if isinstance(item, dict) else getattr(item, "games", 0), 0
            )
            wr = _safe_float(
                item.get("win_rate") if isinstance(item, dict) else getattr(item, "win_rate", 50.0), 50.0
            )
            if games <= 0 or not cname:
                continue
            sample_games += games
            by_role_games[role] = by_role_games.get(role, 0) + games
            w = float(games) * max(0.25, 1.0 + (wr - 50.0) / 10.0)
            r_pool = role_pool_obs.setdefault(role, {k: [] for k in axis_names})
            c_vec = get_champion_playstyle_vector(cname, role, ddragon)
            for ax in axis_names:
                cv = getattr(c_vec, ax)
                pool_obs[ax].append((cv, w))
                r_pool[ax].append((cv, w))

    # Not enough SR games -> keep profile inactive (confidence 0.0)
    if sample_games < 6:
        return PlayerPlaystyleProfile(
            sample_games=sample_games,
            confidence=0.0,
            by_role_games=by_role_games,
            duration_curve=duration_curve,
            data_fingerprint=fingerprint,
            updated_at=time.time(),
        )

    # Duration-curve WR slope reinforces scale axis when both early & late buckets exist
    early_b = duration_curve["early_25"]
    late_b = duration_curve["late_32"]
    if early_b.games >= 2 and late_b.games >= 2:
        slope = _clamp((late_b.win_rate - early_b.win_rate) / 28.0)
        stat_obs["scale"].append((slope, min(4.0, (early_b.games + late_b.games) / 3.0)))

    has_stats = any(bool(stat_obs[ax]) for ax in axis_names)
    conf = sample_games / (sample_games + 8.0)
    if not has_stats:
        conf = min(conf, 0.55)
    conf = round(conf, 3)

    # Mild Empirical-Bayes pull toward 0.0 so moderate samples show real signal without overfitting
    shrink = min(1.0, sample_games / (sample_games + 6.0))

    def _blend_axes(
        s_map: dict[str, list[tuple[float, float]]],
        p_map: dict[str, list[tuple[float, float]]],
        scale_factor: float,
    ) -> PlaystyleAxes:
        vals: dict[str, float] = {}
        for ax in axis_names:
            has_s = bool(s_map.get(ax))
            has_p = bool(p_map.get(ax))
            if has_s and has_p:
                raw_v = 0.65 * _weighted_avg(s_map[ax]) + 0.35 * _weighted_avg(p_map[ax])
            elif has_s:
                raw_v = _weighted_avg(s_map[ax])
            elif has_p:
                raw_v = _weighted_avg(p_map[ax])
            else:
                raw_v = 0.0
            vals[ax] = round(_clamp(raw_v * scale_factor), 3)
        return PlaystyleAxes(**vals)

    axes = _blend_axes(stat_obs, pool_obs, shrink)

    by_role: dict[str, PlaystyleAxes] = {}
    for role, n_r in by_role_games.items():
        r_shrink = min(1.0, n_r / (n_r + 6.0))
        by_role[role] = _blend_axes(
            role_stat_obs.get(role, {}),
            role_pool_obs.get(role, {}),
            r_shrink,
        )

    # Compute self-only WinConditionProfile ("how you win" vs "how you lose" + SR momentum)
    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 3) if xs else 0.0

    win_lane_avg = _mean(win_obs["lane"])
    loss_lane_avg = _mean(loss_obs["lane"])
    win_tf_avg = _mean(win_obs["tf"])
    loss_tf_avg = _mean(loss_obs["tf"])
    win_surv_avg = _mean(win_obs["surv"])
    loss_surv_avg = _mean(loss_obs["surv"])
    win_aggro_avg = _mean(win_obs["aggro"])
    win_macro_avg = _mean(win_obs["macro"])
    ahead_wr = round((ahead_wins / ahead_games) * 100.0, 1) if ahead_games >= 3 else None
    behind_wr = round((behind_wins / behind_games) * 100.0, 1) if behind_games >= 3 else None

    acct_streak = ""
    rec10_wr: float | None = None
    mom_delta = 0.0
    if sr_matches:
        first_res = bool(sr_matches[0].get("win", False))
        st_len = 0
        for mm in sr_matches:
            if bool(mm.get("win", False)) == first_res:
                st_len += 1
            else:
                break
        acct_streak = f"{'W' if first_res else 'L'}{st_len}" if st_len >= 2 else ""
        if len(sr_matches) >= 5:
            last10 = sr_matches[:10]
            l10_wr = (sum(1 for mm in last10 if bool(mm.get("win", False))) / len(last10)) * 100.0
            rec10_wr = round(l10_wr, 1)
            if len(sr_matches) >= 12:
                older = sr_matches[10:40]
                if len(older) >= 4:
                    o_wr = (sum(1 for mm in older if bool(mm.get("win", False))) / len(older)) * 100.0
                    mom_delta = round(max(-30.0, min(30.0, l10_wr - o_wr)), 1)

    lane_win_method = ""
    if win_games >= 4:
        avg_win_solo = _mean(win_raw_solo)
        avg_win_plates = _mean(win_raw_plates)
        avg_win_cs_adv = _mean(win_raw_cs_adv)
        avg_win_lane_gx = _mean(win_raw_lane_gx)
        avg_win_kp = _mean(win_raw_kp)
        if avg_win_solo >= 1.2 or (win_lane_avg >= 0.25 and win_aggro_avg >= 0.30):
            lane_win_method = "solo_kill_snowball"
        elif win_lane_avg >= 0.20 and (
            avg_win_cs_adv >= 10.0
            or avg_win_plates >= 1.2
            or avg_win_lane_gx >= 500.0
            or win_lane_avg >= 0.28
        ):
            lane_win_method = "cs_plate_lead"
        elif win_macro_avg >= 0.35 and avg_win_kp >= 0.55:
            lane_win_method = "roam_utility"
        elif (
            win_lane_avg <= 0.05
            or (behind_wr is not None and behind_wr >= 52.0)
            or (late_b.games >= 3 and late_b.win_rate >= 55.0)
        ) and (win_tf_avg >= 0.20 or axes.scale >= 0.25):
            lane_win_method = "farm_and_scale"
        else:
            lane_win_method = "balanced"

    primary_win_path = ""
    if ahead_wr is not None and ahead_wr >= 68.0 and behind_wr is not None and behind_wr <= 42.0:
        primary_win_path = f"Snowballs leads ({round(ahead_wr)}% WR ahead)"
    elif behind_wr is not None and behind_wr >= 55.0 and axes.scale >= 0.20:
        primary_win_path = "Strong comebacks & late scaling"
    elif lane_win_method == "cs_plate_lead":
        primary_win_path = "Wins lane via CS & plate leads"
    elif lane_win_method == "solo_kill_snowball":
        primary_win_path = "Wins lane via solo-kill pressure"
    elif lane_win_method == "roam_utility":
        primary_win_path = "Wins through vision, CC & roams"
    elif lane_win_method == "farm_and_scale":
        primary_win_path = "Absorbs lane, carries mid/late fights"
    elif (win_surv_avg - loss_surv_avg) >= 0.45:
        primary_win_path = "Wins cleanly when deaths stay low"
    primary_win_path = primary_win_path[:44]

    win_conditions = WinConditionProfile(
        win_games=win_games,
        loss_games=loss_games,
        lane_win_method=lane_win_method,
        win_lane_avg=win_lane_avg,
        loss_lane_avg=loss_lane_avg,
        win_tf_avg=win_tf_avg,
        loss_tf_avg=loss_tf_avg,
        win_surv_avg=win_surv_avg,
        loss_surv_avg=loss_surv_avg,
        ahead_lane_games=ahead_games,
        ahead_lane_win_rate=ahead_wr,
        behind_lane_games=behind_games,
        behind_lane_win_rate=behind_wr,
        account_streak=acct_streak,
        recent_10_win_rate=rec10_wr,
        momentum_delta=mom_delta,
        primary_win_path=primary_win_path,
    )

    archetype, summary, highlights, pref_traits, vulns = _derive_descriptors(
        axes, duration_curve, by_role_games, win_conditions=win_conditions
    )
    return PlayerPlaystyleProfile(
        archetype=archetype,
        summary=summary,
        sample_games=sample_games,
        confidence=conf,
        axes=axes,
        by_role=by_role,
        by_role_games=by_role_games,
        duration_curve=duration_curve,
        win_conditions=win_conditions,
        highlights=highlights,
        preferred_traits=pref_traits,
        ban_vulnerabilities=vulns,
        data_fingerprint=fingerprint,
        ai_refined=False,
        ai_model="",
        updated_at=time.time(),
    )


def _unpack_playstyle(
    playstyle: dict[str, Any] | PlayerPlaystyleProfile | None,
) -> tuple[PlaystyleAxes, dict[str, PlaystyleAxes], dict[str, int], float, dict[str, Any]] | None:
    if playstyle is None:
        return None
    if isinstance(playstyle, PlayerPlaystyleProfile):
        return (
            playstyle.axes,
            playstyle.by_role,
            playstyle.by_role_games,
            float(playstyle.confidence),
            playstyle.model_dump(mode="json"),
        )
    if not isinstance(playstyle, dict):
        return None
    conf = _safe_float(playstyle.get("confidence"), 0.0)
    raw_ax = playstyle.get("axes")
    axes = PlaystyleAxes(**raw_ax) if isinstance(raw_ax, dict) else PlaystyleAxes()
    by_role: dict[str, PlaystyleAxes] = {}
    raw_br = playstyle.get("by_role")
    if isinstance(raw_br, dict):
        for k, v in raw_br.items():
            if isinstance(v, dict):
                by_role[str(k).upper()] = PlaystyleAxes(**v)
            elif isinstance(v, PlaystyleAxes):
                by_role[str(k).upper()] = v
    by_role_games: dict[str, int] = {}
    raw_brg = playstyle.get("by_role_games")
    if isinstance(raw_brg, dict):
        for k, v in raw_brg.items():
            by_role_games[str(k).upper()] = _safe_int(v, 0)
    return (axes, by_role, by_role_games, conf, playstyle)


def resolve_role_playstyle_axes(
    playstyle: dict[str, Any] | PlayerPlaystyleProfile | None,
    role: str,
) -> tuple[PlaystyleAxes, float]:
    """Blend role-specific and overall playstyle axes according to role sample count."""
    unpacked = _unpack_playstyle(playstyle)
    if unpacked is None:
        return (PlaystyleAxes(), 0.0)
    overall, by_role, by_role_games, conf, _ = unpacked
    if conf <= 0.0:
        return (PlaystyleAxes(), 0.0)

    role_up = _normalize_role(role) or str(role or "").upper()
    n_role = int(by_role_games.get(role_up, 0))
    role_axes = by_role.get(role_up)

    def _scale(a: PlaystyleAxes, mult: float) -> PlaystyleAxes:
        return PlaystyleAxes(
            lane=a.lane * mult,
            scale=a.scale * mult,
            tf=a.tf * mult,
            aggro=a.aggro * mult,
            surv=a.surv * mult,
            macro=a.macro * mult,
        )

    if role_axes is None or n_role < 3:
        return (_scale(overall, 0.45), round(conf * 0.45, 3))

    if n_role >= 8:
        w_role = 0.75
    else:
        w_role = 0.75 * (n_role / 8.0)
    w_ov = 1.0 - w_role
    blended = PlaystyleAxes(
        lane=w_role * role_axes.lane + w_ov * overall.lane,
        scale=w_role * role_axes.scale + w_ov * overall.scale,
        tf=w_role * role_axes.tf + w_ov * overall.tf,
        aggro=w_role * role_axes.aggro + w_ov * overall.aggro,
        surv=w_role * role_axes.surv + w_ov * overall.surv,
        macro=w_role * role_axes.macro + w_ov * overall.macro,
    )
    return (blended, round(conf, 3))


def score_champion_playstyle_fit(
    champion_name: str,
    role: str,
    playstyle: dict[str, Any] | PlayerPlaystyleProfile | None,
    *,
    ddragon: DataDragonService | None = None,
    traits: frozenset[str] = frozenset(),
    personal_games: int = 0,
    mastery_pts: int = 0,
    draft_suitability: float = 1.0,
    meta_wr: float = 50.0,
) -> dict[str, Any]:
    """Score zero-shot playstyle fit in [-3.5, +5.5] with anti-double-count taper & WR/comp gating."""
    neutral = {
        "style_score": 0.0,
        "raw_fit": 0.0,
        "is_style_fit": False,
        "style_tag": "",
        "style_note": "",
    }
    unpacked = _unpack_playstyle(playstyle)
    if unpacked is None:
        return neutral
    _, _, _, _, raw_dict = unpacked
    axes, conf = resolve_role_playstyle_axes(playstyle, role)
    if conf < 0.35:
        return neutral

    c = get_champion_playstyle_vector(champion_name, role, ddragon)
    champ_traits = set(traits) | set(_CORE_TRAITS_BY_LOW.get(champion_name.lower(), ()))

    scale_term = 0.30 * axes.scale * c.scale
    tf_term = 0.28 * axes.tf * c.tf
    aggro_term = 0.16 * axes.aggro * c.aggro
    macro_term = 0.10 * axes.macro * c.macro

    # Asymmetric lane term: don't blindly reward weak laning — penalize must-snowball bullies
    # for weak laners, and reward safe waveclear/scaling for weak-lane scalers.
    if axes.lane < -0.25:
        if c.lane >= 0.50 and c.scale <= 0.0:
            lane_term = -0.26 * abs(axes.lane) * c.lane
        elif c.scale >= 0.25 and (
            c.lane <= 0.15 or "waveclear" in champ_traits or "blind_safe" in champ_traits
        ):
            lane_term = 0.16 * abs(axes.lane) * min(1.0, max(0.35, c.scale))
        elif c.lane >= 0.45:
            lane_term = -0.10 * abs(axes.lane) * c.lane
        else:
            lane_term = 0.0
    else:
        lane_term = 0.16 * axes.lane * c.lane

    # Conditional survivability safety nudge
    surv_term = 0.0
    if axes.surv < -0.35:
        if c.surv >= 0.30 or "mobility" in champ_traits or "anti_dive" in champ_traits:
            surv_term = 0.12 * abs(axes.surv)
        elif c.surv <= -0.30 or "immobile" in champ_traits:
            surv_term = -0.14 * abs(axes.surv)

    # Subtle preferred-traits cosine/overlap lift
    pref_list = [str(t).lower() for t in (raw_dict.get("preferred_traits") or []) if t]
    trait_bonus = 0.0
    if pref_list and champ_traits:
        hits = sum(1 for t in pref_list if t in champ_traits)
        trait_bonus = min(0.14, hits * 0.045)

    # Bounded win-condition diagnostic lift ("how you win" vs "how you lose")
    wc = raw_dict.get("win_conditions")
    wc_adj = 0.0
    if isinstance(wc, dict):
        method = str(wc.get("lane_win_method") or "")
        ahead_wr = wc.get("ahead_lane_win_rate")
        behind_wr = wc.get("behind_lane_win_rate")
        win_surv = _safe_float(wc.get("win_surv_avg"), 0.0)
        loss_surv = _safe_float(wc.get("loss_surv_avg"), 0.0)
        if method == "cs_plate_lead" and (
            c.lane >= 0.35 or "waveclear" in champ_traits or "poke" in champ_traits
        ):
            wc_adj += 0.08
        elif method == "solo_kill_snowball" and (
            c.aggro >= 0.45 or bool(champ_traits & {"duelist", "assassin", "snowball"})
        ):
            wc_adj += 0.08
        if (
            ahead_wr is not None
            and behind_wr is not None
            and _safe_float(ahead_wr, 0.0) >= 68.0
            and _safe_float(behind_wr, 100.0) <= 42.0
        ):
            if c.lane >= 0.30:
                wc_adj += 0.08
            elif c.lane <= -0.55:
                wc_adj -= 0.10
        if (win_surv - loss_surv) >= 0.45:
            if c.surv >= 0.30 or bool(champ_traits & {"mobility", "anti_dive"}):
                wc_adj += 0.07
            elif c.surv <= -0.35 or "immobile" in champ_traits:
                wc_adj -= 0.07
        wc_adj = max(-0.18, min(0.18, wc_adj))

    raw_align = scale_term + tf_term + aggro_term + macro_term + lane_term + surv_term + trait_bonus + wc_adj
    raw_fit = _clamp(raw_align * 11.5 * conf, -3.5, 5.5)

    # Anti-double-count taper for already-played champions (100% transfer for unplayed <3g!)
    taper = max(0.25, 1.0 - min(1.0, max(0, personal_games) / 8.0) * 0.65)
    score = raw_fit * taper if raw_fit > 0.0 else raw_fit

    # Gate ONLY positive style bonus by draft suitability and weak meta WR
    suit = max(0.0, min(1.0, _safe_float(draft_suitability, 1.0)))
    if score > 0.0:
        score *= suit
        if _safe_float(meta_wr, 50.0) < 49.0:
            score *= 0.35
    score = round(_clamp(score, -3.5, 5.5), 2)

    is_style_fit = bool(score >= 1.8 and suit >= 0.55 and _safe_float(meta_wr, 50.0) >= 49.0)
    if score >= 3.2:
        style_tag = "style++"
    elif score >= 1.2:
        style_tag = "style+"
    elif score <= -1.5:
        style_tag = "style-"
    else:
        style_tag = ""

    arch_label = str(raw_dict.get("archetype") or "playstyle").strip().lower()
    if score >= 2.8:
        style_note = f"matches your {arch_label} profile"
    elif score >= 1.5:
        style_note = f"aligns with your {arch_label} style"
    elif score <= -1.8:
        if axes.lane < -0.25 and c.lane >= 0.50 and c.scale <= 0.0:
            style_note = "demands early snowball (clashes with scaling style)"
        else:
            style_note = f"outside your usual {arch_label} comfort"
    else:
        style_note = ""

    return {
        "style_score": score,
        "raw_fit": round(raw_fit, 2),
        "is_style_fit": is_style_fit,
        "style_tag": style_tag,
        "style_note": style_note,
    }


def score_ban_playstyle_shield(
    champion_name: str,
    champ_role: str,
    my_role: str,
    playstyle: dict[str, Any] | PlayerPlaystyleProfile | None,
    *,
    has_self_hover: bool = False,
    ally_has_peel: bool = False,
    pick_rate: float = 5.0,
    min_pick_rate: float = 1.0,
    eff_wr: float = 50.0,
    ban_rate: float = 5.0,
    ddragon: DataDragonService | None = None,
) -> dict[str, Any]:
    """Compute Playstyle-Shield ban bonus (<=12.0, <=8.0 with self-hover) targeting player vulnerabilities."""
    neutral = {
        "ban_bonus": 0.0,
        "is_style_shield": False,
        "reason": "",
        "short_reason": "",
        "is_bot_partner_threat": False,
    }
    axes, conf = resolve_role_playstyle_axes(playstyle, my_role)
    if conf < 0.35:
        return neutral

    if _safe_float(pick_rate, 0.0) < max(_safe_float(min_pick_rate, 1.0), 2.5):
        return neutral
    if _safe_float(eff_wr, 50.0) < 49.0 and _safe_float(ban_rate, 0.0) < 12.0:
        return neutral

    my_r = _normalize_role(my_role) or str(my_role or "").upper()
    c_r = _normalize_role(champ_role) or str(champ_role or "").upper()
    is_bot_partner_threat = (my_r == "BOTTOM" and c_r == "UTILITY") or (
        my_r == "UTILITY" and c_r == "BOTTOM"
    )
    is_same_role = c_r == my_r

    info = ddragon.get_by_name(champion_name) if ddragon is not None else None
    canon = info.name if info is not None else champion_name
    low = canon.lower()
    traits = frozenset(info.traits) if (info is not None and info.traits) else _CORE_TRAITS_BY_LOW.get(low, frozenset())
    c = get_champion_playstyle_vector(canon, c_r or my_r, ddragon)
    h_sets = _get_heuristic_sets()

    best_bonus = 0.0
    reason = ""
    short_reason = ""

    def _consider(pts: float, rsn: str, s_rsn: str) -> None:
        nonlocal best_bonus, reason, short_reason
        scaled = pts * min(1.0, max(0.55, conf + 0.2))
        if scaled > best_bonus:
            best_bonus = scaled
            reason = rsn
            short_reason = s_rsn[:22]

    # 1. Weak Laner + Scaler (early lane bullies + BOT hook/kill/poke sups + TOP/MID gank junglers)
    is_weak_lane_scaler = (axes.lane <= -0.30 and axes.scale >= 0.25) or axes.lane <= -0.45
    if is_weak_lane_scaler:
        if is_same_role and c.lane >= 0.55:
            _consider(
                10.5 if c.lane >= 0.75 else 8.5,
                "Punishes your weak early laning & scaling window",
                "punishes weak lane",
            )
        if my_r == "BOTTOM" and c_r == "UTILITY":
            if low in h_sets["hook"]:
                _consider(
                    11.0,
                    "Hook/all-in support threatens your safe scaling lane",
                    "hook punishes scaling",
                )
            elif low in h_sets["poke_sup"] and c.lane >= 0.50:
                _consider(
                    8.5,
                    "Poke bully support disrupts your early scaling farm",
                    "poke punishes lane",
                )
        if my_r in {"TOP", "MIDDLE"} and c_r == "JUNGLE" and (
            low in h_sets["gank_jgl"] and c.lane >= 0.45
        ):
            _consider(
                8.0,
                "High-pressure early ganker punishes passive laning",
                "early gank threat",
            )

    # 2. Lane-Dominant Snowballer (neutralizers/disengage + hard outscalers)
    is_lane_snowballer = axes.lane >= 0.35 and (axes.scale <= -0.20 or axes.aggro >= 0.35)
    if is_lane_snowballer:
        neutralizers = {
            "sivir", "ezreal", "malzahar", "anivia", "galio", "malphite", "gragas", "ornn"
        }
        if (is_same_role or is_bot_partner_threat) and (
            low in neutralizers or low in h_sets["disengage_sup"]
        ):
            _consider(
                9.5,
                "Neutralizes your early lane-dominance snowball",
                "neutralizes lane",
            )
        if is_same_role and c.scale >= 0.70:
            _consider(
                8.5,
                "Hard outscales your early-game win condition",
                "outscales early lead",
            )

    # 3. Immobile TF Carry / Low Survivability (point-click divers & assassins)
    if (axes.tf >= 0.35 and axes.scale >= 0.25) or axes.surv <= -0.35:
        dive_threats = {
            "nocturne", "vi", "rengar", "kha'zix", "zed", "evelynn", "blitzcrank", "fizz", "kayn"
        }
        if low in dive_threats or (
            ("assassin" in traits or "diver" in traits) and c.aggro >= 0.55
        ):
            dive_pts = 8.5 * (0.5 if ally_has_peel else 1.0)
            _consider(
                dive_pts,
                "High-threat diver/assassin targets your scaling carry style",
                "dives scaling carry",
            )

    # 4. Splitpusher (global collapse & 1v1 duelists)
    if axes.tf <= -0.35:
        anti_split = {"nocturne", "twisted fate", "shen", "malphite", "fiora", "jax"}
        if low in anti_split or "global" in traits:
            _consider(
                9.0,
                "Global collapse or duelist checks your sidelane splitpush",
                "checks splitpush",
            )

    # 5. Proactive Diver / Engager (anti-dash & disengage walls)
    if axes.aggro >= 0.45 and axes.tf >= 0.0:
        disengage_walls = {
            "poppy", "janna", "milio", "renata glasc", "lulu", "vex", "taliyah", "braum"
        }
        if low in disengage_walls or "anti_dash" in traits or "anti_engage" in traits:
            _consider(
                9.0,
                "Disengage/anti-dash wall shuts down your proactive engages",
                "disengages dive",
            )

    cap = 8.0 if has_self_hover else 12.0
    final_bonus = round(min(cap, max(0.0, best_bonus)), 2)
    is_shield = final_bonus >= 2.5
    return {
        "ban_bonus": final_bonus if is_shield else 0.0,
        "is_style_shield": is_shield,
        "reason": reason if is_shield else "",
        "short_reason": short_reason if is_shield else "",
        "is_bot_partner_threat": bool(is_shield and is_bot_partner_threat),
    }


def format_playstyle_for_prompt(
    playstyle: dict[str, Any] | PlayerPlaystyleProfile | None,
    role: str,
    turn_type: str,
) -> dict[str, Any] | None:
    """Emit compact (~90-char) Playstyle DNA dict for LLM prompt conditioning, or None if conf < 0.35."""
    unpacked = _unpack_playstyle(playstyle)
    if unpacked is None:
        return None
    _, _, _, _, raw_dict = unpacked
    axes, conf = resolve_role_playstyle_axes(playstyle, role)
    if conf < 0.35:
        return None

    def _enc(key: str, val: float) -> str | None:
        if val >= 0.50:
            return f"{key}++"
        if val >= 0.25:
            return f"{key}+"
        if val <= -0.50:
            return f"{key}--"
        if val <= -0.25:
            return f"{key}-"
        return None

    tokens = [
        tok
        for tok in (
            _enc("ln", axes.lane),
            _enc("sc", axes.scale),
            _enc("tf", axes.tf),
            _enc("ag", axes.aggro),
            _enc("sv", axes.surv),
            _enc("mc", axes.macro),
        )
        if tok is not None
    ]
    arch = str(raw_dict.get("archetype") or "Balanced Flex")[:24]
    out: dict[str, Any] = {"id": arch}
    if tokens:
        out["ax"] = ",".join(tokens[:4])
    if turn_type == "ban":
        vulns = [str(v)[:18] for v in (raw_dict.get("ban_vulnerabilities") or []) if v][:2]
        if vulns:
            out["ban"] = ",".join(vulns)
    else:
        prefs = [str(p)[:14] for p in (raw_dict.get("preferred_traits") or []) if p][:3]
        if prefs:
            out["pref"] = ",".join(prefs)

    wc = raw_dict.get("win_conditions")
    if isinstance(wc, dict):
        method_short_map = {
            "cs_plate_lead": "cs_lead",
            "solo_kill_snowball": "solo_kill",
            "farm_and_scale": "scale",
            "roam_utility": "roam",
        }
        w_parts: list[str] = []
        m_short = method_short_map.get(str(wc.get("lane_win_method") or ""), "")
        if m_short:
            w_parts.append(m_short)
        ahead_wr = wc.get("ahead_lane_win_rate")
        behind_wr = wc.get("behind_lane_win_rate")
        if ahead_wr is not None and _safe_float(ahead_wr, 0.0) >= 68.0:
            w_parts.append(f"{round(_safe_float(ahead_wr, 0.0))}%ahead")
        elif behind_wr is not None and _safe_float(behind_wr, 0.0) >= 55.0:
            w_parts.append(f"{round(_safe_float(behind_wr, 0.0))}%cbk")
        if w_parts:
            out["win"] = ",".join(w_parts)[:22]

        mom_parts: list[str] = []
        a_streak = str(wc.get("account_streak") or "").strip().upper()
        if a_streak:
            mom_parts.append(a_streak)
        m_delta = _safe_float(wc.get("momentum_delta"), 0.0)
        if abs(m_delta) >= 15.0:
            tag = "hot" if m_delta > 0 else "cold"
            mom_parts.append(f"{tag}:{round(m_delta):+}%")
        if mom_parts:
            out["mom"] = ",".join(mom_parts)[:14]
    return out


_AI_PLAYSTYLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "archetype": {"type": "string"},
        "summary": {"type": "string"},
        "highlights": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["archetype", "summary", "highlights"],
}

_AI_PLAYSTYLE_SYSTEM = (
    "You summarize a League of Legends player's own Summoner's Rift playstyle tendencies "
    "from precomputed statistics. Output strict JSON matching the schema. "
    "Rules: archetype <= 28 chars, summary <= 15 words (<= 96 chars), max 3 concise highlight pills (<= 24 chars each). "
    "Riot compliance: NEVER mention MMR, ELO, rank prediction, augment win rates, enemy timers, or dodging."
)


def _is_compliant_ai_text(text: str) -> bool:
    return not any(pat.search(text) for pat in _FORBIDDEN_AI_PATTERNS)


async def refine_playstyle_with_ai(
    playstyle: PlayerPlaystyleProfile,
    router: Any,
    cache: Any | None = None,
    player_key: str = "",
    newest_match_id: str = "",
    new_matches_since_ai: int | None = None,
) -> PlayerPlaystyleProfile:
    """Optionally polish deterministic Playstyle DNA copy using an enabled remote LLM (cached in SQLite)."""
    if playstyle.sample_games < 10 or playstyle.confidence < 0.45:
        return playstyle

    cached_entry: dict[str, Any] | None = None
    if cache is not None and player_key and hasattr(cache, "get_playstyle_cache"):
        try:
            cached_entry = cache.get_playstyle_cache(player_key)
        except Exception:
            cached_entry = None

    if isinstance(cached_entry, dict) and isinstance(cached_entry.get("ai_summary"), dict):
        ai_sum = cached_entry["ai_summary"]
        cached_ai_count = _safe_int(
            ai_sum.get("ai_match_count") if "ai_match_count" in ai_sum else cached_entry.get("match_count"),
            0,
        )
        cached_ai_fp = str(ai_sum.get("ai_fingerprint") or cached_entry.get("data_fingerprint") or "")
        fp_matches = bool(cached_ai_fp) and cached_ai_fp == playstyle.data_fingerprint
        within_window = (
            new_matches_since_ai < 5
            if new_matches_since_ai is not None
            else abs(int(playstyle.sample_games) - cached_ai_count) < 5
        )
        if fp_matches or within_window:
            arch = str(ai_sum.get("archetype") or "").strip()[:28]
            summ = str(ai_sum.get("summary") or "").strip()[:96]
            hls = [
                str(h).strip()[:24]
                for h in (ai_sum.get("highlights") or [])
                if isinstance(h, str) and str(h).strip() and _is_compliant_ai_text(str(h))
            ][:3]
            if arch and summ and _is_compliant_ai_text(arch) and _is_compliant_ai_text(summ):
                return playstyle.model_copy(
                    update={
                        "archetype": arch,
                        "summary": summ,
                        "highlights": hls or playstyle.highlights,
                        "ai_refined": True,
                        "ai_model": str(cached_entry.get("ai_model") or ""),
                    }
                )

    if router is None or not hasattr(router, "route_structured_json"):
        return playstyle

    prompt_payload: dict[str, Any] = {
        "games": playstyle.sample_games,
        "axes": playstyle.axes.model_dump(),
        "roles": playstyle.by_role_games,
        "curve": {k: v.model_dump() for k, v in playstyle.duration_curve.items() if v.games > 0},
        "base_archetype": playstyle.archetype,
        "base_summary": playstyle.summary,
        "base_highlights": playstyle.highlights,
        "preferred_traits": playstyle.preferred_traits,
        "ban_vulnerabilities": playstyle.ban_vulnerabilities,
    }
    if playstyle.win_conditions.win_games >= 4:
        wc = playstyle.win_conditions
        prompt_payload["win_cond"] = {
            "method": wc.lane_win_method,
            "path": wc.primary_win_path,
            "ahead_wr": wc.ahead_lane_win_rate,
            "behind_wr": wc.behind_lane_win_rate,
            "streak": wc.account_streak,
        }
    try:
        data, _pid, model_used, _usage = await router.route_structured_json(
            system_instruction=_AI_PLAYSTYLE_SYSTEM,
            user_prompt=json.dumps(prompt_payload, separators=(",", ":")),
            json_schema=_AI_PLAYSTYLE_SCHEMA,
        )
    except Exception as exc:
        logger.debug("Playstyle AI refinement skipped/unavailable: %s", exc)
        return playstyle

    if not isinstance(data, dict):
        return playstyle

    raw_arch = str(data.get("archetype") or "").strip()
    raw_summ = str(data.get("summary") or "").strip()
    raw_hls = data.get("highlights") if isinstance(data.get("highlights"), list) else []

    accepted_any = False
    if raw_arch and _is_compliant_ai_text(raw_arch):
        clean_arch = raw_arch[:28]
        accepted_any = True
    else:
        clean_arch = playstyle.archetype[:28]

    if raw_summ and _is_compliant_ai_text(raw_summ):
        clean_summ = raw_summ[:96]
        accepted_any = True
    else:
        clean_summ = playstyle.summary[:96]

    filtered_hls = [
        str(h).strip()[:24]
        for h in raw_hls
        if isinstance(h, str) and str(h).strip() and _is_compliant_ai_text(str(h))
    ][:3]
    if filtered_hls:
        clean_hls = filtered_hls
        accepted_any = True
    else:
        clean_hls = list(playstyle.highlights[:3])

    if not accepted_any:
        return playstyle

    refined = playstyle.model_copy(
        update={
            "archetype": clean_arch,
            "summary": clean_summ,
            "highlights": clean_hls,
            "ai_refined": True,
            "ai_model": str(model_used or ""),
            "updated_at": time.time(),
        }
    )

    if cache is not None and player_key and hasattr(cache, "set_playstyle_cache"):
        try:
            persist_newest_mid = (
                str(newest_match_id or "").strip()
                or (str(cached_entry.get("newest_match_id") or "") if isinstance(cached_entry, dict) else "")
            )
            existing_sv = (
                cached_entry.get("stats_vector")
                if isinstance(cached_entry, dict) and isinstance(cached_entry.get("stats_vector"), dict)
                else {}
            )
            full_sv = refined.model_dump(mode="json")
            if len(existing_sv) > len(full_sv):
                persist_sv = {
                    **existing_sv,
                    "archetype": refined.archetype,
                    "summary": refined.summary,
                    "highlights": refined.highlights,
                    "ai_refined": True,
                    "ai_model": refined.ai_model,
                }
            else:
                persist_sv = full_sv
            cache.set_playstyle_cache(
                player_key,
                match_count=refined.sample_games,
                newest_match_id=persist_newest_mid,
                data_fingerprint=refined.data_fingerprint,
                stats_vector=persist_sv,
                ai_summary={
                    "archetype": refined.archetype,
                    "summary": refined.summary,
                    "highlights": refined.highlights,
                    "ai_fingerprint": refined.data_fingerprint,
                    "ai_newest_match_id": persist_newest_mid,
                    "ai_match_count": int(refined.sample_games),
                },
                ai_model=refined.ai_model,
            )
        except Exception as exc:
            logger.debug("Failed to cache refined playstyle summary: %s", exc)

    return refined
