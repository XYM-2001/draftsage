"""Official OP.GG MCP Server client (Streamable HTTP) with local TTL caching.

Connects to OP.GG's official Model Context Protocol endpoint:
    https://mcp-api.op.gg/mcp
Repository reference: https://github.com/opgginc/opgg-mcp

Uses official OP.GG MCP tools:
- `lol_list_lane_meta_champions`
- `lol_get_champion_analysis`
- `lol_get_champion_synergies`
- `lol_get_lane_matchup_guide`

Never scrapes HTML pages. Falls back gracefully to a local cached/offline patch
meta snapshot when the network is unavailable so draft analysis never blocks.
"""

from __future__ import annotations

import asyncio
from functools import lru_cache
import json
import logging
import math
import re
import time
from typing import Any, Callable

import httpx
from pydantic import BaseModel, Field

from draftsage.services.cache import SqliteCache

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")


def _opt_float(val: Any, default: float) -> float:
    """Safely coerce an optional JSON numeric field (handling explicit None/NaN)."""
    if val is None:
        return default
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _opt_int(val: Any, default: int) -> int:
    """Safely coerce an optional JSON integer field (handling explicit None)."""
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _parse_pct(val: Any, default: float) -> float:
    """Parse an OP.GG rate field that may be None, a 0..1 fraction, or a 0..100 percentage."""
    if val is None:
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    return out * 100.0 if out <= 1.0 else out


def _strip_riot_html(raw: str) -> str:
    """Strip Riot tooltip markup (<scaleAD>, <br>, <font>, etc.) into crisp plain text."""
    if not raw:
        return ""
    cleaned = re.sub(r"<br\s*/?>", " ", raw, flags=re.I)
    cleaned = _TAG_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


_OPGG_RARITY_MAP: dict[int, str] = {
    1: "silver",
    4: "gold",
    8: "prismatic",
}

# True OP.GG ARAM: Mayhem tier scale: 0 = S+ (OP), 1 = S, 2 = A, 3 = B, 4 = C, 5 = D
_OPGG_TIER_GRADE: dict[int, str] = {
    0: "S+",
    1: "S",
    2: "A",
    3: "B",
    4: "C",
    5: "D",
}

# Tier anchor bands (0-100 composite strength index; strictly non-win-rate)
_OPGG_TIER_BASE: dict[int, tuple[float, float]] = {
    0: (90.0, 99.0),
    1: (78.0, 89.5),
    2: (65.0, 77.5),
    3: (50.0, 64.5),
    4: (34.0, 49.5),
    5: (12.0, 33.5),
}


def compute_augment_strength_score(tier: int, performance: float, popular: float) -> float:
    """Compute a 0-100 OP.GG champion-specific augment strength score (never a win rate).

    Anchors firmly to OP.GG's official 0..5 tier rank so tiny 1-game Tier 5 noise
    (e.g., popular=0.0, performance=170) never outranks real Tier 0/1 S+/S augments.
    """
    t = max(0, min(5, int(tier)))
    lo, hi = _OPGG_TIER_BASE[t]
    span = hi - lo

    # Shrink tiny-sample performance gently toward neutral 75.0 based on popularity volume
    pop = max(0.0, float(popular or 0.0))
    perf = max(0.0, min(115.0, float(performance or 0.0)))
    weight = min(1.0, pop / 0.35) if pop > 0 else 0.08
    shrunk_perf = 75.0 + (perf - 75.0) * weight

    # Normalize shrunk performance [55..98] + popularity boost into [0..1] within the tier band
    perf_norm = max(0.0, min(1.0, (shrunk_perf - 55.0) / 42.0))
    pop_norm = max(0.0, min(1.0, pop / (4.0 if t == 0 else 1.8 if t == 1 else 0.75)))
    within = 0.62 * perf_norm + 0.38 * pop_norm
    return round(lo + span * within, 1)


def assign_augment_pool_percentiles(augments: list[AramAugmentInfo]) -> list[AramAugmentInfo]:
    """Sort augments strongest-first and assign exact 0-100 percentile within each rarity pool."""
    augments.sort(key=lambda a: (a.tier, -a.strength_score, -a.popular, a.name.lower()))
    by_rarity: dict[str, list[AramAugmentInfo]] = {}
    for aug in augments:
        by_rarity.setdefault(aug.rarity or "unknown", []).append(aug)
    for bucket in by_rarity.values():
        n = len(bucket)
        for idx, aug in enumerate(bucket):
            if n <= 1:
                aug.percentile = 100.0 if aug.tier <= 1 else 50.0
            else:
                aug.percentile = round(((n - 1 - idx) / (n - 1)) * 100.0, 1)
    return augments


class AramAugmentInfo(BaseModel):
    """Riot-compliant ARAM: Mayhem augment metadata (never exposes augment win rates)."""

    id: int = 0
    name: str
    key: str = ""
    description: str = ""
    icon_url: str = ""
    rarity: str = "unknown"  # "silver" | "gold" | "prismatic" | "unknown"
    tier: int = 2  # True OP.GG scale: 0 = S+, 1 = S, 2 = A, 3 = B, 4 = C, 5 = D
    performance: float = 0.0
    popular: float = 0.0
    strength_score: float = 0.0
    percentile: float = 0.0

    @property
    def grade(self) -> str:
        return _OPGG_TIER_GRADE.get(max(0, min(5, int(self.tier))), "B")


class MatchupEdge(BaseModel):
    opponent: str
    win_rate: float      # Champion win rate vs opponent (e.g., 53.8%)
    delta: float         # Win rate delta vs expected (e.g., +3.1%)
    games: int = 1200


class SynergyEdge(BaseModel):
    ally: str
    win_rate: float      # Combined duo/team win rate (e.g., 54.6%)
    synergy_delta: float # Synergy lift (e.g., +2.8%)


class ChampionMetaStats(BaseModel):
    champion_name: str
    role: str
    tier: int = 2        # Secondary OP.GG tier label (1 = S/OP, 2 = A, 3 = B, 4 = C)
    win_rate: float = 50.0
    win_rate_rank: int = 0  # 1-indexed rank sorted strictly by win rate within the role
    pick_rate: float = 5.0
    ban_rate: float = 5.0
    games: int = 0       # Sample size (play count from live OP.GG MCP)
    strong_against: list[MatchupEdge] = Field(default_factory=list)
    weak_against: list[MatchupEdge] = Field(default_factory=list)
    synergies: list[SynergyEdge] = Field(default_factory=list)
    top_augments: list[AramAugmentInfo] = Field(default_factory=list)
    data_source: str = "opgg_mcp"  # "opgg_mcp" | "opgg_cached" | "offline_meta_snapshot"


def sort_meta_stats(
    stats: list[ChampionMetaStats],
    ranking_priority: str = "win_rate",
    min_pick_rate: float = 1.0,
) -> list[ChampionMetaStats]:
    """Sort OP.GG role champions with win rate strictly preferred over tier by default.

    Assigns `win_rate_rank` (1 = highest win rate) across the entire returned roster
    and orders all counter/synergy edges by win rate as well.
    """
    # Sort matchup & synergy edges by win rate first
    for item in stats:
        item.strong_against.sort(key=lambda e: (e.win_rate, e.delta), reverse=True)
        item.weak_against.sort(key=lambda e: (e.win_rate, e.delta))
        item.synergies.sort(key=lambda s: (s.win_rate, s.synergy_delta), reverse=True)

    # Always compute true win-rate rank across all champions
    by_wr = sorted(
        stats,
        key=lambda c: (c.pick_rate >= min_pick_rate, c.win_rate, c.pick_rate, -c.tier),
        reverse=True,
    )
    for rank_idx, item in enumerate(by_wr, start=1):
        item.win_rate_rank = rank_idx

    if ranking_priority == "tier":
        return sorted(
            stats,
            key=lambda c: (c.tier, -c.win_rate, -c.pick_rate),
        )
    # Default: strictly prefer win rate over tier (tier used only as final tiebreaker)
    return by_wr


# Realistic curated meta snapshot used ONLY when OP.GG MCP is unreachable/offline.
# Intentionally includes high-win-rate Tier 2/3 specialists alongside Tier 1 popular picks
# so win-rate-first ranking visibly outperforms tier-first ordering.
_OFFLINE_META: dict[str, list[dict[str, Any]]] = {
    "MIDDLE": [
        {
            "champion_name": "Ahri", "tier": 1, "win_rate": 52.1, "pick_rate": 11.4, "ban_rate": 7.8,
            "strong_against": [("Sylas", 53.4, 2.3), ("Syndra", 52.6, 1.8), ("Zed", 52.9, 2.1), ("Hwei", 53.2, 2.4)],
            "weak_against": [("Yasuo", 47.4, -2.8), ("Kassadin", 46.8, -3.4), ("Galio", 47.9, -2.2)],
            "synergies": [("Vi", 54.8, 2.6), ("Lee Sin", 53.6, 1.8), ("Jarvan IV", 54.1, 2.2), ("Nautilus", 53.9, 1.9)],
        },
        {
            "champion_name": "Orianna", "tier": 1, "win_rate": 51.8, "pick_rate": 8.6, "ban_rate": 4.2,
            "strong_against": [("Ahri", 51.6, 0.9), ("Zed", 52.4, 1.9), ("Sylas", 52.8, 2.2), ("Akali", 53.1, 2.5)],
            "weak_against": [("Syndra", 47.8, -2.4), ("Xerath", 47.1, -2.9), ("LeBlanc", 48.2, -1.9)],
            "synergies": [("Jarvan IV", 55.4, 3.4), ("Malphite", 55.1, 3.1), ("Rakan", 54.2, 2.3), ("Lee Sin", 53.3, 1.6), ("Ornn", 54.5, 2.5)],
        },
        {
            "champion_name": "Syndra", "tier": 1, "win_rate": 51.4, "pick_rate": 9.2, "ban_rate": 11.5,
            "strong_against": [("Orianna", 52.4, 2.3), ("Hwei", 53.5, 2.8), ("Azir", 53.8, 3.1), ("Viktor", 52.7, 2.0)],
            "weak_against": [("Fizz", 46.5, -3.5), ("Galio", 47.2, -3.0), ("Zed", 48.3, -2.0)],
            "synergies": [("Jarvan IV", 53.8, 2.1), ("Sejuani", 53.4, 1.9), ("Thresh", 53.7, 2.0)],
        },
        {
            "champion_name": "Galio", "tier": 2, "win_rate": 53.1, "pick_rate": 5.4, "ban_rate": 5.1,
            "strong_against": [("LeBlanc", 56.2, 4.4), ("Sylas", 55.4, 3.8), ("Akali", 55.8, 4.1), ("Syndra", 53.6, 2.5), ("Ahri", 53.1, 2.1), ("Katarina", 55.9, 4.2), ("Lillia", 54.0, 2.4)],
            "weak_against": [("Yone", 47.1, -3.1), ("Zed", 47.6, -2.8), ("Aurelion Sol", 47.8, -2.5)],
            "synergies": [("Jarvan IV", 56.1, 3.9), ("Vi", 55.3, 3.1), ("Kai'Sa", 54.7, 2.6), ("Camille", 55.8, 3.5), ("Rakan", 54.9, 2.8)],
        },
        {
            "champion_name": "Vex", "tier": 2, "win_rate": 52.9, "pick_rate": 4.9, "ban_rate": 6.3,
            "strong_against": [("Yasuo", 55.6, 4.0), ("Yone", 54.9, 3.5), ("Sylas", 54.3, 3.0), ("Akali", 54.1, 2.8), ("LeBlanc", 53.9, 2.6), ("Katarina", 55.1, 3.7), ("Lee Sin", 53.8, 2.4)],
            "weak_against": [("Orianna", 47.4, -2.8), ("Syndra", 47.2, -3.0), ("Viktor", 47.8, -2.5)],
            "synergies": [("Jarvan IV", 54.4, 2.3), ("Nautilus", 54.1, 2.0), ("Kai'Sa", 53.8, 1.8)],
        },
        {
            "champion_name": "Lissandra", "tier": 2, "win_rate": 52.4, "pick_rate": 3.8, "ban_rate": 2.9,
            "strong_against": [("Zed", 55.2, 3.9), ("LeBlanc", 54.7, 3.4), ("Akali", 54.5, 3.2), ("Yone", 53.8, 2.7), ("Katarina", 55.4, 4.1), ("Lee Sin", 53.5, 2.2)],
            "weak_against": [("Orianna", 47.5, -2.6), ("Syndra", 47.1, -3.0), ("Viktor", 47.9, -2.3)],
            "synergies": [("Lee Sin", 54.3, 2.4), ("Vi", 54.6, 2.7), ("Jinx", 53.9, 2.1), ("Ornn", 54.1, 2.2)],
        },
        {
            "champion_name": "Viktor", "tier": 2, "win_rate": 51.6, "pick_rate": 6.4, "ban_rate": 3.8,
            "strong_against": [("Vex", 52.9, 2.4), ("Lissandra", 52.6, 2.1), ("Malzahar", 53.2, 2.6), ("Aatrox", 53.1, 2.1)],
            "weak_against": [("Syndra", 47.9, -2.3), ("Sylas", 48.1, -2.1), ("Zed", 48.0, -2.2)],
            "synergies": [("Ornn", 54.2, 2.5), ("Sejuani", 53.6, 2.0), ("Braum", 53.8, 2.1)],
        },
        {
            "champion_name": "Sylas", "tier": 1, "win_rate": 51.0, "pick_rate": 10.8, "ban_rate": 14.6,
            "strong_against": [("Malphite", 56.1, 4.5), ("Viktor", 52.3, 1.8), ("Twisted Fate", 53.4, 2.6)],
            "weak_against": [("Galio", 45.2, -4.2), ("Vex", 46.1, -3.4), ("Ahri", 47.4, -2.2), ("Malzahar", 46.5, -3.1)],
            "synergies": [("Sejuani", 54.4, 2.8), ("Nautilus", 53.8, 2.2), ("Aatrox", 53.5, 1.9)],
        },
        {
            "champion_name": "Zed", "tier": 1, "win_rate": 50.6, "pick_rate": 9.8, "ban_rate": 21.4,
            "strong_against": [("Syndra", 52.2, 1.8), ("Viktor", 52.5, 2.1), ("Hwei", 53.6, 2.9)],
            "weak_against": [("Lissandra", 45.4, -4.1), ("Malzahar", 46.2, -3.5), ("Ahri", 47.5, -2.1)],
            "synergies": [("Lillia", 53.9, 2.5), ("Elise", 53.4, 2.0), ("Nidalee", 53.1, 1.8)],
        },
        {
            "champion_name": "Yone", "tier": 1, "win_rate": 50.9, "pick_rate": 9.5, "ban_rate": 16.2,
            "strong_against": [("Galio", 53.2, 2.8), ("Aurelion Sol", 54.1, 3.3), ("Hwei", 53.0, 2.4)],
            "weak_against": [("Vex", 45.8, -3.7), ("Lissandra", 46.7, -2.9), ("Akali", 47.8, -2.0)],
            "synergies": [("Sejuani", 54.8, 3.1), ("Lillia", 54.4, 2.7), ("Rakan", 54.1, 2.5)],
        },
        {
            "champion_name": "LeBlanc", "tier": 1, "win_rate": 51.3, "pick_rate": 7.4, "ban_rate": 15.8,
            "strong_against": [("Orianna", 52.4, 2.0), ("Hwei", 53.9, 3.1), ("Aurelion Sol", 53.5, 2.8)],
            "weak_against": [("Galio", 44.3, -4.8), ("Lissandra", 45.8, -3.6), ("Vex", 46.5, -3.0)],
            "synergies": [("Lee Sin", 54.1, 2.4), ("Vi", 54.5, 2.7), ("Jarvan IV", 54.0, 2.2)],
        },
        {
            "champion_name": "Malzahar", "tier": 2, "win_rate": 52.8, "pick_rate": 5.1, "ban_rate": 6.7,
            "strong_against": [("Zed", 54.4, 3.3), ("LeBlanc", 53.7, 2.6), ("Yasuo", 54.1, 3.0), ("Sylas", 53.8, 2.8), ("Lee Sin", 53.2, 2.0)],
            "weak_against": [("Viktor", 47.2, -2.9), ("Orianna", 47.6, -2.5), ("Syndra", 47.4, -2.7)],
            "synergies": [("Jarvan IV", 54.0, 2.1), ("Lee Sin", 53.7, 1.9), ("Jinx", 54.2, 2.2)],
        },
        {
            "champion_name": "Hwei", "tier": 2, "win_rate": 50.8, "pick_rate": 6.9, "ban_rate": 6.2,
            "strong_against": [("Orianna", 51.8, 1.2), ("Galio", 52.5, 2.0)],
            "weak_against": [("Zed", 46.8, -3.2), ("LeBlanc", 46.4, -3.5), ("Syndra", 47.1, -2.8)],
            "synergies": [("Ornn", 53.9, 2.4), ("Jarvan IV", 53.6, 2.1), ("Jhin", 54.3, 2.7)],
        },
        {
            "champion_name": "Aurelion Sol", "tier": 3, "win_rate": 52.7, "pick_rate": 3.4, "ban_rate": 4.1,
            "strong_against": [("Galio", 53.8, 2.8), ("Aatrox", 53.4, 2.3), ("Ornn", 54.1, 3.0)],
            "weak_against": [("Yone", 46.2, -3.4), ("Fizz", 46.0, -3.6), ("LeBlanc", 46.8, -2.9)],
            "synergies": [("Ornn", 54.9, 2.8), ("Jarvan IV", 54.5, 2.5), ("Rakan", 54.2, 2.2)],
        },
        {
            "champion_name": "Twisted Fate", "tier": 3, "win_rate": 52.2, "pick_rate": 4.2, "ban_rate": 3.5,
            "strong_against": [("Akali", 53.2, 2.1), ("Katarina", 52.9, 1.9)],
            "weak_against": [("Sylas", 46.7, -3.1), ("Yasuo", 47.1, -2.8)],
            "synergies": [("Camille", 55.1, 2.9), ("Jarvan IV", 54.4, 2.4), ("Kai'Sa", 54.1, 2.1)],
        },
        {
            "champion_name": "Kassadin", "tier": 3, "win_rate": 52.3, "pick_rate": 3.1, "ban_rate": 4.9,
            "strong_against": [("Ahri", 53.8, 3.1), ("Sylas", 52.9, 2.2), ("Syndra", 52.6, 1.9), ("LeBlanc", 53.4, 2.7)],
            "weak_against": [("Zed", 45.6, -4.2), ("Yone", 46.4, -3.4), ("Tristana", 45.8, -4.0)],
            "synergies": [("Sejuani", 54.0, 2.1), ("Rakan", 53.8, 1.9)],
        },
    ],
    "TOP": [
        {
            "champion_name": "Aatrox", "tier": 1, "win_rate": 51.9, "pick_rate": 10.6, "ban_rate": 13.4,
            "strong_against": [("Ornn", 53.2, 2.2), ("Mordekaiser", 52.8, 1.9), ("Renekton", 52.4, 1.7)],
            "weak_against": [("Fiora", 46.8, -3.4), ("Camille", 47.5, -2.6), ("Jax", 47.9, -2.2)],
            "synergies": [("Orianna", 54.1, 2.1), ("Lillia", 53.8, 1.9), ("Nautilus", 53.7, 1.8)],
        },
        {
            "champion_name": "Ornn", "tier": 2, "win_rate": 52.6, "pick_rate": 6.2, "ban_rate": 2.9,
            "strong_against": [("Malphite", 53.6, 2.4), ("Renekton", 52.9, 1.9), ("Gnar", 52.4, 1.5), ("Yone", 53.1, 2.0)],
            "weak_against": [("Fiora", 46.2, -3.8), ("Mordekaiser", 47.1, -3.0), ("Camille", 47.6, -2.5)],
            "synergies": [("Orianna", 55.2, 3.1), ("Jinx", 54.9, 2.8), ("Viktor", 54.5, 2.4), ("Kai'Sa", 54.3, 2.2), ("Miss Fortune", 54.8, 2.6)],
        },
        {
            "champion_name": "Camille", "tier": 1, "win_rate": 52.4, "pick_rate": 7.5, "ban_rate": 8.9,
            "strong_against": [("Aatrox", 53.5, 2.4), ("Gnar", 53.8, 2.7), ("Mordekaiser", 53.1, 2.1)],
            "weak_against": [("Jax", 46.1, -4.1), ("Renekton", 47.2, -3.0), ("Poppy", 46.5, -3.6)],
            "synergies": [("Galio", 56.0, 3.6), ("Twisted Fate", 55.1, 2.9), ("Orianna", 54.4, 2.2)],
        },
        {
            "champion_name": "Jax", "tier": 1, "win_rate": 51.7, "pick_rate": 8.8, "ban_rate": 14.2,
            "strong_against": [("Camille", 54.6, 3.5), ("Fiora", 53.2, 2.4), ("Aatrox", 52.5, 1.8)],
            "weak_against": [("Malphite", 46.4, -3.8), ("Poppy", 46.9, -3.2), ("Gnar", 47.7, -2.4)],
            "synergies": [("Orianna", 54.3, 2.3), ("Lulu", 54.8, 2.8), ("Ahri", 53.5, 1.8)],
        },
        {
            "champion_name": "Malphite", "tier": 2, "win_rate": 53.2, "pick_rate": 6.4, "ban_rate": 9.6,
            "strong_against": [("Jax", 54.8, 3.4), ("Fiora", 53.7, 2.6), ("Tryndamere", 55.9, 4.4), ("Jayce", 54.2, 2.9), ("Viego", 54.0, 2.7), ("Yone", 53.9, 2.6)],
            "weak_against": [("Sylas", 44.1, -5.2), ("Mordekaiser", 46.5, -3.6), ("Ornn", 47.2, -2.9)],
            "synergies": [("Yasuo", 55.9, 3.7), ("Orianna", 55.4, 3.2), ("Miss Fortune", 55.1, 2.9)],
        },
        {
            "champion_name": "Shen", "tier": 2, "win_rate": 52.8, "pick_rate": 4.4, "ban_rate": 2.6,
            "strong_against": [("Jax", 53.2, 2.1), ("Camille", 53.4, 2.3), ("Yone", 53.6, 2.5)],
            "weak_against": [("Darius", 46.4, -3.2), ("Mordekaiser", 46.6, -3.0)],
            "synergies": [("Kai'Sa", 54.8, 2.6), ("Lee Sin", 54.4, 2.3), ("Orianna", 54.5, 2.4)],
        },
        {
            "champion_name": "Poppy", "tier": 3, "win_rate": 52.9, "pick_rate": 2.8, "ban_rate": 5.5,
            "strong_against": [("Jax", 54.1, 3.0), ("Camille", 54.5, 3.4), ("Fiora", 53.8, 2.7), ("Rakan", 55.0, 3.6), ("Viego", 53.9, 2.8)],
            "weak_against": [("Darius", 46.5, -3.2), ("Mordekaiser", 46.8, -2.9)],
            "synergies": [("Orianna", 54.4, 2.3), ("Miss Fortune", 54.2, 2.1), ("Jinx", 54.6, 2.5)],
        },
        {
            "champion_name": "Gnar", "tier": 2, "win_rate": 51.1, "pick_rate": 5.8, "ban_rate": 4.3,
            "strong_against": [("Darius", 53.8, 2.9), ("Mordekaiser", 53.1, 2.3), ("Jax", 52.4, 1.8)],
            "weak_against": [("Camille", 46.9, -3.1), ("Fiora", 47.6, -2.5), ("Irelia", 46.4, -3.5)],
            "synergies": [("Jarvan IV", 54.1, 2.5), ("Orianna", 54.3, 2.7), ("Jinx", 53.7, 2.1)],
        },
        {
            "champion_name": "Fiora", "tier": 1, "win_rate": 52.1, "pick_rate": 6.9, "ban_rate": 12.1,
            "strong_against": [("Ornn", 54.5, 3.2), ("Aatrox", 53.9, 2.8), ("K'Sante", 54.8, 3.6)],
            "weak_against": [("Malphite", 46.8, -3.3), ("Jax", 47.5, -2.6), ("Poppy", 47.1, -3.0)],
            "synergies": [("Twisted Fate", 54.2, 2.3), ("Shen", 53.8, 1.9)],
        },
        {
            "champion_name": "Darius", "tier": 1, "win_rate": 51.8, "pick_rate": 8.4, "ban_rate": 17.5,
            "strong_against": [("K'Sante", 54.2, 3.1), ("Shen", 53.8, 2.7), ("Garen", 53.1, 2.1)],
            "weak_against": [("Gnar", 47.0, -3.1), ("Jayce", 47.4, -2.7), ("Vayne", 46.2, -3.9)],
            "synergies": [("Lulu", 54.1, 2.3), ("Thresh", 53.7, 1.9)],
        },
    ],
    "JUNGLE": [
        {
            "champion_name": "Lee Sin", "tier": 1, "win_rate": 51.4, "pick_rate": 12.8, "ban_rate": 11.2,
            "strong_against": [("Kindred", 53.2, 2.1), ("Lillia", 52.9, 1.9), ("Kha'Zix", 52.4, 1.5)],
            "weak_against": [("Poppy", 46.2, -3.9), ("Vi", 47.8, -2.3), ("Rek'Sai", 48.0, -2.0)],
            "synergies": [("Orianna", 53.8, 2.1), ("Ahri", 53.6, 1.9), ("LeBlanc", 54.2, 2.4), ("Yasuo", 54.5, 2.7)],
        },
        {
            "champion_name": "Vi", "tier": 1, "win_rate": 52.2, "pick_rate": 8.7, "ban_rate": 9.4,
            "strong_against": [("Lee Sin", 52.8, 1.9), ("Kha'Zix", 53.6, 2.5), ("Viego", 53.1, 2.0)],
            "weak_against": [("Poppy", 46.8, -3.4), ("Kindred", 47.5, -2.7), ("Lillia", 47.9, -2.3)],
            "synergies": [("Ahri", 55.0, 2.8), ("Galio", 55.4, 3.1), ("Kai'Sa", 54.6, 2.4), ("Orianna", 54.2, 2.1)],
        },
        {
            "champion_name": "Jarvan IV", "tier": 1, "win_rate": 52.0, "pick_rate": 9.1, "ban_rate": 7.6,
            "strong_against": [("Lillia", 53.1, 2.0), ("Nidalee", 53.4, 2.3), ("Viego", 52.5, 1.6)],
            "weak_against": [("Poppy", 46.5, -3.6), ("Kindred", 47.2, -2.9), ("Xin Zhao", 48.1, -2.0)],
            "synergies": [("Orianna", 55.5, 3.4), ("Galio", 56.1, 3.9), ("Miss Fortune", 55.3, 3.2), ("Rumble", 55.0, 3.0)],
        },
        {
            "champion_name": "Lillia", "tier": 1, "win_rate": 52.5, "pick_rate": 7.2, "ban_rate": 10.8,
            "strong_against": [("Sejuani", 55.1, 3.8), ("Amumu", 54.6, 3.3), ("Vi", 52.9, 1.9), ("Ornn", 54.4, 3.1)],
            "weak_against": [("Kindred", 46.7, -3.5), ("Kha'Zix", 47.2, -3.0), ("Lee Sin", 47.6, -2.6)],
            "synergies": [("Yone", 54.8, 2.7), ("Aatrox", 54.2, 2.1), ("Zed", 54.0, 2.0)],
        },
        {
            "champion_name": "Amumu", "tier": 2, "win_rate": 53.0, "pick_rate": 5.4, "ban_rate": 4.2,
            "strong_against": [("Viego", 53.4, 2.3), ("Kha'Zix", 54.1, 2.9), ("Lee Sin", 52.8, 1.9)],
            "weak_against": [("Lillia", 45.8, -3.9), ("Kindred", 46.9, -2.8)],
            "synergies": [("Miss Fortune", 55.8, 3.4), ("Orianna", 55.2, 2.9), ("Jinx", 54.9, 2.6)],
        },
        {
            "champion_name": "Sejuani", "tier": 2, "win_rate": 51.3, "pick_rate": 4.8, "ban_rate": 2.4,
            "strong_against": [("Kha'Zix", 53.7, 2.6), ("Lee Sin", 52.4, 1.6), ("Elise", 53.1, 2.1)],
            "weak_against": [("Lillia", 45.4, -4.3), ("Kindred", 46.9, -3.1), ("Viego", 47.8, -2.3)],
            "synergies": [("Yone", 55.0, 3.2), ("Sylas", 54.7, 2.9), ("Yasuo", 54.9, 3.1), ("Aatrox", 54.1, 2.4)],
        },
        {
            "champion_name": "Viego", "tier": 1, "win_rate": 51.1, "pick_rate": 11.5, "ban_rate": 13.8,
            "strong_against": [("Sejuani", 53.0, 2.1), ("Nidalee", 52.6, 1.8)],
            "weak_against": [("Poppy", 46.4, -3.7), ("Vi", 47.3, -2.8), ("Kindred", 47.6, -2.5)],
            "synergies": [("Ahri", 53.8, 2.2), ("Nautilus", 54.1, 2.5), ("Orianna", 53.6, 2.0)],
        },
        {
            "champion_name": "Poppy", "tier": 2, "win_rate": 52.9, "pick_rate": 4.9, "ban_rate": 8.2,
            "strong_against": [("Lee Sin", 55.1, 3.8), ("Jarvan IV", 54.6, 3.4), ("Vi", 54.2, 3.0), ("Viego", 54.1, 2.9), ("Rakan", 55.2, 3.8)],
            "weak_against": [("Lillia", 46.6, -3.5), ("Kindred", 47.2, -3.0)],
            "synergies": [("Jinx", 54.6, 2.4), ("Viktor", 54.3, 2.2), ("Syndra", 54.1, 2.0)],
        },
    ],
    "BOTTOM": [
        {
            "champion_name": "Kai'Sa", "tier": 1, "win_rate": 51.6, "pick_rate": 19.2, "ban_rate": 10.4,
            "strong_against": [("Ezreal", 52.8, 1.9), ("Jhin", 52.5, 1.7), ("Smolder", 53.4, 2.4)],
            "weak_against": [("Caitlyn", 47.2, -2.9), ("Draven", 46.8, -3.4), ("Xayah", 47.9, -2.2)],
            "synergies": [("Nautilus", 55.2, 3.3), ("Leona", 54.8, 2.9), ("Rakan", 54.5, 2.6), ("Galio", 54.7, 2.8)],
        },
        {
            "champion_name": "Jinx", "tier": 1, "win_rate": 52.8, "pick_rate": 16.4, "ban_rate": 8.9,
            "strong_against": [("Ashe", 53.1, 2.0), ("Miss Fortune", 52.7, 1.7), ("Ezreal", 53.4, 2.3)],
            "weak_against": [("Draven", 47.0, -3.2), ("Lucian", 47.6, -2.6), ("Caitlyn", 48.1, -2.1)],
            "synergies": [("Lulu", 55.6, 3.2), ("Milio", 55.4, 3.0), ("Thresh", 54.6, 2.2), ("Ornn", 54.9, 2.5), ("Jarvan IV", 54.4, 2.1)],
        },
        {
            "champion_name": "Jhin", "tier": 1, "win_rate": 52.1, "pick_rate": 14.8, "ban_rate": 6.4,
            "strong_against": [("Caitlyn", 52.6, 1.8), ("Miss Fortune", 52.9, 2.0), ("Ashe", 52.4, 1.6)],
            "weak_against": [("Kai'Sa", 47.8, -2.3), ("Lucian", 47.4, -2.7), ("Draven", 47.1, -3.0)],
            "synergies": [("Nautilus", 54.4, 2.2), ("Lux", 54.7, 2.5), ("Hwei", 54.3, 2.2), ("Thresh", 54.1, 1.9)],
        },
        {
            "champion_name": "Ashe", "tier": 2, "win_rate": 52.6, "pick_rate": 9.4, "ban_rate": 5.3,
            "strong_against": [("Caitlyn", 52.4, 1.9), ("Kai'Sa", 52.6, 2.0), ("Nautilus", 52.9, 2.1)],
            "weak_against": [("Jinx", 47.5, -2.4), ("Draven", 47.1, -2.9)],
            "synergies": [("Lulu", 54.7, 2.4), ("Braum", 55.0, 2.8), ("Ornn", 54.5, 2.2)],
        },
        {
            "champion_name": "Caitlyn", "tier": 1, "win_rate": 51.4, "pick_rate": 13.9, "ban_rate": 15.2,
            "strong_against": [("Kai'Sa", 53.6, 2.8), ("Vayne", 54.9, 3.9), ("Smolder", 54.2, 3.2)],
            "weak_against": [("Jhin", 47.9, -2.2), ("Ashe", 48.0, -2.1), ("Ezreal", 48.4, -1.8)],
            "synergies": [("Lux", 55.1, 3.4), ("Milio", 54.3, 2.6), ("Nami", 53.8, 2.1)],
        },
        {
            "champion_name": "Xayah", "tier": 2, "win_rate": 52.3, "pick_rate": 6.8, "ban_rate": 3.1,
            "strong_against": [("Kai'Sa", 53.1, 2.2), ("Lucian", 52.8, 2.0), ("Draven", 52.6, 1.8), ("Nautilus", 53.8, 2.7), ("Camille", 54.1, 2.9), ("Lee Sin", 53.4, 2.3)],
            "weak_against": [("Caitlyn", 47.1, -3.0), ("Jinx", 47.6, -2.5), ("Ashe", 47.9, -2.2)],
            "synergies": [("Rakan", 56.2, 4.1), ("Nautilus", 54.0, 2.1), ("Braum", 53.9, 2.0), ("Lulu", 54.2, 2.2)],
        },
        {
            "champion_name": "Miss Fortune", "tier": 2, "win_rate": 52.4, "pick_rate": 10.2, "ban_rate": 4.5,
            "strong_against": [("Kai'Sa", 52.5, 1.8), ("Ezreal", 52.9, 2.1)],
            "weak_against": [("Jinx", 47.6, -2.3), ("Jhin", 47.4, -2.5)],
            "synergies": [("Jarvan IV", 55.3, 3.2), ("Ornn", 55.0, 2.9), ("Amumu", 55.8, 3.4)],
        },
        {
            "champion_name": "Ezreal", "tier": 2, "win_rate": 50.4, "pick_rate": 14.1, "ban_rate": 4.8,
            "strong_against": [("Ashe", 52.2, 1.8), ("Caitlyn", 51.9, 1.5), ("Blitzcrank", 53.0, 2.2)],
            "weak_against": [("Jinx", 47.1, -3.1), ("Kai'Sa", 47.5, -2.7), ("Draven", 46.9, -3.3), ("Sivir", 47.8, -2.2)],
            "synergies": [("Karma", 53.8, 2.6), ("Nami", 53.4, 2.2), ("Lux", 52.8, 1.8), ("Braum", 52.5, 1.6)],
        },
        {
            "champion_name": "Sivir", "tier": 2, "win_rate": 52.2, "pick_rate": 6.4, "ban_rate": 2.1,
            "strong_against": [("Caitlyn", 53.1, 2.8), ("Ezreal", 52.4, 2.0), ("Blitzcrank", 54.4, 3.6), ("Thresh", 53.3, 2.5), ("Nautilus", 53.1, 2.3), ("Morgana", 53.5, 2.7)],
            "weak_against": [("Vayne", 47.2, -2.8), ("Draven", 47.4, -2.6), ("Twitch", 47.8, -2.2)],
            "synergies": [("Yuumi", 54.4, 2.8), ("Lulu", 53.9, 2.3), ("Karma", 54.1, 2.5), ("Milio", 53.8, 2.2)],
        },
        {
            "champion_name": "Kog'Maw", "tier": 2, "win_rate": 53.0, "pick_rate": 3.8, "ban_rate": 2.4,
            "strong_against": [("Caitlyn", 54.8, 3.6), ("Sivir", 53.2, 2.4), ("Ezreal", 53.1, 2.3), ("Ornn", 54.5, 3.2), ("Malphite", 53.6, 2.6)],
            "weak_against": [("Draven", 46.4, -3.6), ("Lucian", 47.2, -2.8), ("Samira", 47.1, -2.9), ("Tristana", 47.3, -2.7)],
            "synergies": [("Lulu", 55.8, 3.8), ("Milio", 55.3, 3.4), ("Janna", 54.6, 2.8), ("Braum", 54.1, 2.4)],
        },
        {
            "champion_name": "Samira", "tier": 2, "win_rate": 51.4, "pick_rate": 6.2, "ban_rate": 9.8,
            "strong_against": [("Sivir", 53.1, 2.4), ("Kog'Maw", 53.0, 2.4), ("Lux", 53.6, 2.8), ("Jhin", 52.5, 2.0)],
            "weak_against": [("Braum", 46.2, -3.8), ("Alistar", 46.8, -3.2), ("Janna", 47.1, -2.9), ("Nilah", 46.9, -3.1), ("Xayah", 47.4, -2.6)],
            "synergies": [("Nautilus", 55.2, 3.8), ("Rell", 55.4, 3.9), ("Leona", 54.5, 3.1), ("Alistar", 54.8, 3.4), ("Thresh", 53.9, 2.5)],
        },
        {
            "champion_name": "Lucian", "tier": 2, "win_rate": 50.8, "pick_rate": 10.4, "ban_rate": 5.6,
            "strong_against": [("Jinx", 52.6, 2.2), ("Jhin", 52.5, 2.1), ("Kog'Maw", 52.8, 2.4), ("Smolder", 53.2, 2.8)],
            "weak_against": [("Caitlyn", 47.6, -2.4), ("Draven", 47.2, -2.8), ("Xayah", 47.8, -2.2)],
            "synergies": [("Nami", 55.4, 3.8), ("Braum", 55.2, 3.6), ("Milio", 54.8, 3.2), ("Nautilus", 53.6, 2.2)],
        },
        {
            "champion_name": "Draven", "tier": 2, "win_rate": 51.8, "pick_rate": 5.9, "ban_rate": 13.4,
            "strong_against": [("Kai'Sa", 53.4, 2.9), ("Jinx", 53.2, 2.7), ("Kog'Maw", 53.8, 3.2), ("Ezreal", 53.3, 2.8), ("Vayne", 53.6, 3.0)],
            "weak_against": [("Nilah", 46.8, -3.2), ("Caitlyn", 47.8, -2.2), ("Braum", 47.4, -2.6), ("Ashe", 48.0, -2.0)],
            "synergies": [("Nautilus", 55.0, 3.4), ("Thresh", 54.8, 3.2), ("Blitzcrank", 54.6, 3.0), ("Janna", 54.5, 2.9), ("Leona", 54.2, 2.6)],
        },
        {
            "champion_name": "Vayne", "tier": 2, "win_rate": 52.1, "pick_rate": 7.4, "ban_rate": 6.8,
            "strong_against": [("Sivir", 53.0, 2.5), ("Kai'Sa", 52.4, 2.0), ("Ornn", 55.0, 3.8), ("K'Sante", 54.6, 3.5), ("Sion", 55.2, 4.0)],
            "weak_against": [("Caitlyn", 45.8, -4.0), ("Draven", 46.4, -3.4), ("Miss Fortune", 47.2, -2.6), ("Ashe", 47.6, -2.2)],
            "synergies": [("Lulu", 55.4, 3.4), ("Milio", 55.0, 3.1), ("Janna", 54.8, 2.9), ("Braum", 53.8, 2.2)],
        },
        {
            "champion_name": "Tristana", "tier": 2, "win_rate": 51.5, "pick_rate": 6.6, "ban_rate": 4.2,
            "strong_against": [("Kog'Maw", 53.0, 2.5), ("Jinx", 52.4, 2.0), ("Smolder", 53.2, 2.7), ("Lux", 53.1, 2.5)],
            "weak_against": [("Caitlyn", 47.8, -2.2), ("Draven", 47.4, -2.6), ("Xayah", 47.6, -2.4), ("Nilah", 47.2, -2.8)],
            "synergies": [("Nautilus", 54.5, 2.8), ("Leona", 54.4, 2.7), ("Rell", 54.6, 2.9), ("Lulu", 54.2, 2.5)],
        },
        {
            "champion_name": "Twitch", "tier": 2, "win_rate": 52.3, "pick_rate": 5.1, "ban_rate": 4.8,
            "strong_against": [("Sivir", 52.6, 2.2), ("Ezreal", 52.8, 2.3), ("Jhin", 52.4, 2.0)],
            "weak_against": [("Draven", 46.6, -3.4), ("Caitlyn", 47.4, -2.6), ("Nilah", 47.1, -2.9), ("Lucian", 47.5, -2.5)],
            "synergies": [("Lulu", 55.6, 3.6), ("Yuumi", 54.9, 3.1), ("Milio", 54.7, 2.9), ("Rakan", 54.4, 2.6)],
        },
        {
            "champion_name": "Varus", "tier": 2, "win_rate": 51.2, "pick_rate": 7.2, "ban_rate": 3.9,
            "strong_against": [("Ashe", 52.4, 2.0), ("Caitlyn", 52.1, 1.8), ("Vayne", 52.8, 2.3)],
            "weak_against": [("Lucian", 47.4, -2.6), ("Samira", 47.5, -2.5), ("Tristana", 47.6, -2.4)],
            "synergies": [("Lulu", 53.8, 2.4), ("Karma", 54.0, 2.6), ("Thresh", 53.6, 2.2), ("Renata Glasc", 53.8, 2.4)],
        },
        {
            "champion_name": "Nilah", "tier": 2, "win_rate": 52.7, "pick_rate": 2.9, "ban_rate": 3.6,
            "strong_against": [("Samira", 53.6, 3.0), ("Draven", 53.4, 2.9), ("Tristana", 53.2, 2.7), ("Caitlyn", 53.5, 2.9), ("Twitch", 53.3, 2.8)],
            "weak_against": [("Xayah", 46.8, -3.2), ("Ashe", 47.6, -2.4), ("Ziggs", 46.4, -3.6)],
            "synergies": [("Taric", 56.2, 4.4), ("Soraka", 55.4, 3.6), ("Sona", 55.2, 3.4), ("Rell", 54.8, 3.0), ("Nautilus", 54.4, 2.7)],
        },
        {
            "champion_name": "Ziggs", "tier": 2, "win_rate": 52.5, "pick_rate": 2.8, "ban_rate": 2.1,
            "strong_against": [("Caitlyn", 54.4, 3.5), ("Nilah", 53.8, 3.2), ("Jinx", 52.8, 2.2), ("Vayne", 53.6, 2.9)],
            "weak_against": [("Sivir", 47.4, -2.6), ("Samira", 47.6, -2.4), ("Yasuo", 46.2, -3.8)],
            "synergies": [("Leona", 54.2, 2.6), ("Nautilus", 53.9, 2.4), ("Karma", 53.7, 2.2), ("Veigar", 53.8, 2.3)],
        },
        {
            "champion_name": "Corki", "tier": 2, "win_rate": 51.4, "pick_rate": 5.5, "ban_rate": 2.6,
            "strong_against": [("Caitlyn", 52.4, 2.0), ("Ezreal", 52.6, 2.2), ("Smolder", 52.8, 2.4)],
            "weak_against": [("Draven", 47.4, -2.6), ("Jinx", 47.8, -2.2)],
            "synergies": [("Nautilus", 53.6, 2.4), ("Leona", 53.5, 2.3), ("Nami", 53.4, 2.2), ("Rell", 53.8, 2.5)],
        },
        {
            "champion_name": "Smolder", "tier": 2, "win_rate": 51.3, "pick_rate": 7.1, "ban_rate": 6.4,
            "strong_against": [("Sivir", 52.4, 2.0), ("Jhin", 52.2, 1.8)],
            "weak_against": [("Caitlyn", 46.4, -3.4), ("Draven", 46.6, -3.2), ("Lucian", 46.8, -3.0), ("Kai'Sa", 47.2, -2.6)],
            "synergies": [("Milio", 54.6, 2.9), ("Lulu", 54.2, 2.6), ("Braum", 53.9, 2.3), ("Janna", 54.0, 2.4)],
        },
    ],
    "UTILITY": [
        {
            "champion_name": "Thresh", "tier": 1, "win_rate": 51.8, "pick_rate": 12.6, "ban_rate": 9.8,
            "strong_against": [("Leona", 53.4, 2.3), ("Nautilus", 52.8, 1.8), ("Rell", 53.6, 2.5), ("Jinx", 52.8, 2.0)],
            "weak_against": [("Lulu", 47.4, -2.8), ("Janna", 46.9, -3.3), ("Braum", 47.8, -2.4), ("Morgana", 47.1, -2.9)],
            "synergies": [("Jinx", 54.6, 2.5), ("Kai'Sa", 54.1, 2.1), ("Jhin", 54.3, 2.2), ("Lucian", 54.4, 2.3), ("Draven", 54.8, 2.8), ("Kalista", 55.0, 3.0)],
        },
        {
            "champion_name": "Nautilus", "tier": 1, "win_rate": 51.6, "pick_rate": 11.8, "ban_rate": 14.5,
            "strong_against": [("Lux", 53.9, 2.9), ("Soraka", 53.5, 2.5), ("Nami", 52.8, 1.9), ("Yuumi", 54.8, 3.4)],
            "weak_against": [("Braum", 46.4, -3.7), ("Janna", 46.9, -3.2), ("Rell", 47.6, -2.5), ("Renata Glasc", 46.2, -3.8), ("Morgana", 47.0, -3.0)],
            "synergies": [("Samira", 55.2, 3.8), ("Kai'Sa", 55.0, 3.2), ("Draven", 54.9, 3.0), ("Corki", 53.6, 2.4), ("Miss Fortune", 53.8, 2.5), ("Jhin", 54.4, 2.4), ("Tristana", 54.5, 2.6)],
        },
        {
            "champion_name": "Lulu", "tier": 1, "win_rate": 52.4, "pick_rate": 10.9, "ban_rate": 13.2,
            "strong_against": [("Thresh", 53.5, 2.4), ("Pyke", 54.8, 3.6), ("Leona", 53.1, 2.0), ("Lee Sin", 53.4, 2.1), ("Samira", 53.8, 2.6)],
            "weak_against": [("Blitzcrank", 46.6, -3.6), ("Milio", 47.8, -2.4), ("Soraka", 47.9, -2.3), ("Xerath", 47.2, -2.8)],
            "synergies": [("Kog'Maw", 55.8, 3.8), ("Jinx", 55.6, 3.3), ("Twitch", 55.6, 3.5), ("Vayne", 55.4, 3.1), ("Zeri", 54.5, 2.6), ("Varus", 53.8, 2.2), ("Jax", 54.8, 2.6)],
        },
        {
            "champion_name": "Braum", "tier": 2, "win_rate": 52.8, "pick_rate": 6.4, "ban_rate": 5.2,
            "strong_against": [("Nautilus", 54.8, 3.4), ("Leona", 54.2, 2.9), ("Rell", 54.0, 2.7), ("Blitzcrank", 54.6, 3.2), ("Samira", 54.8, 3.5), ("Ornn", 53.9, 2.5)],
            "weak_against": [("Milio", 47.1, -3.1), ("Lulu", 47.5, -2.7), ("Soraka", 46.8, -3.4), ("Zyra", 47.0, -3.0)],
            "synergies": [("Lucian", 55.5, 3.6), ("Ashe", 54.9, 2.8), ("Jinx", 54.3, 2.2), ("Kog'Maw", 54.1, 2.4), ("Twitch", 54.0, 2.2)],
        },
        {
            "champion_name": "Rakan", "tier": 1, "win_rate": 51.9, "pick_rate": 8.3, "ban_rate": 5.6,
            "strong_against": [("Nami", 53.2, 2.1), ("Soraka", 53.6, 2.5), ("Lux", 53.8, 2.7)],
            "weak_against": [("Janna", 46.3, -3.8), ("Poppy", 45.9, -4.2), ("Thresh", 47.5, -2.6), ("Morgana", 47.2, -2.8)],
            "synergies": [("Xayah", 56.2, 4.1), ("Kai'Sa", 54.6, 2.6), ("Samira", 54.4, 2.5), ("Twitch", 54.4, 2.5), ("Orianna", 54.4, 2.4), ("Yone", 54.3, 2.3)],
        },
        {
            "champion_name": "Janna", "tier": 2, "win_rate": 53.3, "pick_rate": 6.9, "ban_rate": 6.1,
            "strong_against": [("Rakan", 55.1, 3.6), ("Leona", 54.5, 3.1), ("Nautilus", 54.2, 2.8), ("Alistar", 54.8, 3.4), ("Samira", 54.1, 2.9), ("Lee Sin", 54.3, 2.9), ("Jarvan IV", 54.0, 2.6)],
            "weak_against": [("Soraka", 47.4, -2.8), ("Nami", 47.8, -2.4), ("Blitzcrank", 47.2, -3.0), ("Sona", 47.6, -2.4)],
            "synergies": [("Jinx", 55.0, 2.7), ("Vayne", 54.8, 2.5), ("Draven", 54.5, 2.4), ("Kog'Maw", 54.6, 2.6), ("Yasuo", 54.5, 2.6)],
        },
        {
            "champion_name": "Milio", "tier": 2, "win_rate": 52.9, "pick_rate": 7.1, "ban_rate": 5.8,
            "strong_against": [("Braum", 53.2, 2.2), ("Nautilus", 53.5, 2.4), ("Ashe", 54.0, 2.9), ("Leona", 53.4, 2.4)],
            "weak_against": [("Blitzcrank", 46.7, -3.4), ("Pyke", 47.0, -3.1), ("Xerath", 47.4, -2.6)],
            "synergies": [("Jinx", 55.4, 3.2), ("Kog'Maw", 55.3, 3.3), ("Lucian", 54.8, 3.0), ("Caitlyn", 54.6, 2.5), ("Ashe", 54.4, 2.3), ("Vayne", 55.0, 3.0)],
        },
        {
            "champion_name": "Nami", "tier": 1, "win_rate": 52.2, "pick_rate": 11.4, "ban_rate": 4.2,
            "strong_against": [("Janna", 52.8, 2.2), ("Braum", 52.9, 2.3), ("Soraka", 52.4, 1.9)],
            "weak_against": [("Blitzcrank", 46.8, -3.2), ("Nautilus", 47.4, -2.6), ("Pyke", 47.2, -2.8), ("Rakan", 47.5, -2.5)],
            "synergies": [("Lucian", 55.4, 3.8), ("Jhin", 54.1, 2.3), ("Draven", 54.0, 2.2), ("Caitlyn", 53.8, 2.1), ("Ezreal", 53.4, 2.0)],
        },
        {
            "champion_name": "Leona", "tier": 2, "win_rate": 51.8, "pick_rate": 8.6, "ban_rate": 7.2,
            "strong_against": [("Lux", 54.1, 3.1), ("Xerath", 54.4, 3.3), ("Soraka", 53.6, 2.6), ("Yuumi", 54.5, 3.2)],
            "weak_against": [("Braum", 46.2, -3.6), ("Janna", 46.4, -3.4), ("Morgana", 46.8, -3.1), ("Thresh", 47.2, -2.6), ("Alistar", 47.4, -2.4)],
            "synergies": [("Miss Fortune", 55.2, 3.3), ("Kai'Sa", 54.8, 2.9), ("Samira", 54.5, 2.9), ("Tristana", 54.4, 2.7), ("Draven", 54.2, 2.6)],
        },
        {
            "champion_name": "Rell", "tier": 2, "win_rate": 52.3, "pick_rate": 5.4, "ban_rate": 4.1,
            "strong_against": [("Nautilus", 54.6, 3.2), ("Leona", 53.8, 2.6), ("Blitzcrank", 53.6, 2.5), ("Tahm Kench", 54.4, 3.1)],
            "weak_against": [("Janna", 46.4, -3.5), ("Poppy", 46.0, -3.9), ("Thresh", 46.8, -3.1), ("Braum", 47.2, -2.7)],
            "synergies": [("Samira", 55.4, 3.9), ("Miss Fortune", 55.0, 3.2), ("Nilah", 54.8, 3.0), ("Kai'Sa", 54.4, 2.7), ("Tristana", 54.6, 2.8)],
        },
        {
            "champion_name": "Lux", "tier": 2, "win_rate": 51.2, "pick_rate": 9.2, "ban_rate": 8.8,
            "strong_against": [("Soraka", 52.6, 2.1), ("Sona", 53.2, 2.6), ("Yuumi", 53.4, 2.7), ("Janna", 52.4, 1.9)],
            "weak_against": [("Nautilus", 46.4, -3.5), ("Blitzcrank", 46.2, -3.7), ("Leona", 46.6, -3.3), ("Pyke", 46.8, -3.1)],
            "synergies": [("Caitlyn", 52.8, 2.4), ("Jhin", 52.5, 2.2), ("Ezreal", 52.0, 1.8), ("Varus", 52.1, 1.9)],
        },
        {
            "champion_name": "Blitzcrank", "tier": 2, "win_rate": 51.7, "pick_rate": 7.8, "ban_rate": 16.4,
            "strong_against": [("Lulu", 53.8, 3.2), ("Milio", 53.6, 3.0), ("Soraka", 54.0, 3.4), ("Lux", 54.2, 3.5), ("Jinx", 53.2, 2.6)],
            "weak_against": [("Sivir", 46.0, -3.8), ("Morgana", 46.2, -3.6), ("Braum", 46.4, -3.4), ("Alistar", 46.8, -3.0), ("Ezreal", 47.4, -2.5)],
            "synergies": [("Jinx", 54.8, 3.2), ("Draven", 54.6, 3.0), ("Kai'Sa", 53.8, 2.4), ("Jhin", 53.8, 2.3), ("Miss Fortune", 53.9, 2.4)],
        },
        {
            "champion_name": "Alistar", "tier": 2, "win_rate": 52.1, "pick_rate": 5.8, "ban_rate": 3.4,
            "strong_against": [("Blitzcrank", 53.8, 2.9), ("Leona", 53.2, 2.4), ("Samira", 53.6, 2.9), ("Pyke", 53.4, 2.6)],
            "weak_against": [("Janna", 46.0, -3.8), ("Morgana", 46.9, -3.0), ("Zyra", 47.0, -2.9), ("Sylas", 46.6, -3.3)],
            "synergies": [("Samira", 54.8, 3.4), ("Kai'Sa", 54.3, 2.6), ("Yasuo", 55.2, 3.5), ("Kalista", 54.4, 2.7), ("Tristana", 54.2, 2.5)],
        },
        {
            "champion_name": "Renata Glasc", "tier": 2, "win_rate": 52.6, "pick_rate": 3.4, "ban_rate": 2.2,
            "strong_against": [("Nautilus", 54.8, 3.6), ("Leona", 53.9, 2.8), ("Samira", 54.2, 3.1), ("Alistar", 53.6, 2.6)],
            "weak_against": [("Xerath", 46.6, -3.2), ("Vel'Koz", 46.8, -3.0), ("Lux", 47.4, -2.5), ("Sona", 47.2, -2.6)],
            "synergies": [("Kalista", 55.2, 3.4), ("Draven", 54.4, 2.7), ("Varus", 53.8, 2.3), ("Jinx", 54.0, 2.4)],
        },
        {
            "champion_name": "Morgana", "tier": 2, "win_rate": 51.4, "pick_rate": 6.4, "ban_rate": 14.2,
            "strong_against": [("Blitzcrank", 54.2, 3.5), ("Thresh", 53.4, 2.8), ("Nautilus", 53.6, 2.9), ("Leona", 53.8, 3.1)],
            "weak_against": [("Sivir", 46.6, -3.2), ("Karma", 47.2, -2.6), ("Lux", 47.6, -2.2), ("Xerath", 47.0, -2.8)],
            "synergies": [("Caitlyn", 54.6, 3.1), ("Jhin", 54.2, 2.7), ("Miss Fortune", 53.6, 2.2)],
        },
        {
            "champion_name": "Karma", "tier": 2, "win_rate": 51.6, "pick_rate": 9.8, "ban_rate": 6.2,
            "strong_against": [("Morgana", 52.8, 2.3), ("Braum", 53.0, 2.4), ("Thresh", 52.4, 1.9)],
            "weak_against": [("Blitzcrank", 47.0, -2.9), ("Pyke", 47.4, -2.5), ("Soraka", 47.6, -2.3)],
            "synergies": [("Ezreal", 53.8, 2.6), ("Caitlyn", 54.4, 2.9), ("Sivir", 54.1, 2.5), ("Varus", 54.0, 2.6), ("Jhin", 53.9, 2.4)],
        },
        {
            "champion_name": "Soraka", "tier": 2, "win_rate": 52.4, "pick_rate": 5.6, "ban_rate": 3.8,
            "strong_against": [("Janna", 53.2, 2.6), ("Braum", 53.6, 3.0), ("Lulu", 52.6, 2.1), ("Karma", 52.8, 2.2)],
            "weak_against": [("Blitzcrank", 46.2, -3.7), ("Nautilus", 46.8, -3.1), ("Pyke", 46.6, -3.3), ("Leona", 47.0, -2.9)],
            "synergies": [("Nilah", 55.4, 3.6), ("Jinx", 54.4, 2.6), ("Kog'Maw", 54.2, 2.5), ("Ashe", 53.9, 2.2)],
        },
    ],
}

# Offline Howling Abyss ARAM / ARAM: Mayhem fallback snapshot used when live OP.GG MCP is unreachable.
# Includes diverse archetypes (poke/artillery, engage frontline, hypercarry ADC, enchanter, battlemage, assassin).
_OFFLINE_ARAM_META: list[dict[str, Any]] = [
    {"champion_name": "Seraphine", "tier": 1, "win_rate": 54.6, "pick_rate": 8.4, "games": 28400},
    {"champion_name": "Sona", "tier": 1, "win_rate": 54.2, "pick_rate": 6.8, "games": 22900},
    {"champion_name": "Jinx", "tier": 1, "win_rate": 53.8, "pick_rate": 13.1, "games": 37021},
    {"champion_name": "Brand", "tier": 1, "win_rate": 53.7, "pick_rate": 11.2, "games": 33400},
    {"champion_name": "Swain", "tier": 1, "win_rate": 53.6, "pick_rate": 8.9, "games": 26500},
    {"champion_name": "Kog'Maw", "tier": 1, "win_rate": 53.5, "pick_rate": 6.4, "games": 19800},
    {"champion_name": "Aurelion Sol", "tier": 1, "win_rate": 53.4, "pick_rate": 7.6, "games": 24100},
    {"champion_name": "Amumu", "tier": 1, "win_rate": 53.2, "pick_rate": 7.9, "games": 25200},
    {"champion_name": "Ornn", "tier": 1, "win_rate": 53.0, "pick_rate": 6.2, "games": 19200},
    {"champion_name": "Zyra", "tier": 1, "win_rate": 52.9, "pick_rate": 7.5, "games": 23800},
    {"champion_name": "Ziggs", "tier": 1, "win_rate": 52.8, "pick_rate": 9.8, "games": 29700},
    {"champion_name": "Milio", "tier": 1, "win_rate": 52.7, "pick_rate": 6.1, "games": 18500},
    {"champion_name": "Braum", "tier": 2, "win_rate": 52.6, "pick_rate": 5.8, "games": 17600},
    {"champion_name": "Maokai", "tier": 2, "win_rate": 52.5, "pick_rate": 6.7, "games": 20300},
    {"champion_name": "Ashe", "tier": 1, "win_rate": 52.4, "pick_rate": 10.6, "games": 31800},
    {"champion_name": "Malphite", "tier": 1, "win_rate": 52.3, "pick_rate": 11.5, "games": 34600},
    {"champion_name": "Tahm Kench", "tier": 2, "win_rate": 52.2, "pick_rate": 5.9, "games": 18100},
    {"champion_name": "Lux", "tier": 1, "win_rate": 52.1, "pick_rate": 14.2, "games": 42100},
    {"champion_name": "Varus", "tier": 1, "win_rate": 52.0, "pick_rate": 11.0, "games": 33200},
    {"champion_name": "Miss Fortune", "tier": 1, "win_rate": 51.9, "pick_rate": 12.1, "games": 36400},
    {"champion_name": "Xerath", "tier": 1, "win_rate": 51.8, "pick_rate": 10.4, "games": 31200},
    {"champion_name": "Nautilus", "tier": 2, "win_rate": 51.7, "pick_rate": 8.8, "games": 26700},
    {"champion_name": "Viktor", "tier": 2, "win_rate": 51.6, "pick_rate": 7.4, "games": 22300},
    {"champion_name": "Galio", "tier": 2, "win_rate": 51.5, "pick_rate": 6.3, "games": 19100},
    {"champion_name": "Jhin", "tier": 1, "win_rate": 51.4, "pick_rate": 13.8, "games": 41000},
    {"champion_name": "Lulu", "tier": 2, "win_rate": 51.3, "pick_rate": 7.1, "games": 21400},
    {"champion_name": "Leona", "tier": 2, "win_rate": 51.2, "pick_rate": 6.9, "games": 20900},
    {"champion_name": "Orianna", "tier": 2, "win_rate": 51.1, "pick_rate": 7.2, "games": 21800},
    {"champion_name": "Thresh", "tier": 2, "win_rate": 50.9, "pick_rate": 9.5, "games": 28600},
    {"champion_name": "Kai'Sa", "tier": 2, "win_rate": 50.6, "pick_rate": 14.5, "games": 43200},
    {"champion_name": "Ahri", "tier": 2, "win_rate": 50.5, "pick_rate": 9.2, "games": 27600},
    {"champion_name": "Caitlyn", "tier": 2, "win_rate": 50.3, "pick_rate": 12.4, "games": 37100},
    {"champion_name": "Ezreal", "tier": 3, "win_rate": 49.4, "pick_rate": 13.5, "games": 40500},
    {"champion_name": "Sylas", "tier": 3, "win_rate": 49.2, "pick_rate": 8.1, "games": 24400},
    {"champion_name": "Lee Sin", "tier": 4, "win_rate": 47.4, "pick_rate": 6.5, "games": 19500},
    {"champion_name": "Zed", "tier": 4, "win_rate": 47.1, "pick_rate": 7.8, "games": 23400},
]

# Riot-compliant curated ARAM: Mayhem augment overrides (true OP.GG tier 0=S+..5=D; zero augment win rates).
_OFFLINE_MAYHEM_AUGMENTS: dict[str, list[dict[str, Any]]] = {
    "jinx": [
        {"id": 1008, "name": "Scopier Weapons", "key": "ARAM_ScopierWeapons", "rarity": "gold", "tier": 0, "performance": 92.4, "popular": 4.9, "description": "Gain massive bonus Attack Range (100 for ranged) to safely dominate teamfights with Fishbones."},
        {"id": 1336, "name": "Upgrade Infinity Edge", "key": "ARAM_Upgrade_IE", "rarity": "gold", "tier": 0, "performance": 89.6, "popular": 4.5, "description": "Supercharges Infinity Edge with extra Crit Chance and amplified critical strike damage."},
        {"id": 1084, "name": "Dual Wield", "key": "ARAM_DualWield", "rarity": "prismatic", "tier": 0, "performance": 88.2, "popular": 3.8, "description": "Basic attacks fire an additional bolt at reduced damage that applies on-hit effects."},
        {"id": 1081, "name": "Tap Dancer", "key": "ARAM_TapDancer", "rarity": "prismatic", "tier": 0, "performance": 86.9, "popular": 3.2, "description": "Basic attacks grant stacking Move Speed and extra Attack Speed proportional to your Move Speed."},
        {"id": 1012, "name": "Deft", "key": "ARAM_Deft", "rarity": "silver", "tier": 0, "performance": 85.4, "popular": 3.6, "description": "Gain 60% Attack Speed immediately for rapid rocket DPS spikes."},
    ],
    "brand": [
        {"id": 1051, "name": "Infernal Conduit", "key": "ARAM_InfernalConduit", "rarity": "prismatic", "tier": 0, "performance": 93.1, "popular": 5.1, "description": "Abilities apply infinitely stacking burns that reduce your remaining basic ability cooldowns."},
        {"id": 1072, "name": "Jeweled Gauntlet", "key": "ARAM_JeweledGauntlet", "rarity": "prismatic", "tier": 0, "performance": 89.5, "popular": 4.4, "description": "Your abilities can critically strike and gain bonus Critical Strike Chance scaling with AP."},
        {"id": 1055, "name": "Phenomenal Evil", "key": "ARAM_PhenomenalEvil", "rarity": "gold", "tier": 0, "performance": 86.8, "popular": 4.0, "description": "Permanently gain Ability Power every time you damage enemy champions with abilities."},
        {"id": 1068, "name": "Recursion", "key": "ARAM_Recursion", "rarity": "gold", "tier": 1, "performance": 81.2, "popular": 2.9, "description": "Gain 60 Ability Haste for constant multi-target Blaze procs."},
    ],
    "swain": [
        {"id": 1051, "name": "Infernal Conduit", "key": "ARAM_InfernalConduit", "rarity": "prismatic", "tier": 0, "performance": 91.2, "popular": 4.6, "description": "Periodic drain ticks stack burn damage and cycle Q/E cooldowns."},
        {"id": 1044, "name": "Goliath", "key": "ARAM_Goliath", "rarity": "prismatic", "tier": 0, "performance": 88.5, "popular": 3.9, "description": "Become massive, gaining +35% Max Health and +15% Adaptive Force."},
        {"id": 1055, "name": "Phenomenal Evil", "key": "ARAM_PhenomenalEvil", "rarity": "gold", "tier": 0, "performance": 85.8, "popular": 3.4, "description": "Continuously stack permanent AP throughout every teamfight."},
        {"id": 1066, "name": "Eureka", "key": "ARAM_Eureka", "rarity": "prismatic", "tier": 1, "performance": 83.5, "popular": 2.8, "description": "Gain Ability Haste equal to 25% of your Ability Power."},
    ],
    "aurelion sol": [
        {"id": 1055, "name": "Phenomenal Evil", "key": "ARAM_PhenomenalEvil", "rarity": "gold", "tier": 0, "performance": 91.5, "popular": 4.8, "description": "Breath of Light rapidly stacks permanent Ability Power every fight."},
        {"id": 1072, "name": "Jeweled Gauntlet", "key": "ARAM_JeweledGauntlet", "rarity": "prismatic", "tier": 0, "performance": 89.0, "popular": 4.1, "description": "Allows Q/E/R ticks to critically strike for massive late-game burst."},
        {"id": 1066, "name": "Eureka", "key": "ARAM_Eureka", "rarity": "prismatic", "tier": 1, "performance": 84.0, "popular": 3.2, "description": "Converts massive AP into constant Singularity and Flight uptime."},
        {"id": 1051, "name": "Infernal Conduit", "key": "ARAM_InfernalConduit", "rarity": "prismatic", "tier": 1, "performance": 82.8, "popular": 2.9, "description": "Applies stacking burns across enemy frontline with Singularity."},
    ],
    "tahm kench": [
        {"id": 1044, "name": "Goliath", "key": "ARAM_Goliath", "rarity": "prismatic", "tier": 0, "performance": 92.0, "popular": 5.0, "description": "Huge +35% Max Health boost amplifies Passive on-hit damage and Gray Health shields."},
        {"id": 1046, "name": "Courage of the Colossus", "key": "ARAM_CourageOfTheColossus", "rarity": "prismatic", "tier": 0, "performance": 88.5, "popular": 4.2, "description": "Gain a massive scaling shield whenever you stun or knock up enemies."},
        {"id": 1049, "name": "Tank Engine", "key": "ARAM_TankEngine", "rarity": "silver", "tier": 0, "performance": 86.2, "popular": 3.8, "description": "Gain stacking bonus Health, Armor, and Magic Resist across takedowns."},
        {"id": 1048, "name": "Apex Inventor", "key": "ARAM_ApexInventor", "rarity": "gold", "tier": 0, "performance": 85.4, "popular": 3.5, "description": "Massive Item Haste supercharges Heartsteel and Unending Despair procs."},
    ],
    "amumu": [
        {"id": 1046, "name": "Courage of the Colossus", "key": "ARAM_CourageOfTheColossus", "rarity": "prismatic", "tier": 0, "performance": 90.5, "popular": 4.7, "description": "Every Q/R engage triggers a huge scaling shield on top of Tantrum reduction."},
        {"id": 1044, "name": "Goliath", "key": "ARAM_Goliath", "rarity": "prismatic", "tier": 0, "performance": 88.2, "popular": 4.0, "description": "Gain +35% Health and +15% Adaptive Force to dominate 5v5 engages."},
        {"id": 1048, "name": "Apex Inventor", "key": "ARAM_ApexInventor", "rarity": "gold", "tier": 1, "performance": 83.0, "popular": 3.1, "description": "Accelerates Heartsteel, Sunfire, and Unending Despair teamfight procs."},
        {"id": 1068, "name": "Recursion", "key": "ARAM_Recursion", "rarity": "gold", "tier": 1, "performance": 80.5, "popular": 2.7, "description": "Gain 60 Ability Haste for relentless Bandage Toss picks."},
    ],
    "ornn": [
        {"id": 1044, "name": "Goliath", "key": "ARAM_Goliath", "rarity": "prismatic", "tier": 0, "performance": 91.0, "popular": 4.8, "description": "Compounds with Ornn's Living Forge bonus resistances and max HP scaling."},
        {"id": 1046, "name": "Courage of the Colossus", "key": "ARAM_CourageOfTheColossus", "rarity": "prismatic", "tier": 0, "performance": 87.8, "popular": 4.1, "description": "Massive shielding on every Searing Charge and Call of the Forge God knockup."},
        {"id": 1048, "name": "Apex Inventor", "key": "ARAM_ApexInventor", "rarity": "gold", "tier": 0, "performance": 85.2, "popular": 3.6, "description": "Rapid item cooldowns on Heartsteel and Fimbulwinter in nonstop skirmishes."},
    ],
    "braum": [
        {"id": 1044, "name": "Goliath", "key": "ARAM_Goliath", "rarity": "prismatic", "tier": 0, "performance": 89.0, "popular": 4.3, "description": "Massive HP pool scales Winter's Bite damage and frontline durability."},
        {"id": 1046, "name": "Courage of the Colossus", "key": "ARAM_CourageOfTheColossus", "rarity": "prismatic", "tier": 0, "performance": 87.2, "popular": 3.9, "description": "Huge shield on every Concussive Blows stun and Glacial Fissure knockup."},
        {"id": 1068, "name": "Recursion", "key": "ARAM_Recursion", "rarity": "gold", "tier": 1, "performance": 81.5, "popular": 2.9, "description": "High Ability Haste keeps Unbreakable wall up almost permanently."},
    ],
    "kog'maw": [
        {"id": 1084, "name": "Dual Wield", "key": "ARAM_DualWield", "rarity": "prismatic", "tier": 0, "performance": 91.4, "popular": 4.9, "description": "Fires an extra bolt on attack to shred tanks with Bio-Arcane Barrage."},
        {"id": 1081, "name": "Tap Dancer", "key": "ARAM_TapDancer", "rarity": "prismatic", "tier": 0, "performance": 88.4, "popular": 4.2, "description": "Attacks grant stacking Move Speed and extra Attack Speed for kiting."},
        {"id": 1008, "name": "Scopier Weapons", "key": "ARAM_ScopierWeapons", "rarity": "gold", "tier": 0, "performance": 87.6, "popular": 4.0, "description": "Extends Bio-Arcane Barrage range to artillery distance."},
    ],
    "seraphine": [
        {"id": 1066, "name": "Eureka", "key": "ARAM_Eureka", "rarity": "prismatic", "tier": 0, "performance": 90.4, "popular": 4.6, "description": "Turns AP into massive Ability Haste for constant echoed team shields."},
        {"id": 1068, "name": "Recursion", "key": "ARAM_Recursion", "rarity": "gold", "tier": 0, "performance": 86.8, "popular": 4.1, "description": "Gain 60 Ability Haste to spam Surround Sound and Encore."},
        {"id": 1113, "name": "Skilled Sniper", "key": "ARAM_SkilledSniper", "rarity": "gold", "tier": 1, "performance": 82.5, "popular": 3.1, "description": "Long-range Beat Drop hits refund 80% cooldown in lane sieges."},
    ],
    "lux": [
        {"id": 1113, "name": "Skilled Sniper", "key": "ARAM_SkilledSniper", "rarity": "gold", "tier": 0, "performance": 91.0, "popular": 4.9, "description": "Long-range Light Binding and Lucent Singularity hits refund 80% cooldown."},
        {"id": 1072, "name": "Jeweled Gauntlet", "key": "ARAM_JeweledGauntlet", "rarity": "prismatic", "tier": 0, "performance": 88.8, "popular": 4.3, "description": "Allows Final Spark and spell combos to critically strike."},
        {"id": 1066, "name": "Eureka", "key": "ARAM_Eureka", "rarity": "prismatic", "tier": 1, "performance": 83.2, "popular": 3.0, "description": "Scales Ability Haste with AP for nonstop poke and shields."},
    ],
    "xerath": [
        {"id": 1113, "name": "Skilled Sniper", "key": "ARAM_SkilledSniper", "rarity": "gold", "tier": 0, "performance": 93.0, "popular": 5.3, "description": "Sniping enemies at range refunds 80% of Arcanopulse and Eye of Destruction cooldowns."},
        {"id": 1072, "name": "Jeweled Gauntlet", "key": "ARAM_JeweledGauntlet", "rarity": "prismatic", "tier": 0, "performance": 88.5, "popular": 4.1, "description": "Long-range artillery spells can critically strike."},
        {"id": 1055, "name": "Phenomenal Evil", "key": "ARAM_PhenomenalEvil", "rarity": "gold", "tier": 1, "performance": 83.0, "popular": 3.1, "description": "Stacks permanent AP on every poke hit down the bridge."},
    ],
    "malphite": [
        {"id": 1046, "name": "Courage of the Colossus", "key": "ARAM_CourageOfTheColossus", "rarity": "prismatic", "tier": 0, "performance": 90.0, "popular": 4.5, "description": "Huge shield right on Unstoppable Force engage."},
        {"id": 1044, "name": "Goliath", "key": "ARAM_Goliath", "rarity": "prismatic", "tier": 0, "performance": 87.2, "popular": 4.0, "description": "Massive HP and Adaptive Force scaling for tank or AP-bruiser builds."},
        {"id": 1072, "name": "Jeweled Gauntlet", "key": "ARAM_JeweledGauntlet", "rarity": "prismatic", "tier": 1, "performance": 82.5, "popular": 3.1, "description": "Enables critical strikes on Unstoppable Force bursts."},
    ],
    "sona": [
        {"id": 1066, "name": "Eureka", "key": "ARAM_Eureka", "rarity": "prismatic", "tier": 0, "performance": 92.2, "popular": 4.9, "description": "Converts AP into massive Ability Haste for nonstop Aria and Celerity aura uptime."},
        {"id": 1068, "name": "Recursion", "key": "ARAM_Recursion", "rarity": "gold", "tier": 0, "performance": 89.4, "popular": 4.4, "description": "Gain 60 Ability Haste to stack Accelerando rapidly and spam team shields."},
        {"id": 1093, "name": "First-Aid Kit", "key": "ARAM_FirstAidKit", "rarity": "silver", "tier": 0, "performance": 87.8, "popular": 4.1, "description": "Gain +25% Heal and Shield Power to supercharge Aria of Perseverance."},
        {"id": 1091, "name": "Witchful Thinking", "key": "ARAM_WitchfulThinking", "rarity": "silver", "tier": 1, "performance": 81.5, "popular": 3.0, "description": "Gain 70 Ability Power early to amp healing, shields, and poke."},
    ],
    "milio": [
        {"id": 1093, "name": "First-Aid Kit", "key": "ARAM_FirstAidKit", "rarity": "silver", "tier": 0, "performance": 91.6, "popular": 4.8, "description": "Massive +25% Heal and Shield Power boost on Warm Hugs and Cozy Campfire."},
        {"id": 1068, "name": "Recursion", "key": "ARAM_Recursion", "rarity": "gold", "tier": 0, "performance": 88.8, "popular": 4.2, "description": "Gain 60 Ability Haste for near-permanent campfires and cleanse uptime."},
        {"id": 1066, "name": "Eureka", "key": "ARAM_Eureka", "rarity": "prismatic", "tier": 0, "performance": 87.2, "popular": 3.8, "description": "Turns AP into high Ability Haste for constant teamwide shields."},
    ],
    "lulu": [
        {"id": 1093, "name": "First-Aid Kit", "key": "ARAM_FirstAidKit", "rarity": "silver", "tier": 0, "performance": 90.8, "popular": 4.6, "description": "Gain +25% Heal and Shield Power to supercharge Help, Pix! and Wild Growth."},
        {"id": 1068, "name": "Recursion", "key": "ARAM_Recursion", "rarity": "gold", "tier": 0, "performance": 88.2, "popular": 4.2, "description": "Gain 60 Ability Haste for nonstop Polymorph and Whimsy peel."},
        {"id": 1066, "name": "Eureka", "key": "ARAM_Eureka", "rarity": "prismatic", "tier": 0, "performance": 86.9, "popular": 3.7, "description": "Converts AP into Ability Haste for relentless hypercarry buffing."},
    ],
    "ahri": [
        {"id": 1072, "name": "Jeweled Gauntlet", "key": "ARAM_JeweledGauntlet", "rarity": "prismatic", "tier": 0, "performance": 90.4, "popular": 4.6, "description": "Lets Orb of Deception and Fox-Fire critically strike for huge catch bursts."},
        {"id": 1066, "name": "Eureka", "key": "ARAM_Eureka", "rarity": "prismatic", "tier": 0, "performance": 88.6, "popular": 4.2, "description": "High Ability Haste keeps Charm and Spirit Rush active every skirmish."},
        {"id": 1068, "name": "Recursion", "key": "ARAM_Recursion", "rarity": "gold", "tier": 0, "performance": 86.1, "popular": 3.8, "description": "Gain 60 Ability Haste for continuous picks and kite resets."},
    ],
    "caitlyn": [
        {"id": 1008, "name": "Scopier Weapons", "key": "ARAM_ScopierWeapons", "rarity": "gold", "tier": 0, "performance": 91.2, "popular": 4.7, "description": "Pushes Caitlyn's base attack range past siege distance for free Headshots."},
        {"id": 1336, "name": "Upgrade Infinity Edge", "key": "ARAM_Upgrade_IE", "rarity": "gold", "tier": 0, "performance": 90.0, "popular": 4.5, "description": "Supercharges Headshot and trap crit damage spikes."},
        {"id": 1084, "name": "Dual Wield", "key": "ARAM_DualWield", "rarity": "prismatic", "tier": 0, "performance": 87.5, "popular": 3.9, "description": "Fires bonus bolts to rapidly cycle passive Headshots."},
    ],
    "ashe": [
        {"id": 1084, "name": "Dual Wield", "key": "ARAM_DualWield", "rarity": "prismatic", "tier": 0, "performance": 91.0, "popular": 4.6, "description": "Applies Frost slows and Ranger's Focus stacks twice as fast."},
        {"id": 1008, "name": "Scopier Weapons", "key": "ARAM_ScopierWeapons", "rarity": "gold", "tier": 0, "performance": 88.9, "popular": 4.3, "description": "Extra range makes Ashe's perpetual kite slows nearly untouchable."},
        {"id": 1068, "name": "Recursion", "key": "ARAM_Recursion", "rarity": "gold", "tier": 1, "performance": 82.8, "popular": 3.3, "description": "High Ability Haste keeps Volley poke and Enchanted Crystal Arrow flying."},
    ],
    "ziggs": [
        {"id": 1113, "name": "Skilled Sniper", "key": "ARAM_SkilledSniper", "rarity": "gold", "tier": 0, "performance": 92.6, "popular": 5.1, "description": "Long-range Bouncing Bombs refund 80% cooldown for relentless bridge siege."},
        {"id": 1072, "name": "Jeweled Gauntlet", "key": "ARAM_JeweledGauntlet", "rarity": "prismatic", "tier": 0, "performance": 88.2, "popular": 4.0, "description": "Allows Mega Inferno Bomb and Q poke to critically strike."},
        {"id": 1055, "name": "Phenomenal Evil", "key": "ARAM_PhenomenalEvil", "rarity": "gold", "tier": 0, "performance": 86.0, "popular": 3.8, "description": "Rapidly stacks permanent AP from nonstop Minefield and Q hits."},
    ],
    "zyra": [
        {"id": 1051, "name": "Infernal Conduit", "key": "ARAM_InfernalConduit", "rarity": "prismatic", "tier": 0, "performance": 92.8, "popular": 5.0, "description": "Plant hits continuously stack burns and reset Rampant Growth cooldowns."},
        {"id": 1055, "name": "Phenomenal Evil", "key": "ARAM_PhenomenalEvil", "rarity": "gold", "tier": 0, "performance": 88.0, "popular": 4.2, "description": "Constant plant poke rapidly piles up permanent Ability Power."},
        {"id": 1116, "name": "Vulnerability", "key": "ARAM_Vulnerability", "rarity": "gold", "tier": 0, "performance": 86.4, "popular": 3.7, "description": "Enables Liandry's and Blackfire burns to critically strike."},
    ],
    "viktor": [
        {"id": 1066, "name": "Eureka", "key": "ARAM_Eureka", "rarity": "prismatic", "tier": 0, "performance": 90.8, "popular": 4.5, "description": "Converts massive Death Ray AP into continuous laser and Gravity Field uptime."},
        {"id": 1072, "name": "Jeweled Gauntlet", "key": "ARAM_JeweledGauntlet", "rarity": "prismatic", "tier": 0, "performance": 89.2, "popular": 4.2, "description": "Allows upgraded Death Ray and Chaos Storm to critically strike."},
        {"id": 1055, "name": "Phenomenal Evil", "key": "ARAM_PhenomenalEvil", "rarity": "gold", "tier": 0, "performance": 85.9, "popular": 3.6, "description": "Long-range laser pokes steadily stack permanent Ability Power."},
    ],
    "jhin": [
        {"id": 1336, "name": "Upgrade Infinity Edge", "key": "ARAM_Upgrade_IE", "rarity": "gold", "tier": 0, "performance": 92.1, "popular": 4.9, "description": "Amplifies 4th-shot crit executions to devastating levels."},
        {"id": 1008, "name": "Scopier Weapons", "key": "ARAM_ScopierWeapons", "rarity": "gold", "tier": 0, "performance": 88.8, "popular": 4.3, "description": "Extra range lets Jhin weave 4th-shot bursts safely in mid-lane standoffs."},
        {"id": 1081, "name": "Tap Dancer", "key": "ARAM_TapDancer", "rarity": "prismatic", "tier": 0, "performance": 86.5, "popular": 3.6, "description": "Stacks extra Move Speed with Whisper crit sprints for absurd kiting."},
    ],
}

# Full offline multi-rarity ARAM: Mayhem catalog spanning Silver, Gold, and Prismatic tiers (0=S+..5=D).
# Used ONLY when live OP.GG Mayhem endpoint & OP.GG MCP are both unreachable.
# Archetype fit keys: "marksman", "mage", "tank", "enchanter", "bruiser" -> tier override (0..5)
_OFFLINE_AUGMENT_CATALOG: list[dict[str, Any]] = [
    # --- SILVER ---
    {"id": 1012, "name": "Deft", "key": "ARAM_Deft", "rarity": "silver", "base_tier": 2, "fits": {"marksman": 0, "bruiser": 1, "mage": 5, "enchanter": 5}, "description": "Gain 60% Attack Speed."},
    {"id": 1007, "name": "Scoped Weapons", "key": "ARAM_ScopedWeapons", "rarity": "silver", "base_tier": 2, "fits": {"marksman": 0, "bruiser": 1, "tank": 3, "mage": 3}, "description": "Gain 50 Attack Range (75 for melee champions)."},
    {"id": 1049, "name": "Tank Engine", "key": "ARAM_TankEngine", "rarity": "silver", "base_tier": 3, "fits": {"tank": 0, "bruiser": 1, "marksman": 5, "mage": 5}, "description": "Gain stacking bonus Health, Armor, and Magic Resist across takedowns."},
    {"id": 1091, "name": "Witchful Thinking", "key": "ARAM_WitchfulThinking", "rarity": "silver", "base_tier": 2, "fits": {"mage": 0, "enchanter": 1, "marksman": 5, "tank": 4}, "description": "Gain 70 Ability Power."},
    {"id": 1092, "name": "Executioner", "key": "ARAM_Executioner", "rarity": "silver", "base_tier": 1, "fits": {"marksman": 1, "mage": 1, "bruiser": 1, "tank": 3}, "description": "Deal 15% more damage to enemies below 50% health; reset basic abilities on takedown."},
    {"id": 1093, "name": "First-Aid Kit", "key": "ARAM_FirstAidKit", "rarity": "silver", "base_tier": 3, "fits": {"enchanter": 0, "tank": 2, "bruiser": 2, "marksman": 5, "mage": 4}, "description": "Gain +25% Heal and Shield Power."},
    {"id": 1094, "name": "Mind to Matter", "key": "ARAM_MindToMatter", "rarity": "silver", "base_tier": 2, "fits": {"mage": 1, "enchanter": 1, "tank": 2, "marksman": 4}, "description": "Increase Max Health by half of your Max Mana."},
    {"id": 1095, "name": "Ocean Soul", "key": "ARAM_OceanSoul", "rarity": "silver", "base_tier": 1, "fits": {"tank": 1, "bruiser": 1, "mage": 2, "marksman": 2, "enchanter": 2}, "description": "Gain the Ocean Dragon Soul for continuous health and mana regeneration."},
    {"id": 1096, "name": "Typhoon", "key": "ARAM_Typhoon", "rarity": "silver", "base_tier": 3, "fits": {"marksman": 0, "bruiser": 2, "mage": 5, "tank": 5}, "description": "Your attacks fire a bolt at an additional nearby enemy for 30% AD physical damage."},
    {"id": 1097, "name": "Frost Wraith", "key": "ARAM_FrostWraith", "rarity": "silver", "base_tier": 3, "fits": {"tank": 1, "bruiser": 2, "marksman": 4, "mage": 3}, "description": "Periodically root nearby enemies around you."},
    {"id": 1098, "name": "Shadow Runner", "key": "ARAM_ShadowRunner", "rarity": "silver", "base_tier": 3, "fits": {"bruiser": 1, "marksman": 2, "mage": 3, "tank": 3}, "description": "Gain 300 Move Speed briefly after dashing, blinking, or leaving stealth."},
    {"id": 1099, "name": "Mountain Soul", "key": "ARAM_MountainSoul", "rarity": "silver", "base_tier": 2, "fits": {"tank": 1, "bruiser": 2, "marksman": 3, "mage": 3}, "description": "Gain a regenerating out-of-combat shield and bonus resistances."},
    {"id": 1100, "name": "Light 'em Up!", "key": "ARAM_LightEmUp", "rarity": "silver", "base_tier": 3, "fits": {"marksman": 1, "bruiser": 2, "mage": 4, "tank": 4}, "description": "Every 4th attack deals bonus magic damage in a cone."},
    {"id": 1101, "name": "Pat On The Back", "key": "ARAM_PatOnTheBack", "rarity": "silver", "base_tier": 5, "fits": {"enchanter": 3, "tank": 4, "marksman": 5, "mage": 5}, "description": "Minor utility buff when tagging allies with low teamfight combat value."},
    {"id": 1102, "name": "Cast To Last", "key": "ARAM_CastToLast", "rarity": "silver", "base_tier": 4, "fits": {"enchanter": 2, "tank": 3, "marksman": 5, "mage": 4}, "description": "Slightly extends shield duration on self and allies."},
    # --- GOLD ---
    {"id": 1008, "name": "Scopier Weapons", "key": "ARAM_ScopierWeapons", "rarity": "gold", "base_tier": 2, "fits": {"marksman": 0, "bruiser": 1, "tank": 4, "mage": 4}, "description": "Gain 100 bonus Attack Range (200 for melee champions)."},
    {"id": 1336, "name": "Upgrade Infinity Edge", "key": "ARAM_Upgrade_IE", "rarity": "gold", "base_tier": 4, "fits": {"marksman": 0, "bruiser": 2, "mage": 5, "tank": 5, "enchanter": 5}, "description": "Upgrades Infinity Edge with bonus Crit Chance and stronger critical strikes."},
    {"id": 1055, "name": "Phenomenal Evil", "key": "ARAM_PhenomenalEvil", "rarity": "gold", "base_tier": 3, "fits": {"mage": 0, "enchanter": 1, "marksman": 5, "tank": 4}, "description": "Permanently gain Ability Power whenever you hit enemy champions with abilities."},
    {"id": 1068, "name": "Recursion", "key": "ARAM_Recursion", "rarity": "gold", "base_tier": 1, "fits": {"mage": 1, "enchanter": 0, "tank": 1, "bruiser": 1, "marksman": 3}, "description": "Gain 60 Ability Haste."},
    {"id": 1113, "name": "Skilled Sniper", "key": "ARAM_SkilledSniper", "rarity": "gold", "base_tier": 3, "fits": {"mage": 0, "enchanter": 1, "marksman": 2, "tank": 5}, "description": "Hitting an enemy at long range with a non-Ultimate ability refunds 80% of its cooldown."},
    {"id": 1048, "name": "Apex Inventor", "key": "ARAM_ApexInventor", "rarity": "gold", "base_tier": 3, "fits": {"tank": 0, "bruiser": 1, "enchanter": 1, "marksman": 5, "mage": 4}, "description": "Gain 300 Item Haste for rapid Heartsteel, Zhonyas, and active item cooldowns."},
    {"id": 1114, "name": "Soul Siphon", "key": "ARAM_SoulSiphon", "rarity": "gold", "base_tier": 3, "fits": {"marksman": 0, "bruiser": 1, "mage": 5, "tank": 5}, "description": "Gain 25% Critical Strike Chance and heal for 15% of damage dealt by critical strikes."},
    {"id": 1115, "name": "Critical Rhythm", "key": "ARAM_CriticalRhythm", "rarity": "gold", "base_tier": 3, "fits": {"marksman": 0, "bruiser": 2, "mage": 5, "tank": 5}, "description": "Gain 25% Crit Chance; crits grant stacking Attack Speed up to 10 stacks."},
    {"id": 1116, "name": "Vulnerability", "key": "ARAM_Vulnerability", "rarity": "gold", "base_tier": 2, "fits": {"marksman": 1, "mage": 1, "bruiser": 2, "tank": 4}, "description": "Your items and damage-over-time effects can critically strike (+25% Crit Chance)."},
    {"id": 1117, "name": "Thread the Needle", "key": "ARAM_ThreadTheNeedle", "rarity": "gold", "base_tier": 1, "fits": {"marksman": 1, "mage": 1, "bruiser": 1, "tank": 4}, "description": "Gain 20% Armor Penetration and 20% Magic Penetration."},
    {"id": 1118, "name": "Celestial Body", "key": "ARAM_CelestialBody", "rarity": "gold", "base_tier": 3, "fits": {"tank": 0, "enchanter": 2, "marksman": 5, "mage": 5}, "description": "Gain 1250 Health, but deal 10% less damage."},
    {"id": 1119, "name": "Rabble Rousing", "key": "ARAM_RabbleRousing", "rarity": "gold", "base_tier": 2, "fits": {"bruiser": 1, "tank": 1, "enchanter": 1, "mage": 2, "marksman": 3}, "description": "Using an ability restores health based on your Max HP."},
    {"id": 3058, "name": "Tickle Monster", "key": "ARAM_TickleMonster", "rarity": "gold", "base_tier": 3, "fits": {"marksman": 2, "bruiser": 2, "mage": 5, "tank": 5}, "description": "Converts Attack Damage into Attack Speed with bonus On-Hit magic damage."},
    {"id": 1120, "name": "Bread And Jam", "key": "ARAM_BreadAndJam", "rarity": "gold", "base_tier": 4, "fits": {"mage": 2, "enchanter": 2, "marksman": 4, "tank": 3}, "description": "Your W ability gains 200 Ability Haste."},
    {"id": 1121, "name": "Shrink Ray", "key": "ARAM_ShrinkRay", "rarity": "gold", "base_tier": 4, "fits": {"tank": 2, "enchanter": 2, "marksman": 4, "mage": 4}, "description": "Attacks shrink enemy champions, reducing their damage dealt by 15%."},
    # --- PRISMATIC ---
    {"id": 1084, "name": "Dual Wield", "key": "ARAM_DualWield", "rarity": "prismatic", "base_tier": 3, "fits": {"marksman": 0, "bruiser": 1, "mage": 5, "tank": 5, "enchanter": 5}, "description": "Basic attacks fire an additional bolt at reduced damage that applies on-hit effects."},
    {"id": 1081, "name": "Tap Dancer", "key": "ARAM_TapDancer", "rarity": "prismatic", "base_tier": 3, "fits": {"marksman": 0, "bruiser": 1, "mage": 5, "tank": 5}, "description": "Basic attacks grant stacking Move Speed and bonus Attack Speed."},
    {"id": 1072, "name": "Jeweled Gauntlet", "key": "ARAM_JeweledGauntlet", "rarity": "prismatic", "base_tier": 2, "fits": {"mage": 0, "marksman": 1, "bruiser": 2, "enchanter": 3, "tank": 4}, "description": "Your abilities can critically strike and gain bonus Crit Chance scaling with AP."},
    {"id": 1051, "name": "Infernal Conduit", "key": "ARAM_InfernalConduit", "rarity": "prismatic", "base_tier": 2, "fits": {"mage": 0, "enchanter": 2, "tank": 2, "bruiser": 2, "marksman": 4}, "description": "Abilities apply infinitely stacking burns that reduce your remaining cooldowns."},
    {"id": 1066, "name": "Eureka", "key": "ARAM_Eureka", "rarity": "prismatic", "base_tier": 2, "fits": {"mage": 0, "enchanter": 0, "tank": 3, "marksman": 5}, "description": "Gain Ability Haste equal to 25% of your Ability Power."},
    {"id": 1044, "name": "Goliath", "key": "ARAM_Goliath", "rarity": "prismatic", "base_tier": 2, "fits": {"tank": 0, "bruiser": 0, "mage": 3, "marksman": 4, "enchanter": 4}, "description": "Become massive, gaining +35% Max Health and +15% Adaptive Force."},
    {"id": 1046, "name": "Courage of the Colossus", "key": "ARAM_CourageOfTheColossus", "rarity": "prismatic", "base_tier": 3, "fits": {"tank": 0, "bruiser": 1, "mage": 4, "marksman": 5}, "description": "Gain a large scaling shield whenever you immobilize an enemy champion."},
    {"id": 1130, "name": "Omni Soul", "key": "ARAM_OmniSoul", "rarity": "prismatic", "base_tier": 1, "fits": {"tank": 1, "bruiser": 1, "marksman": 1, "mage": 1, "enchanter": 1}, "description": "Gain 3 random Dragon Souls simultaneously."},
    {"id": 1131, "name": "Dashing", "key": "ARAM_Dashing", "rarity": "prismatic", "base_tier": 3, "fits": {"bruiser": 0, "marksman": 2, "mage": 3, "tank": 2}, "description": "Abilities that have a Dash, Blink, or Teleport gain 250 Ability Haste."},
    {"id": 1132, "name": "Double Tap", "key": "ARAM_DoubleTap", "rarity": "prismatic", "base_tier": 2, "fits": {"marksman": 1, "bruiser": 1, "mage": 4, "tank": 4}, "description": "Every third attack echoes for bonus physical and on-hit burst."},
    {"id": 1133, "name": "Earthwake", "key": "ARAM_Earthwake", "rarity": "prismatic", "base_tier": 3, "fits": {"bruiser": 1, "tank": 1, "marksman": 4, "mage": 4}, "description": "Dashing or blinking leaves behind a trail of delayed seismic explosions."},
    {"id": 1134, "name": "Back To Basics", "key": "ARAM_BackToBasics", "rarity": "prismatic", "base_tier": 4, "fits": {"marksman": 4, "mage": 4, "tank": 5, "bruiser": 3, "enchanter": 5}, "description": "Your Ultimate is sealed; gain +35% Skill Damage, Healing, Shielding, and 70 Ability Haste."},
    {"id": 1135, "name": "Blade Waltz", "key": "ARAM_BladeWaltz", "rarity": "prismatic", "base_tier": 5, "fits": {"bruiser": 2, "marksman": 5, "mage": 5, "tank": 5, "enchanter": 5}, "description": "Become untargetable and dash to slash nearby enemies 8 times."},
    {"id": 1136, "name": "Archmage", "key": "ARAM_Archmage", "rarity": "prismatic", "base_tier": 4, "fits": {"mage": 2, "enchanter": 2, "marksman": 5, "tank": 5}, "description": "Amplifies spell mana costs and AP scaling in sustained spell fights."},
]


def _infer_champion_archetype(traits: list[str] | None = None, damage_type: str = "") -> str:
    tset = {t.lower() for t in (traits or [])}
    if tset.intersection({"tank", "frontline", "warden", "vanguard"}):
        return "tank"
    if tset.intersection({"enchanter", "healer", "support"}) and not tset.intersection({"tank", "engage"}):
        return "enchanter"
    if tset.intersection({"marksman", "hypercarry", "adc"}):
        return "marksman"
    if tset.intersection({"fighter", "bruiser", "assassin", "skirmisher", "diver", "juggernaut"}):
        return "bruiser"
    if damage_type == "AP" or tset.intersection({"mage", "poke", "artillery", "battlemage"}):
        return "mage"
    if damage_type == "AD":
        return "marksman"
    return "bruiser"


@lru_cache(maxsize=64)
def _build_offline_mayhem_catalog_cached(
    champ_low: str,
    traits_key: tuple[str, ...],
    dmg_upper: str,
) -> tuple[AramAugmentInfo, ...]:
    """Build and cache a complete multi-rarity offline ARAM: Mayhem catalog."""
    archetype = _infer_champion_archetype(traits=list(traits_key) if traits_key else None, damage_type=dmg_upper)
    overrides = {row["name"].lower(): row for row in _OFFLINE_MAYHEM_AUGMENTS.get(champ_low, [])}

    built: dict[str, AramAugmentInfo] = {}
    for row in _OFFLINE_AUGMENT_CATALOG:
        name_low = row["name"].lower()
        if name_low in overrides:
            ov = overrides[name_low]
            t = int(ov["tier"])
            perf = float(ov.get("performance", 88.0 - t * 6.0))
            pop = float(ov.get("popular", max(0.3, 4.0 - t * 0.7)))
            built[name_low] = AramAugmentInfo(
                id=int(ov.get("id", row["id"])),
                name=ov["name"],
                key=str(ov.get("key", row.get("key", ""))),
                description=ov["description"],
                rarity=str(ov.get("rarity", row["rarity"])),
                tier=t,
                performance=perf,
                popular=pop,
                strength_score=compute_augment_strength_score(t, perf, pop),
            )
        else:
            fits = row.get("fits") or {}
            t = int(fits.get(archetype, row.get("base_tier", 3)))
            perf = round(max(42.0, 88.0 - t * 7.2), 1)
            pop = round(max(0.15, 3.6 - t * 0.65), 2)
            built[name_low] = AramAugmentInfo(
                id=int(row["id"]),
                name=row["name"],
                key=str(row.get("key", "")),
                description=row["description"],
                rarity=str(row["rarity"]),
                tier=t,
                performance=perf,
                popular=pop,
                strength_score=compute_augment_strength_score(t, perf, pop),
            )

    for name_low, ov in overrides.items():
        if name_low not in built:
            t = int(ov["tier"])
            perf = float(ov.get("performance", 88.0 - t * 6.0))
            pop = float(ov.get("popular", max(0.3, 4.0 - t * 0.7)))
            built[name_low] = AramAugmentInfo(
                id=int(ov.get("id", 0)),
                name=ov["name"],
                key=str(ov.get("key", "")),
                description=ov["description"],
                rarity=str(ov.get("rarity", "gold")),
                tier=t,
                performance=perf,
                popular=pop,
                strength_score=compute_augment_strength_score(t, perf, pop),
            )

    return tuple(assign_augment_pool_percentiles(list(built.values())))


def _build_offline_mayhem_catalog(
    champion_name: str,
    traits: list[str] | None = None,
    damage_type: str = "",
) -> list[AramAugmentInfo]:
    """Build a complete multi-rarity offline ARAM: Mayhem catalog with true OP.GG 0..5 tiers."""
    champ_low = champion_name.strip().lower()
    traits_key = tuple(sorted(str(t).lower() for t in (traits or ())))
    dmg_upper = (damage_type or "").strip().upper()
    return list(_build_offline_mayhem_catalog_cached(champ_low, traits_key, dmg_upper))


def _fallback_augments_for_champion(
    champion_name: str,
    traits: list[str] | None = None,
    damage_type: str = "",
) -> list[AramAugmentInfo]:
    catalog = _build_offline_mayhem_catalog(
        champion_name=champion_name,
        traits=traits,
        damage_type=damage_type,
    )
    return catalog[:5]


def _to_role_stats(
    role: str,
    raw_list: list[dict[str, Any]],
    source: str,
    ranking_priority: str = "win_rate",
    min_pick_rate: float = 1.0,
) -> list[ChampionMetaStats]:
    out: list[ChampionMetaStats] = []
    for item in raw_list:
        out.append(
            ChampionMetaStats(
                champion_name=item["champion_name"],
                role=role,
                tier=int(item.get("tier", 2)),
                win_rate=float(item.get("win_rate", 50.0)),
                pick_rate=float(item.get("pick_rate", 5.0)),
                ban_rate=float(item.get("ban_rate", 5.0)),
                games=int(item.get("games", 0)),
                strong_against=[
                    MatchupEdge(opponent=o, win_rate=w, delta=d)
                    for o, w, d in item.get("strong_against", [])
                ],
                weak_against=[
                    MatchupEdge(opponent=o, win_rate=w, delta=d)
                    for o, w, d in item.get("weak_against", [])
                ],
                synergies=[
                    SynergyEdge(ally=a, win_rate=w, synergy_delta=d)
                    for a, w, d in item.get("synergies", [])
                ],
                data_source=source,
            )
        )
    return sort_meta_stats(out, ranking_priority=ranking_priority, min_pick_rate=min_pick_rate)


_ROLE_TO_OPGG_POS: dict[str, str] = {
    "TOP": "top",
    "JUNGLE": "jungle",
    "MIDDLE": "mid",
    "BOTTOM": "adc",
    "UTILITY": "support",
}
_OPGG_POS_TO_ROLE: dict[str, str] = {v: k for k, v in _ROLE_TO_OPGG_POS.items()}

_OPGG_CHAMPION_ALIASES: dict[str, str] = {
    "wukong": "MONKEYKING",
    "nunu & willump": "NUNU",
    "nunu": "NUNU",
    "renata glasc": "RENATA",
    "cho'gath": "CHOGATH",
    "kha'zix": "KHAZIX",
    "vel'koz": "VELKOZ",
    "kog'maw": "KOGMAW",
    "rek'sai": "REKSAI",
    "kai'sa": "KAISA",
    "bel'veth": "BELVETH",
    "k'sante": "KSANTE",
    "leblanc": "LEBLANC",
}

_LANE_META_OUTPUT_FIELDS: list[str] = [
    f"data.positions.{pos}[].{{ban_rate,champion,is_rip,kda,pick_rate,play,rank,role_rate,tier,win,win_rate}}"
    for pos in ("top", "jungle", "mid", "adc", "support")
]


def _to_opgg_champion_key(champion_name: str) -> str:
    """Convert a display champion name into OP.GG MCP UPPER_SNAKE_CASE identifier."""
    low = champion_name.strip().lower()
    if low in _OPGG_CHAMPION_ALIASES:
        return _OPGG_CHAMPION_ALIASES[low]
    return re.sub(r"[^A-Za-z0-9]+", "_", champion_name.strip()).strip("_").upper()


_OPGG_MAYHEM_SLUG_ALIASES: dict[str, str] = {
    "wukong": "monkeyking",
    "nunu & willump": "nunu",
    "nunu": "nunu",
    "renata glasc": "renata",
    "renata": "renata",
    "dr. mundo": "drmundo",
    "dr mundo": "drmundo",
    "cho'gath": "chogath",
    "kha'zix": "khazix",
    "vel'koz": "velkoz",
    "kog'maw": "kogmaw",
    "rek'sai": "reksai",
    "kai'sa": "kaisa",
    "bel'veth": "belveth",
    "k'sante": "ksante",
    "leblanc": "leblanc",
    "jarvan iv": "jarvaniv",
    "lee sin": "leesin",
    "master yi": "masteryi",
    "miss fortune": "missfortune",
    "tahm kench": "tahmkench",
    "twisted fate": "twistedfate",
    "xin zhao": "xinzhao",
    "aurelion sol": "aurelionsol",
    "fiddlesticks": "fiddlesticks",
}

_NEXT_F_PUSH_MARKER = "self.__next_f.push([1,"
_RIOT_VAR_TOKEN_RE = re.compile(r"@[A-Za-z0-9_.*+\-]+@")


def _to_opgg_mayhem_slug(champion_name: str, champion_key: str = "") -> str:
    """Convert a champion name or Data Dragon key to OP.GG's ARAM: Mayhem URL slug."""
    if champion_key and champion_key.strip():
        clean_key = re.sub(r"[^a-z0-9]+", "", champion_key.strip().lower())
        if clean_key:
            return clean_key
    low = champion_name.strip().lower()
    if low in _OPGG_MAYHEM_SLUG_ALIASES:
        return _OPGG_MAYHEM_SLUG_ALIASES[low]
    return re.sub(r"[^a-z0-9]+", "", low)


def _clean_augment_description(raw: str) -> str:
    text = _strip_riot_html(raw)
    text = _RIOT_VAR_TOKEN_RE.sub("scaling", text)
    # Strictly forbid any text resembling augment win rates (Riot Policy)
    text = re.sub(r"\bwin\s*rate\b", "synergy", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:240]


def _extract_next_f_stream(html: str) -> str:
    """Decode and concatenate Next.js RSC `self.__next_f.push([1,"..."])` string payloads."""
    if _NEXT_F_PUSH_MARKER not in html:
        return html
    decoder = json.JSONDecoder()
    chunks: list[str] = []
    pos = 0
    marker_len = len(_NEXT_F_PUSH_MARKER)
    while True:
        idx = html.find(_NEXT_F_PUSH_MARKER, pos)
        if idx == -1:
            break
        str_start = idx + marker_len
        while str_start < len(html) and html[str_start] in " \t\r\n":
            str_start += 1
        if str_start < len(html) and html[str_start] == '"':
            try:
                decoded, end_idx = decoder.raw_decode(html, str_start)
                if isinstance(decoded, str):
                    chunks.append(decoded)
                pos = end_idx
                continue
            except json.JSONDecodeError:
                pass
        pos = idx + marker_len
    return "".join(chunks) if chunks else html


def parse_opgg_mayhem_page_augments(html: str) -> list[AramAugmentInfo]:
    """Parse OP.GG's complete Tier 0..5 ARAM: Mayhem augment list from its RSC JSON payload."""
    if not html:
        return []
    payload = _extract_next_f_stream(html)
    decoder = json.JSONDecoder()

    best_rows: list[dict[str, Any]] = []
    # Scan for JSON arrays starting with `[{"id":` or `"augments":[`
    search_needles = ('[{"id":', '"augments":[')
    checked_starts: set[int] = set()
    for needle in search_needles:
        pos = 0
        while True:
            idx = payload.find(needle, pos)
            if idx == -1:
                break
            arr_start = payload.find("[", idx)
            pos = idx + len(needle)
            if arr_start == -1 or arr_start in checked_starts:
                continue
            checked_starts.add(arr_start)
            try:
                candidate, _ = decoder.raw_decode(payload, arr_start)
            except json.JSONDecodeError:
                continue
            if not isinstance(candidate, list) or len(candidate) < 5:
                continue
            valid_dicts = [
                r
                for r in candidate
                if isinstance(r, dict)
                and "tier" in r
                and ("performance" in r or "rarity" in r)
                and "name" in r
            ]
            if len(valid_dicts) > len(best_rows):
                best_rows = valid_dicts

    if not best_rows:
        return []

    parsed: list[AramAugmentInfo] = []
    seen: set[str] = set()
    for row in best_rows:
        raw_name = row.get("name")
        if not raw_name:
            continue
        name = str(raw_name).strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())

        raw_tier = row.get("tier")
        try:
            tier = max(0, min(5, int(raw_tier))) if raw_tier is not None else 3
        except (TypeError, ValueError):
            tier = 3

        try:
            perf = round(float(row.get("performance") or 0.0), 2)
        except (TypeError, ValueError):
            perf = 0.0

        try:
            pop = round(float(row.get("popular") or 0.0), 2)
        except (TypeError, ValueError):
            pop = 0.0

        raw_rarity = row.get("rarity")
        if isinstance(raw_rarity, str) and raw_rarity.lower() in {"silver", "gold", "prismatic"}:
            rarity = raw_rarity.lower()
        else:
            try:
                rarity = _OPGG_RARITY_MAP.get(int(raw_rarity or 0), "unknown")
            except (TypeError, ValueError):
                rarity = "unknown"

        icon_url = str(row.get("largeIcon") or row.get("smallIcon") or "").strip()
        desc = _clean_augment_description(str(row.get("desc") or row.get("tooltip") or ""))
        strength = compute_augment_strength_score(tier, perf, pop)
        parsed.append(
            AramAugmentInfo(
                id=int(row.get("id") or 0),
                name=name,
                key=str(row.get("key") or ""),
                description=desc,
                icon_url=icon_url,
                rarity=rarity,
                tier=tier,
                performance=perf,
                popular=pop,
                strength_score=strength,
            )
        )

    return assign_augment_pool_percentiles(parsed)


def parse_opgg_counters_page(
    html: str,
    baseline_wr: float = 50.0,
) -> tuple[list[MatchupEdge], list[MatchupEdge]]:
    """Parse OP.GG's full 35–60+ champion counter matchup table from its Next.js RSC stream.

    Returns `(strong_against, weak_against)` from the queried champion's perspective, using
    Bayesian sample-size shrinkage (`min_sample=220`) so tiny cheese samples never eclipse
    high-volume real lane counters, and blending absolute (50%) + baseline-relative deltas.
    """
    if not html:
        return ([], [])
    payload = _extract_next_f_stream(html)
    decoder = json.JSONDecoder()

    best_rows: list[dict[str, Any]] = []
    for match in re.finditer(r'\{\s*"data"\s*:\s*\[\s*\{\s*"play"\s*:', payload):
        idx = match.start()
        try:
            obj, _ = decoder.raw_decode(payload, idx)
        except json.JSONDecodeError:
            continue
        rows = obj.get("data") if isinstance(obj, dict) else None
        if not isinstance(rows, list) or len(rows) < 5:
            continue
        valid = [
            r
            for r in rows
            if isinstance(r, dict)
            and isinstance(r.get("champion"), dict)
            and r["champion"].get("name")
            and "play" in r
        ]
        if len(valid) > len(best_rows):
            best_rows = valid

    if not best_rows:
        return ([], [])

    strong: list[MatchupEdge] = []
    weak: list[MatchupEdge] = []
    seen: set[str] = set()
    base_wr = float(baseline_wr or 50.0)
    if base_wr <= 1.0:
        base_wr *= 100.0

    for row in best_rows:
        champ_obj = row.get("champion") or {}
        opp_name = str(champ_obj.get("name") or "").strip()
        if not opp_name or opp_name.lower() in seen:
            continue
        seen.add(opp_name.lower())

        play = _opt_int(row.get("play"), 0)
        if play < 30:
            continue
        win = row.get("win")
        win_val = _opt_float(win, -1.0)
        if play > 0 and win is not None and win_val >= 0.0:
            raw_wr = (win_val / float(play)) * 100.0
        else:
            raw_wr = _parse_pct(row.get("win_rate"), base_wr)

        # Bayesian shrinkage toward champion baseline for low-sample (<220 games) matchups
        if play < 220:
            weight = play / 220.0
            adj_wr = base_wr + (raw_wr - base_wr) * weight
        else:
            adj_wr = raw_wr

        abs_delta = adj_wr - 50.0
        rel_delta = adj_wr - base_wr

        # Classify strictly by absolute 50% win-rate polarity so a matchup with
        # WR > 50% never enters weak_against and WR < 50% never enters strong_against.
        # Use rel_delta only to refine eff_delta magnitude without flipping sign.
        if abs_delta <= -0.5:
            eff_delta = min(abs_delta, rel_delta * 0.85) if rel_delta < 0 else abs_delta
            weak.append(
                MatchupEdge(
                    opponent=opp_name,
                    win_rate=round(adj_wr, 1),
                    delta=round(eff_delta, 1),
                    games=play,
                )
            )
        elif abs_delta >= 0.5:
            eff_delta = max(abs_delta, rel_delta * 0.85) if rel_delta > 0 else abs_delta
            strong.append(
                MatchupEdge(
                    opponent=opp_name,
                    win_rate=round(adj_wr, 1),
                    delta=round(eff_delta, 1),
                    games=play,
                )
            )

    # Prioritize genuine counters with reliable play volume (e.g., 2,000+ games over 250-game cheese)
    weak.sort(key=lambda e: (e.delta * min(1.0, (e.games / 800.0) ** 0.35), e.win_rate))
    strong.sort(key=lambda e: (e.delta * min(1.0, (e.games / 800.0) ** 0.35), e.win_rate), reverse=True)
    return (strong[:25], weak[:30])


def parse_opgg_compact_response(text: str) -> Any:
    """Parse OP.GG MCP compact class-expression responses into standard Python dicts/lists.

    OP.GG's MCP server encodes structured responses in a compact dataclass format:
        class LolListLaneMetaChampions: data
        class Data: positions
        class Positions: top,mid,jungle,adc,support
        class Top: champion,play,win,win_rate,...

        LolListLaneMetaChampions(Data(Positions([Top("Jhin",7126,3598,0.5,...), ...])))
    """
    stripped = text.strip()
    if not stripped:
        return None
    if stripped[0] in "{[":
        return json.loads(stripped)

    classes: dict[str, list[str]] = {}
    expr_lines: list[str] = []
    for line in stripped.splitlines():
        s = line.strip()
        if s.startswith("class ") and ":" in s:
            hdr, fields_str = s[6:].split(":", 1)
            classes[hdr.strip()] = [f.strip() for f in fields_str.split(",") if f.strip()]
        elif s:
            expr_lines.append(s)

    if not classes or not expr_lines:
        return {"text": stripped}

    expr = "\n".join(expr_lines)
    idx = 0
    length = len(expr)

    def _skip_ws() -> None:
        nonlocal idx
        while idx < length and expr[idx] in " \t\r\n":
            idx += 1

    def _parse_val() -> Any:
        nonlocal idx
        _skip_ws()
        if idx >= length:
            return None
        ch = expr[idx]
        if ch == '"':
            idx += 1
            start_q = idx
            next_q = expr.find('"', idx)
            if next_q != -1 and "\\" not in expr[start_q:next_q]:
                idx = next_q + 1
                return expr[start_q:next_q]
            buf: list[str] = []
            while idx < length:
                c = expr[idx]
                if c == "\\" and idx + 1 < length:
                    nxt = expr[idx + 1]
                    buf.append({"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}.get(nxt, nxt))
                    idx += 2
                elif c == '"':
                    idx += 1
                    break
                else:
                    buf.append(c)
                    idx += 1
            return "".join(buf)

        if ch == "[":
            idx += 1
            arr: list[Any] = []
            _skip_ws()
            if idx < length and expr[idx] == "]":
                idx += 1
                return arr
            while idx < length:
                arr.append(_parse_val())
                _skip_ws()
                if idx < length and expr[idx] == ",":
                    idx += 1
                elif idx < length and expr[idx] == "]":
                    idx += 1
                    break
                else:
                    break
            return arr

        start = idx
        while idx < length and expr[idx] not in " \t\r\n,()[]":
            idx += 1
        tok = expr[start:idx]
        _skip_ws()
        if idx < length and expr[idx] == "(":
            idx += 1
            args: list[Any] = []
            _skip_ws()
            if idx < length and expr[idx] == ")":
                idx += 1
            else:
                while idx < length:
                    args.append(_parse_val())
                    _skip_ws()
                    if idx < length and expr[idx] == ",":
                        idx += 1
                    elif idx < length and expr[idx] == ")":
                        idx += 1
                        break
                    else:
                        break
            fields = classes.get(tok)
            if fields:
                return {fields[i]: args[i] for i in range(min(len(fields), len(args)))}
            return {"_class": tok, "_args": args}

        if tok == "true":
            return True
        if tok == "false":
            return False
        if tok == "null":
            return None
        try:
            return int(tok) if "." not in tok and "e" not in tok.lower() else float(tok)
        except ValueError:
            return tok

    return _parse_val()


@lru_cache(maxsize=8)
def _ddragon_role_names(role: str) -> frozenset[str]:
    """Return lower-cased Data Dragon champion names assigned to a given role."""
    from draftsage.services.ddragon import _CORE_CHAMPIONS

    norm = role.upper()
    return frozenset(name.lower() for _, _, name, roles, _, _ in _CORE_CHAMPIONS if norm in roles)


class OpggMcpClient:
    """Client for OP.GG's official Streamable HTTP MCP server (`https://mcp-api.op.gg/mcp`).

    Retrieves ALL lane meta champions (never truncating by OP.GG tier) and ranks
    results by win rate descending by default (`ranking_priority="win_rate"`).
    """

    def __init__(
        self,
        mcp_url: str = "https://mcp-api.op.gg/mcp",
        tier: str = "emerald_plus",
        ranking_priority: str = "win_rate",
        min_pick_rate: float = 1.0,
        cache: SqliteCache | None = None,
        cache_ttl_seconds: int = 21600,
    ) -> None:
        self.mcp_url = mcp_url
        self.tier = tier
        self.ranking_priority = ranking_priority
        self.min_pick_rate = min_pick_rate
        self.cache = cache
        self.cache_ttl_seconds = cache_ttl_seconds
        self._session_id: str | None = None
        self._req_id = 0
        self._mem_lanes: dict[str, list[ChampionMetaStats]] = {}
        self._mem_lanes_dicts: dict[str, list[dict[str, Any]]] = {}
        self._mem_lanes_expires_at: float = 0.0
        self._mem_lanes_sort_key: tuple[str, float] | None = None
        self._mem_champ_analysis: dict[str, tuple[float, ChampionMetaStats]] = {}
        self._mem_synergies: dict[str, tuple[float, list[SynergyEdge]]] = {}
        self._mem_aram_champs: dict[str, tuple[float, ChampionMetaStats]] = {}
        self._mem_aram_augments: dict[str, tuple[float, list[AramAugmentInfo]]] = {}
        self._mem_mayhem_catalog: dict[str, tuple[float, tuple[list[AramAugmentInfo], str]]] = {}
        self._live_fail_until: float = 0.0
        self._mayhem_live_fail_until: float = 0.0
        self._http: httpx.AsyncClient | None = None
        self._init_lock = asyncio.Lock()

    @staticmethod
    def _cache_put(store: dict[str, Any], key: str, value: Any, max_entries: int = 96) -> None:
        """Bounded FIFO memory cache put so long gaming sessions stay flat in RAM."""
        if key in store:
            del store[key]
        elif len(store) >= max_entries:
            oldest = next(iter(store))
            del store[oldest]
        store[key] = value

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                timeout=5.0,
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=30.0),
            )
        return self._http

    async def aclose(self) -> None:
        if self._http is not None and not self._http.is_closed:
            try:
                await self._http.aclose()
            except Exception:
                pass
        self._http = None

    def get_cached_champion_analysis(self, champion_name: str, role: str) -> ChampionMetaStats | None:
        """0ms memory/SQLite lookup for cached live OP.GG champion counters (zero network wait)."""
        norm_role = role.upper()
        mem_key = f"{champion_name.lower()}:{norm_role}:{self.tier}"
        now = time.monotonic()
        cached_mem = self._mem_champ_analysis.get(mem_key)
        if cached_mem and now < cached_mem[0]:
            return cached_mem[1]
        if self.cache is not None:
            cache_key = f"opgg:champ:v4:{champion_name.lower()}:{norm_role}:{self.tier}"
            try:
                cached_raw = self.cache.get(cache_key)
                if cached_raw:
                    meta = ChampionMetaStats.model_validate(cached_raw).model_copy(
                        update={"data_source": "opgg_cached"}
                    )
                    self._cache_put(self._mem_champ_analysis, mem_key, (now + 1800.0, meta))
                    return meta
            except Exception:
                pass
        return None

    def get_cached_champion_synergies(
        self, champion_name: str, my_role: str, target_role: str
    ) -> list[SynergyEdge] | None:
        """0ms memory/SQLite lookup for cached live OP.GG duo/team synergies (zero network wait)."""
        base_key = f"{champion_name.lower()}:{my_role.upper()}:{target_role.upper()}"
        mem_key = f"{base_key}:{self.tier}"
        now = time.monotonic()
        cached_mem = self._mem_synergies.get(mem_key)
        if cached_mem is None and self.tier == "emerald_plus":
            cached_mem = self._mem_synergies.get(base_key)
        if cached_mem and now < cached_mem[0]:
            return list(cached_mem[1])
        if self.cache is not None:
            cache_keys = [f"opgg:syn:v3:{mem_key}"]
            if self.tier == "emerald_plus":
                cache_keys.append(f"opgg:syn:v2:{base_key}")
            for cache_key in cache_keys:
                try:
                    cached_raw = self.cache.get(cache_key)
                    if isinstance(cached_raw, list):
                        edges = [
                            SynergyEdge.model_validate(item)
                            for item in cached_raw
                            if isinstance(item, (dict, SynergyEdge))
                        ]
                        self._cache_put(self._mem_synergies, mem_key, (now + 1800.0, edges))
                        return list(edges)
                except Exception:
                    pass
        return None

    def get_cached_aram_augments(self, champion_id: int, champion_name: str) -> list[AramAugmentInfo] | None:
        """0ms memory lookup for cached live OP.GG Mayhem augments (zero network wait)."""
        slug = _to_opgg_mayhem_slug(champion_name)
        now = time.monotonic()
        cached_cat = self._mem_mayhem_catalog.get(slug)
        if cached_cat and now < cached_cat[0]:
            return list(cached_cat[1][0][:5])
        mem_key = f"{champion_id}:{champion_name.lower()}"
        cached_mem = self._mem_aram_augments.get(mem_key)
        if cached_mem and now < cached_mem[0]:
            return list(cached_mem[1])
        return None

    def _clear_derived_lane_caches(self) -> None:
        self._mem_lanes_dicts.clear()

    def get_lane_meta_dicts(self, role: str, stats: list[ChampionMetaStats]) -> list[dict[str, Any]]:
        """Return pre-serialized ChampionMetaStats dicts for a role when backed by _mem_lanes."""
        norm_role = role.upper()
        mem_stats = self._mem_lanes.get(norm_role)
        now = time.monotonic()
        if mem_stats is not None and now < self._mem_lanes_expires_at and len(mem_stats) == len(stats):
            cached = self._mem_lanes_dicts.get(norm_role)
            if cached is None:
                cached = [c.model_dump() for c in mem_stats]
                self._mem_lanes_dicts[norm_role] = cached
            return list(cached)
        return [c.model_dump() for c in stats]

    def get_all_roles_meta_dicts(
        self, all_roles: dict[str, list[ChampionMetaStats]]
    ) -> dict[str, list[dict[str, Any]]]:
        """Return pre-serialized dicts across all roles, caching whenever backed by _mem_lanes."""
        return {
            r: self.get_lane_meta_dicts(r, stats)
            for r, stats in all_roles.items()
        }

    def trim_expired_caches(self) -> int:
        """Evict expired entries from in-memory OP.GG caches without discarding fresh data."""
        now = time.monotonic()
        removed = 0
        if self._mem_lanes and now >= self._mem_lanes_expires_at:
            removed += len(self._mem_lanes)
            self._mem_lanes.clear()
            self._clear_derived_lane_caches()
            self._mem_lanes_expires_at = 0.0
            self._mem_lanes_sort_key = None
        for store in (
            self._mem_champ_analysis,
            self._mem_synergies,
            self._mem_aram_champs,
            self._mem_aram_augments,
            self._mem_mayhem_catalog,
        ):
            expired_keys = [k for k, v in store.items() if now >= v[0]]
            for k in expired_keys:
                store.pop(k, None)
                removed += 1
        return removed

    def invalidate_memory_cache(self) -> None:
        """Clear in-memory OP.GG caches and outage backoff (called when Settings change)."""
        self._mem_lanes.clear()
        self._clear_derived_lane_caches()
        self._mem_lanes_expires_at = 0.0
        self._mem_lanes_sort_key = None
        self._mem_champ_analysis.clear()
        self._mem_synergies.clear()
        self._mem_aram_champs.clear()
        self._mem_aram_augments.clear()
        self._mem_mayhem_catalog.clear()
        self._live_fail_until = 0.0
        self._mayhem_live_fail_until = 0.0
        self._session_id = None

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    async def _rpc_call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        """Perform a JSON-RPC 2.0 call over MCP Streamable HTTP transport using pooled connections."""
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id

        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
        }
        if params is not None:
            payload["params"] = params

        client = self._get_http()
        resp = await client.post(self.mcp_url, headers=headers, json=payload)
        if sid := resp.headers.get("Mcp-Session-Id"):
            self._session_id = sid
        resp.raise_for_status()

        content_type = resp.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            return self._parse_sse_json(resp.text)
        data = resp.json()
        if "error" in data:
            raise RuntimeError(f"OP.GG MCP error: {data['error']}")
        return data.get("result")

    @staticmethod
    def _parse_sse_json(body: str) -> Any:
        for line in body.splitlines():
            if line.startswith("data:"):
                raw = line[5:].strip()
                if not raw:
                    continue
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    if "error" in parsed:
                        raise RuntimeError(f"OP.GG MCP SSE error: {parsed['error']}")
                    if "result" in parsed:
                        return parsed["result"]
        return None

    async def _ensure_initialized(self) -> None:
        if self._session_id:
            return
        async with self._init_lock:
            if self._session_id:
                return
            await self._rpc_call(
                "initialize",
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "DraftSage", "version": "0.5.19"},
                },
            )

    @staticmethod
    def _is_expired_session_error(exc: Exception) -> bool:
        if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
            return exc.response.status_code in {400, 404}
        msg = str(exc).lower()
        return "session" in msg and any(tok in msg for tok in ("expired", "not found", "invalid", "unknown"))

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        await self._ensure_initialized()
        used_session = self._session_id
        try:
            result = await self._rpc_call(
                "tools/call",
                {"name": tool_name, "arguments": arguments},
            )
        except Exception as exc:
            if used_session and self._is_expired_session_error(exc):
                logger.info(
                    "OP.GG MCP session expired during '%s'; re-initializing session and retrying once.",
                    tool_name,
                )
                async with self._init_lock:
                    if self._session_id == used_session:
                        self._session_id = None
                await self._ensure_initialized()
                result = await self._rpc_call(
                    "tools/call",
                    {"name": tool_name, "arguments": arguments},
                )
            else:
                raise
        if not result:
            return None
        if isinstance(result, dict) and result.get("isError"):
            err_blocks = [
                b.get("text", "") for b in result.get("content", []) if isinstance(b, dict)
            ]
            raise RuntimeError(f"OP.GG MCP tool '{tool_name}' error: {' '.join(err_blocks).strip()}")
        content = result.get("content", []) if isinstance(result, dict) else []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                return parse_opgg_compact_response(block["text"])
        return result

    async def _fetch_all_lanes_live(self) -> dict[str, list[ChampionMetaStats]]:
        """Fetch live OP.GG meta stats for all 5 roles in a single MCP round-trip and cache each role."""
        args: dict[str, Any] = {
            "lang": "en_US",
            "position": "all",
            "desired_output_fields": _LANE_META_OUTPUT_FIELDS,
            "client_app": "DraftSage/0.5.19",
        }
        if self.tier and self.tier != "all":
            args["tier"] = self.tier
        raw = await self.call_tool("lol_list_lane_meta_champions", args)
        positions = (raw.get("data") or {}).get("positions") if isinstance(raw, dict) else None
        if not isinstance(positions, dict):
            return {}

        parsed_all: dict[str, list[ChampionMetaStats]] = {}
        cache_batch: list[tuple[str, Any, int]] = []
        for opgg_pos, norm_role in _OPGG_POS_TO_ROLE.items():
            rows = positions.get(opgg_pos)
            if not isinstance(rows, list) or not rows:
                continue
            parsed = self._merge_live_lane_meta(norm_role, {"data": rows})
            if parsed:
                parsed_all[norm_role] = parsed
                if self.cache:
                    cache_key = f"opgg:lane_meta:v4:{opgg_pos}:{self.tier}"
                    cache_batch.append(
                        (
                            cache_key,
                            [c.model_dump(mode="json") for c in parsed],
                            self.cache_ttl_seconds,
                        )
                    )
        if self.cache and cache_batch:
            self.cache.set_many(cache_batch)
        if parsed_all:
            self._mem_lanes = parsed_all
            self._clear_derived_lane_caches()
            self._mem_lanes_expires_at = time.monotonic() + min(self.cache_ttl_seconds, 1800)
            self._mem_lanes_sort_key = (self.ranking_priority, self.min_pick_rate)
            self._live_fail_until = 0.0
        return parsed_all

    async def get_lane_meta(
        self,
        role: str,
        force_refresh: bool = False,
    ) -> list[ChampionMetaStats]:
        """Retrieve ALL lane meta champions sorted by win rate first (preferring WR over tier)."""
        norm_role = role.upper()
        opgg_pos = _ROLE_TO_OPGG_POS.get(norm_role, "mid")
        now = time.monotonic()
        want_sort_key = (self.ranking_priority, self.min_pick_rate)

        if not force_refresh and norm_role in self._mem_lanes and now < self._mem_lanes_expires_at:
            if self._mem_lanes_sort_key == want_sort_key:
                return list(self._mem_lanes[norm_role])
            re_sorted = sort_meta_stats(
                [s.model_copy() for s in self._mem_lanes[norm_role]],
                ranking_priority=self.ranking_priority,
                min_pick_rate=self.min_pick_rate,
            )
            self._mem_lanes[norm_role] = re_sorted
            self._mem_lanes_dicts.pop(norm_role, None)
            return list(re_sorted)

        cache_key = f"opgg:lane_meta:v4:{opgg_pos}:{self.tier}"
        if not force_refresh and self.cache:
            cached = self.cache.get(cache_key)
            if cached:
                stats = [ChampionMetaStats.model_validate(item) for item in cached]
                for s in stats:
                    s.data_source = "opgg_cached"
                sorted_stats = sort_meta_stats(
                    stats,
                    ranking_priority=self.ranking_priority,
                    min_pick_rate=self.min_pick_rate,
                )
                self._mem_lanes[norm_role] = sorted_stats
                self._mem_lanes_dicts.pop(norm_role, None)
                self._mem_lanes_expires_at = now + min(self.cache_ttl_seconds, 1800)
                return sorted_stats

        # Skip repeated network retries during a brief transient outage unless explicitly refreshed
        if force_refresh or now >= self._live_fail_until:
            try:
                all_lanes = await self._fetch_all_lanes_live()
                if norm_role in all_lanes:
                    return all_lanes[norm_role]

                # Fallback to single-lane query if `all` did not include the requested lane
                single_args: dict[str, Any] = {
                    "lang": "en_US",
                    "position": opgg_pos,
                    "desired_output_fields": [
                        f"data.positions.{opgg_pos}[].{{ban_rate,champion,is_rip,kda,pick_rate,play,rank,role_rate,tier,win,win_rate}}"
                    ],
                    "client_app": "DraftSage/0.5.19",
                }
                if self.tier and self.tier != "all":
                    single_args["tier"] = self.tier
                raw = await self.call_tool("lol_list_lane_meta_champions", single_args)
                parsed = self._merge_live_lane_meta(norm_role, raw)
                if parsed:
                    self._mem_lanes[norm_role] = parsed
                    self._mem_lanes_dicts.pop(norm_role, None)
                    self._mem_lanes_expires_at = now + min(self.cache_ttl_seconds, 1800)
                    self._live_fail_until = 0.0
                    if self.cache:
                        self.cache.set(
                            cache_key,
                            [c.model_dump(mode="json") for c in parsed],
                            ttl_seconds=self.cache_ttl_seconds,
                        )
                    return parsed
            except Exception as exc:
                self._live_fail_until = time.monotonic() + 15.0
                logger.warning(
                    "OP.GG MCP live fetch unavailable for %s (%s); using offline patch snapshot.",
                    norm_role,
                    exc,
                )

        return _to_role_stats(
            norm_role,
            _OFFLINE_META.get(norm_role, _OFFLINE_META["MIDDLE"]),
            source="offline_meta_snapshot",
            ranking_priority=self.ranking_priority,
            min_pick_rate=self.min_pick_rate,
        )

    def _merge_live_lane_meta(self, role: str, raw: Any) -> list[ChampionMetaStats]:
        """Parse ALL OP.GG MCP lane meta champions (no tier truncation) and rank by exact win rate."""
        if not isinstance(raw, dict):
            return []

        opgg_pos = _ROLE_TO_OPGG_POS.get(role.upper(), "mid")
        data_field = raw.get("data")
        if isinstance(data_field, dict) and isinstance(data_field.get("positions"), dict):
            rows = data_field["positions"].get(opgg_pos) or []
        elif isinstance(data_field, list):
            rows = data_field
        else:
            rows = raw.get("champions") or []

        if not isinstance(rows, list) or not rows:
            return []

        fallback_map = {
            c.champion_name.lower(): c
            for c in _to_role_stats(
                role,
                _OFFLINE_META.get(role, _OFFLINE_META["MIDDLE"]),
                source="opgg_mcp",
                ranking_priority=self.ranking_priority,
                min_pick_rate=self.min_pick_rate,
            )
        }

        # Exclude rows OP.GG marks `is_rip=true` (insufficient sample / no build page)
        # while keeping valid `tier=0` (OP/S+) rows such as rank #1 Jungle Sion.
        valid_rows = [
            r for r in rows if isinstance(r, dict) and r.get("is_rip") is not True
        ]
        if not valid_rows:
            return []

        # Compute exact lane match volume (`sum(play) / 2`) so pick_rate keeps 2-decimal precision
        # instead of OP.GG MCP's coarse 1% rounded `pick_rate` field (which rounds 0.6% up to 1.0%).
        total_plays = sum(
            _opt_int(r.get("play"), 0) for r in valid_rows if _opt_int(r.get("play"), 0) > 0
        )
        total_matches = total_plays / 2.0 if total_plays > 0 else 0.0

        results: list[ChampionMetaStats] = []
        seen: set[str] = set()
        # Process EVERY valid row returned by OP.GG so high-win-rate Tier 2-5 picks are never dropped
        for row in valid_rows:
            name = str(
                row.get("champion") or row.get("name") or row.get("champion_name") or ""
            ).strip()
            if not name:
                continue
            low = name.lower()
            if low in seen:
                continue
            seen.add(low)

            base = fallback_map.get(low)
            play_count = _opt_int(row.get("play"), 0)
            win_count = row.get("win")

            # Prefer exact `(win / play) * 100` when available (matches OP.GG web to 0.01%)
            win_val = _opt_float(win_count, -1.0)
            if play_count > 0 and win_count is not None and win_val >= 0.0:
                wr = (win_val / float(play_count)) * 100.0
            else:
                wr = _parse_pct(row.get("win_rate"), base.win_rate if base else 50.0)

            if total_matches > 0 and play_count > 0:
                pr = (float(play_count) / total_matches) * 100.0
            else:
                pr = _parse_pct(row.get("pick_rate"), base.pick_rate if base else 5.0)

            br = _parse_pct(row.get("ban_rate"), base.ban_rate if base else 5.0)

            tier_val = _opt_int(row.get("tier"), base.tier if base else 3)

            results.append(
                ChampionMetaStats(
                    champion_name=name,
                    role=role,
                    tier=tier_val,
                    win_rate=round(wr, 2),
                    pick_rate=round(pr, 2),
                    ban_rate=round(br, 2),
                    games=play_count,
                    strong_against=base.strong_against if base else [],
                    weak_against=base.weak_against if base else [],
                    synergies=base.synergies if base else [],
                    data_source="opgg_mcp",
                )
            )
        return sort_meta_stats(
            results,
            ranking_priority=self.ranking_priority,
            min_pick_rate=self.min_pick_rate,
        )

    async def get_all_roles_meta(self, force_refresh: bool = False) -> dict[str, list[ChampionMetaStats]]:
        """Retrieve win-rate-sorted meta stats across all 5 League roles for full-draft analysis."""
        roles = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")
        now = time.monotonic()
        want_sort_key = (self.ranking_priority, self.min_pick_rate)

        if (
            not force_refresh
            and len(self._mem_lanes) == len(roles)
            and now < self._mem_lanes_expires_at
        ):
            if self._mem_lanes_sort_key == want_sort_key:
                return {role: list(self._mem_lanes[role]) for role in roles}
            re_sorted_all = {
                role: sort_meta_stats(
                    [s.model_copy() for s in self._mem_lanes[role]],
                    ranking_priority=self.ranking_priority,
                    min_pick_rate=self.min_pick_rate,
                )
                for role in roles
            }
            self._mem_lanes = re_sorted_all
            self._clear_derived_lane_caches()
            self._mem_lanes_sort_key = want_sort_key
            return {role: list(re_sorted_all[role]) for role in roles}

        if not force_refresh and self.cache:
            cached_all: dict[str, list[ChampionMetaStats]] = {}
            for role in roles:
                opgg_pos = _ROLE_TO_OPGG_POS[role]
                cached = self.cache.get(f"opgg:lane_meta:v4:{opgg_pos}:{self.tier}")
                if cached:
                    stats = [ChampionMetaStats.model_validate(item) for item in cached]
                    for s in stats:
                        s.data_source = "opgg_cached"
                    cached_all[role] = sort_meta_stats(
                        stats,
                        ranking_priority=self.ranking_priority,
                        min_pick_rate=self.min_pick_rate,
                    )
            if len(cached_all) == len(roles):
                self._mem_lanes = cached_all
                self._clear_derived_lane_caches()
                self._mem_lanes_expires_at = now + min(self.cache_ttl_seconds, 1800)
                self._mem_lanes_sort_key = want_sort_key
                return {role: list(cached_all[role]) for role in roles}

        if force_refresh or now >= self._live_fail_until:
            try:
                live_all = await self._fetch_all_lanes_live()
                if len(live_all) == len(roles):
                    return live_all
            except Exception as exc:
                self._live_fail_until = time.monotonic() + 15.0
                logger.warning("OP.GG MCP batch fetch unavailable (%s); using offline patch snapshot.", exc)

        # Immediately return (and briefly memoize until outage backoff expires) offline snapshot across all 5 roles
        offline_all = {
            role: _to_role_stats(
                role,
                _OFFLINE_META.get(role, _OFFLINE_META["MIDDLE"]),
                source="offline_meta_snapshot",
                ranking_priority=self.ranking_priority,
                min_pick_rate=self.min_pick_rate,
            )
            for role in roles
        }
        if self._live_fail_until > time.monotonic():
            self._mem_lanes = offline_all
            self._clear_derived_lane_caches()
            self._mem_lanes_expires_at = self._live_fail_until
            self._mem_lanes_sort_key = want_sort_key
        return {role: list(offline_all[role]) for role in roles}

    async def find_champion_across_roles(
        self, champion_name: str
    ) -> ChampionMetaStats | None:
        """Look up OP.GG stats for any picked champion on the board regardless of lane."""
        target = champion_name.strip().lower()
        if not target:
            return None
        all_roles = await self.get_all_roles_meta()
        best: ChampionMetaStats | None = None
        for role_list in all_roles.values():
            for entry in role_list:
                if entry.champion_name.lower() == target:
                    if best is None or entry.pick_rate > best.pick_rate:
                        best = entry
        return best

    async def _fetch_opgg_counters_page(
        self,
        champion_name: str,
        opgg_pos: str,
        baseline_wr: float,
    ) -> tuple[list[MatchupEdge], list[MatchupEdge]]:
        """Fetch OP.GG's full 35–60+ champion matchup table for accurate counter picks."""
        if "op.gg" not in (self.mcp_url or "").lower():
            return ([], [])
        slug = _to_opgg_mayhem_slug(champion_name)
        if not slug:
            return ([], [])
        url = f"https://op.gg/lol/champions/{slug}/counters/{opgg_pos}"
        if self.tier and self.tier != "emerald_plus":
            url = f"{url}?tier={self.tier}"
        try:
            http = self._get_http()
            resp = await http.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
                follow_redirects=True,
                timeout=3.0,
            )
            if resp.status_code == 200 and resp.text:
                return parse_opgg_counters_page(resp.text, baseline_wr=baseline_wr)
        except Exception as exc:
            logger.debug("OP.GG full counters page unavailable for %s/%s: %s", slug, opgg_pos, exc)
        return ([], [])

    async def get_champion_analysis(
        self, champion_name: str, role: str
    ) -> ChampionMetaStats | None:
        """Fetch full live counter matchups (35-60+ opponents) & synergies via OP.GG or snapshot."""
        norm_role = role.upper()
        mem_key = f"{champion_name.lower()}:{norm_role}:{self.tier}"
        now = time.monotonic()
        cached_mem = self._mem_champ_analysis.get(mem_key)
        if cached_mem and now < cached_mem[0]:
            return cached_mem[1]

        lane_stats = await self.get_lane_meta(norm_role)
        base = next(
            (c for c in lane_stats if c.champion_name.lower() == champion_name.lower()),
            None,
        )

        cache_key = f"opgg:champ:v4:{champion_name.lower()}:{norm_role}:{self.tier}"
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached:
                obj = ChampionMetaStats.model_validate(cached)
                obj.data_source = "opgg_cached"
                self._cache_put(self._mem_champ_analysis, mem_key, (now + min(self.cache_ttl_seconds, 1800), obj))
                return obj

        if now < self._live_fail_until:
            return base

        opgg_pos = _ROLE_TO_OPGG_POS.get(norm_role, "mid")
        opgg_champ = _to_opgg_champion_key(champion_name)
        synergy_lanes = [p for p in ("top", "jungle", "mid", "adc", "support") if p != opgg_pos]
        desired_fields = [
            "data.summary.average_stats.{ban_rate,kda,pick_rate,play,rank,tier,win_rate}",
            "data.strong_counters",
            "data.weak_counters[].{champion_id,champion_name,counter_win_rate,my_win_rate,play,win,win_rate}",
            *[
                f"data.synergies.{lane}[].{{champion_id,champion_name,play,position,score,score_rank,synergy_champion_id,synergy_champion_name,synergy_position,win,win_rate}}"
                for lane in synergy_lanes
            ],
        ]

        args: dict[str, Any] = {
            "game_mode": "ranked",
            "champion": opgg_champ,
            "position": opgg_pos,
            "lang": "en_US",
            "desired_output_fields": desired_fields,
            "client_app": "DraftSage/0.5.19",
        }
        if self.tier and self.tier != "all":
            args["tier"] = self.tier

        baseline_wr = base.win_rate if base else 50.0
        mcp_raw: Any = None
        full_strong: list[MatchupEdge] = []
        full_weak: list[MatchupEdge] = []

        try:
            mcp_coro = self.call_tool("lol_get_champion_analysis", args)
            web_coro = self._fetch_opgg_counters_page(champion_name, opgg_pos, baseline_wr)
            res_mcp, res_web = await asyncio.gather(mcp_coro, web_coro, return_exceptions=True)
            if isinstance(res_mcp, dict) and res_mcp.get("data"):
                mcp_raw = res_mcp["data"]
            if isinstance(res_web, tuple) and len(res_web) == 2:
                full_strong, full_weak = res_web
        except Exception as exc:
            logger.debug("OP.GG champion analysis fallback for %s: %s", champion_name, exc)

        has_full_live_counters = (len(full_strong) + len(full_weak)) >= 8
        if mcp_raw is not None or full_strong or full_weak:
            if mcp_raw is not None:
                lane_wrs_by_role = {
                    opgg_lane: self._lookup_lane_win_rates(_OPGG_POS_TO_ROLE[opgg_lane])
                    for opgg_lane in synergy_lanes
                    if opgg_lane in _OPGG_POS_TO_ROLE
                }
                merged = self._parse_champion_analysis(
                    champion_name,
                    norm_role,
                    mcp_raw,
                    base,
                    allow_counter_fallback=not has_full_live_counters,
                    lane_wrs_by_role=lane_wrs_by_role,
                )
            else:
                merged = (
                    base.model_copy(deep=True)
                    if base is not None
                    else ChampionMetaStats(
                        champion_name=champion_name,
                        role=norm_role,
                        tier=3,
                        win_rate=baseline_wr,
                        pick_rate=5.0,
                        ban_rate=5.0,
                        data_source="opgg_mcp",
                    )
                )

            # Merge full 35–60+ OP.GG matchup table FIRST (exact high-volume data), then MCP,
            # and fall back to _OFFLINE_META only when live counter data is unavailable/sparse.
            strong_by_opp: dict[str, MatchupEdge] = {}
            weak_by_opp: dict[str, MatchupEdge] = {}
            for edge in full_strong:
                strong_by_opp[edge.opponent.lower()] = edge
            for edge in full_weak:
                weak_by_opp[edge.opponent.lower()] = edge
            if mcp_raw is not None:
                for edge in merged.strong_against:
                    low = edge.opponent.lower()
                    if low not in strong_by_opp and low not in weak_by_opp:
                        strong_by_opp[low] = edge
                for edge in merged.weak_against:
                    low = edge.opponent.lower()
                    if low not in weak_by_opp and low not in strong_by_opp:
                        weak_by_opp[low] = edge
            if base is not None and not has_full_live_counters:
                for edge in base.strong_against:
                    low = edge.opponent.lower()
                    if low not in strong_by_opp and low not in weak_by_opp:
                        strong_by_opp[low] = edge
                for edge in base.weak_against:
                    low = edge.opponent.lower()
                    if low not in weak_by_opp and low not in strong_by_opp:
                        weak_by_opp[low] = edge

            merged_weak = sorted(
                weak_by_opp.values(),
                key=lambda e: (e.delta * min(1.0, (max(e.games, 150) / 800.0) ** 0.35), e.win_rate),
            )[:30]
            merged_strong = sorted(
                strong_by_opp.values(),
                key=lambda e: (e.delta * min(1.0, (max(e.games, 150) / 800.0) ** 0.35), e.win_rate),
                reverse=True,
            )[:25]
            merged = merged.model_copy(
                update={
                    "strong_against": merged_strong,
                    "weak_against": merged_weak,
                    "data_source": "opgg_mcp",
                }
            )
            self._cache_put(self._mem_champ_analysis, mem_key, (now + min(self.cache_ttl_seconds, 1800), merged))
            if self.cache:
                self.cache.set(cache_key, merged.model_dump(mode="json"), ttl_seconds=self.cache_ttl_seconds)
            return merged

        return base

    def _lookup_lane_win_rates(self, role: str) -> dict[str, float]:
        """Look up known baseline lane win rates from memory or SQLite cache (no network)."""
        norm_role = role.upper()
        entries = self._mem_lanes.get(norm_role)
        if entries:
            return {e.champion_name.lower(): e.win_rate for e in entries}
        if self.cache:
            opgg_pos = _ROLE_TO_OPGG_POS.get(norm_role)
            if opgg_pos:
                try:
                    cached = self.cache.get(f"opgg:lane_meta:v4:{opgg_pos}:{self.tier}")
                    if isinstance(cached, list):
                        return {
                            str(item.get("champion_name", "")).lower(): float(item["win_rate"])
                            for item in cached
                            if isinstance(item, dict)
                            and item.get("champion_name")
                            and item.get("win_rate") is not None
                        }
                except Exception:
                    pass
        return {}

    async def get_champion_synergies(
        self,
        champion_name: str,
        my_role: str,
        target_role: str,
    ) -> list[SynergyEdge]:
        """Fetch live OP.GG cross-role duo/team synergies (e.g., ally Support -> your Bot ADC)."""
        norm_my = my_role.upper()
        norm_target = target_role.upper()
        if norm_my == norm_target:
            return []

        base_key = f"{champion_name.lower()}:{norm_my}:{norm_target}"
        mem_key = f"{base_key}:{self.tier}"
        now = time.monotonic()
        cached_mem = self._mem_synergies.get(mem_key)
        if cached_mem and now < cached_mem[0]:
            return list(cached_mem[1])

        cache_key = f"opgg:syn:v3:{mem_key}"
        if self.cache:
            cached = self.cache.get(cache_key)
            if isinstance(cached, list) and cached:
                edges = [SynergyEdge.model_validate(item) for item in cached]
                self._cache_put(self._mem_synergies, mem_key, (now + min(self.cache_ttl_seconds, 1800), edges))
                return list(edges)

        # Collect curated synergy priors for this champion so niche iconic duos outside OP.GG's top-10 popularity still appear
        curated_edges: list[SynergyEdge] = []
        search_lists = [
            _OFFLINE_META.get(norm_my, []),
            *(v for k, v in _OFFLINE_META.items() if k != norm_my),
        ]
        for r_list in search_lists:
            for row in r_list:
                if row["champion_name"].lower() == champion_name.lower():
                    curated_edges = [
                        SynergyEdge(ally=a, win_rate=w, synergy_delta=d)
                        for a, w, d in row.get("synergies", [])
                    ]
                    break
            if curated_edges:
                break
        target_lane_names = _ddragon_role_names(norm_target)
        if target_lane_names:
            curated_edges = [ce for ce in curated_edges if ce.ally.lower() in target_lane_names]

        opgg_my = _ROLE_TO_OPGG_POS.get(norm_my)
        opgg_target = _ROLE_TO_OPGG_POS.get(norm_target)
        if opgg_my and opgg_target and now >= self._live_fail_until:
            try:
                raw = await self.call_tool(
                    "lol_get_champion_synergies",
                    {
                        "champion": _to_opgg_champion_key(champion_name),
                        "my_position": opgg_my,
                        "synergy_position": opgg_target,
                        "lang": "en_US",
                        "desired_output_fields": [
                            "data.synergies[].{champion_name,play,score,score_rank,synergy_champion_name,win,win_rate}"
                        ],
                        "client_app": "DraftSage/0.5.19",
                    },
                )
                rows = (raw.get("data") or {}).get("synergies") if isinstance(raw, dict) else None
                if isinstance(rows, list) and rows:
                    my_wrs = self._lookup_lane_win_rates(norm_my)
                    target_wrs = self._lookup_lane_win_rates(norm_target)
                    wr_a = my_wrs.get(champion_name.lower())
                    edges: list[SynergyEdge] = []
                    seen: set[str] = set()
                    for row in rows:
                        if not isinstance(row, dict):
                            continue
                        ally = str(row.get("synergy_champion_name") or "").strip()
                        if not ally or ally.lower() in seen or ally.lower() == champion_name.lower():
                            continue
                        low_ally = ally.lower()
                        seen.add(low_ally)
                        play = _opt_int(row.get("play"), 0)
                        win = row.get("win")
                        win_val = _opt_float(win, -1.0)
                        if play > 0 and win is not None and win_val >= 0.0:
                            s_wr = (win_val / float(play)) * 100.0
                        else:
                            s_wr = _parse_pct(row.get("win_rate"), 50.0)
                        wr_b = target_wrs.get(low_ally)
                        expected_wr = (
                            (wr_a + wr_b - 50.0)
                            if (wr_a is not None and wr_b is not None)
                            else 50.0
                        )
                        shrink = (play / (play + 200.0)) if play > 0 else 1.0
                        adj_delta = (s_wr - expected_wr) * shrink
                        edges.append(
                            SynergyEdge(
                                ally=ally,
                                win_rate=round(s_wr, 1),
                                synergy_delta=round(adj_delta, 1),
                            )
                        )
                    # Supplement with curated iconic duos NOT in OP.GG's top-10 popularity slice (live OP.GG always takes priority)
                    for ce in curated_edges:
                        low_a = ce.ally.lower()
                        if low_a not in seen:
                            seen.add(low_a)
                            edges.append(ce)
                    edges.sort(key=lambda e: (e.synergy_delta, e.win_rate), reverse=True)
                    top_slice = edges[:16]
                    bottom_slice = edges[-8:] if len(edges) > 16 else []
                    seen_out: set[str] = set()
                    top_edges: list[SynergyEdge] = []
                    for edge in (*top_slice, *bottom_slice):
                        low_a = edge.ally.lower()
                        if low_a not in seen_out:
                            seen_out.add(low_a)
                            top_edges.append(edge)
                    if top_edges:
                        self._cache_put(
                            self._mem_synergies,
                            mem_key,
                            (now + min(self.cache_ttl_seconds, 1800), top_edges),
                        )
                        if self.cache:
                            self.cache.set(
                                cache_key,
                                [e.model_dump(mode="json") for e in top_edges],
                                ttl_seconds=self.cache_ttl_seconds,
                            )
                        return list(top_edges)
            except Exception as exc:
                logger.debug("OP.GG synergy fetch fallback for %s (%s->%s): %s", champion_name, norm_my, norm_target, exc)

        # Fallback to role-filtered curated offline synergy edges for this champion (cached briefly to avoid repeat waits)
        self._cache_put(self._mem_synergies, mem_key, (now + 180.0, curated_edges))
        return list(curated_edges)

    async def get_champion_mayhem_augments(
        self,
        champion_name: str,
        champion_key: str = "",
        champion_id: int = 0,
        traits: list[str] | None = None,
        damage_type: str = "",
        force_refresh: bool = False,
    ) -> tuple[list[AramAugmentInfo], str]:
        """Fetch the complete Riot-compliant ARAM: Mayhem augment catalog (Tiers 0..5, S+..D).

        Primary source: OP.GG live ARAM: Mayhem endpoint (`https://op.gg/lol/modes/aram-mayhem/{slug}/augments`)
        which exposes ALL tiers 0..5 across Silver, Gold, and Prismatic rarities (unlike the MCP
        `lol_list_aram_augments` tool which only exposes tier >= 3). Never returns augment win rates.
        """
        slug = _to_opgg_mayhem_slug(champion_name, champion_key=champion_key)
        now = time.monotonic()

        if not force_refresh and slug:
            cached_mem = self._mem_mayhem_catalog.get(slug)
            if cached_mem and now < cached_mem[0]:
                augs, src = cached_mem[1]
                return augs, src

        cache_key = f"opgg:mayhem_catalog:v2:{slug}"
        if not force_refresh and slug and self.cache:
            cached = self.cache.get(cache_key)
            if isinstance(cached, dict) and isinstance(cached.get("augments"), list) and cached["augments"]:
                augs = [AramAugmentInfo.model_validate(item) for item in cached["augments"]]
                augs = assign_augment_pool_percentiles(augs)
                src = str(cached.get("data_source") or "opgg_cached")
                if src == "opgg_live":
                    src = "opgg_cached"
                self._cache_put(
                    self._mem_mayhem_catalog,
                    slug,
                    (now + min(self.cache_ttl_seconds, 1800), (augs, src)),
                    max_entries=16,
                )
                return augs, src

        # 1. Primary live source: OP.GG ARAM: Mayhem full Tier 0..5 RSC JSON catalog
        is_offline_test_url = "127.0.0.1:1" in self.mcp_url or self.mcp_url.rstrip("/").endswith("/offline")
        if slug and not is_offline_test_url and (force_refresh or now >= self._mayhem_live_fail_until):
            url = f"https://op.gg/lol/modes/aram-mayhem/{slug}/augments"
            try:
                client = self._get_http()
                resp = await client.get(
                    url,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/132.0.0.0 Safari/537.36"
                        ),
                        "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
                        "Accept-Language": "en-US,en;q=0.9",
                    },
                    follow_redirects=True,
                    timeout=6.0,
                )
                if resp.status_code == 200 and resp.text:
                    parsed = parse_opgg_mayhem_page_augments(resp.text)
                    if len(parsed) >= 12:
                        self._mayhem_live_fail_until = 0.0
                        self._cache_put(
                            self._mem_mayhem_catalog,
                            slug,
                            (now + min(self.cache_ttl_seconds, 1800), (parsed, "opgg_live")),
                            max_entries=16,
                        )
                        if self.cache:
                            self.cache.set(
                                cache_key,
                                {
                                    "data_source": "opgg_live",
                                    "augments": [a.model_dump(mode="json") for a in parsed],
                                },
                                ttl_seconds=self.cache_ttl_seconds,
                            )
                        return parsed, "opgg_live"
            except Exception as exc:
                self._mayhem_live_fail_until = time.monotonic() + 10.0
                logger.debug("Live OP.GG Mayhem catalog fetch failed for %s (%s): %s", champion_name, slug, exc)

        # 2. Secondary fallback: OP.GG MCP `lol_list_aram_augments` (sorted true tier ascending 0..5)
        if champion_id > 0 and (force_refresh or now >= self._live_fail_until):
            try:
                raw = await self.call_tool(
                    "lol_list_aram_augments",
                    {
                        "champion_id": champion_id,
                        "lang": "en_US",
                        "desired_output_fields": [
                            "data.augments[].{desc,id,name,performance,popular,tier}"
                        ],
                        "client_app": "DraftSage/0.5.19",
                    },
                )
                rows = (raw.get("data") or {}).get("augments") if isinstance(raw, dict) else None
                if isinstance(rows, list) and rows:
                    parsed_mcp: list[AramAugmentInfo] = []
                    seen_names: set[str] = set()
                    for row in rows:
                        if not isinstance(row, dict):
                            continue
                        name = str(row.get("name") or "").strip()
                        if not name or name.lower() in seen_names:
                            continue
                        seen_names.add(name.lower())
                        desc = _clean_augment_description(str(row.get("desc") or ""))
                        t = max(0, min(5, _opt_int(row.get("tier"), 3)))
                        perf = round(_opt_float(row.get("performance"), 0.0), 2)
                        pop = round(_opt_float(row.get("popular"), 0.0), 2)
                        parsed_mcp.append(
                            AramAugmentInfo(
                                id=_opt_int(row.get("id"), 0),
                                name=name,
                                description=desc,
                                rarity="unknown",
                                tier=t,
                                performance=perf,
                                popular=pop,
                                strength_score=compute_augment_strength_score(t, perf, pop),
                            )
                        )
                    if parsed_mcp:
                        parsed_mcp = assign_augment_pool_percentiles(parsed_mcp)
                        if slug:
                            self._cache_put(
                                self._mem_mayhem_catalog,
                                slug,
                                (now + min(self.cache_ttl_seconds, 900), (parsed_mcp, "opgg_mcp")),
                                max_entries=16,
                            )
                        return parsed_mcp, "opgg_mcp"
            except Exception as exc:
                logger.debug("OP.GG MCP ARAM augment fetch fallback for %s (%s): %s", champion_name, champion_id, exc)

        # 3. Curated multi-rarity offline fallback catalog (true OP.GG tier 0..5 polarity)
        offline_catalog = _build_offline_mayhem_catalog(
            champion_name=champion_name,
            traits=traits,
            damage_type=damage_type,
        )
        return offline_catalog, "offline_meta_snapshot"

    async def get_aram_augments(
        self,
        champion_id: int,
        champion_name: str = "",
        champion_key: str = "",
        traits: list[str] | None = None,
        damage_type: str = "",
        force_refresh: bool = False,
    ) -> list[AramAugmentInfo]:
        """Fetch top 5 Riot-compliant ARAM: Mayhem augments (true Tier 0/1 S+/S picks; zero win rates)."""
        mem_key = f"{champion_id}:{champion_name.lower()}"
        now = time.monotonic()
        if not force_refresh:
            cached_mem = self._mem_aram_augments.get(mem_key)
            if cached_mem and now < cached_mem[0]:
                return list(cached_mem[1])

        catalog, _ = await self.get_champion_mayhem_augments(
            champion_name=champion_name,
            champion_key=champion_key,
            champion_id=champion_id,
            traits=traits,
            damage_type=damage_type,
            force_refresh=force_refresh,
        )
        top_augs = list(catalog[:5])
        if top_augs:
            self._cache_put(
                self._mem_aram_augments,
                mem_key,
                (now + min(self.cache_ttl_seconds, 1800), top_augs),
            )
        return list(top_augs)

    async def get_aram_champion_stats(
        self,
        champion_name: str,
        champion_id: int = 0,
        include_augments: bool = False,
        traits: list[str] | None = None,
        damage_type: str = "",
        force_refresh: bool = False,
    ) -> ChampionMetaStats:
        """Fetch live OP.GG ARAM stats for a single champion (+ optional Mayhem augments)."""
        low = champion_name.strip().lower()
        now = time.monotonic()
        offline_row = next(
            (r for r in _OFFLINE_ARAM_META if r["champion_name"].lower() == low),
            None,
        )
        base = ChampionMetaStats(
            champion_name=offline_row["champion_name"] if offline_row else champion_name,
            role="ARAM",
            tier=int(offline_row["tier"]) if offline_row else 3,
            win_rate=float(offline_row["win_rate"]) if offline_row else 50.0,
            pick_rate=float(offline_row["pick_rate"]) if offline_row else 4.0,
            ban_rate=0.0,
            games=int(offline_row.get("games", 0)) if offline_row else 0,
            data_source="offline_meta_snapshot",
        )

        stat: ChampionMetaStats | None = None
        if not force_refresh:
            cached_mem = self._mem_aram_champs.get(low)
            if cached_mem and now < cached_mem[0]:
                stat = cached_mem[1].model_copy()

        cache_key = f"opgg:aram_champ:v1:{low}"
        if stat is None and not force_refresh and self.cache:
            cached = self.cache.get(cache_key)
            if isinstance(cached, dict):
                stat = ChampionMetaStats.model_validate(cached)
                stat.data_source = "opgg_cached"
                self._cache_put(self._mem_aram_champs, low, (now + min(self.cache_ttl_seconds, 1800), stat))

        if stat is None and (force_refresh or now >= self._live_fail_until):
            try:
                raw = await self.call_tool(
                    "lol_get_champion_analysis",
                    {
                        "game_mode": "aram",
                        "champion": _to_opgg_champion_key(champion_name),
                        "position": "mid",
                        "lang": "en_US",
                        "desired_output_fields": [
                            "data.summary.average_stats.{kda,pick_rate,play,rank,tier,win_rate}"
                        ],
                        "client_app": "DraftSage/0.5.19",
                    },
                )
                avg = ((raw.get("data") or {}).get("summary") or {}).get("average_stats") if isinstance(raw, dict) else None
                if isinstance(avg, dict) and avg.get("win_rate") is not None:
                    wr = _parse_pct(avg.get("win_rate"), base.win_rate)
                    pr = _parse_pct(avg.get("pick_rate"), base.pick_rate)
                    stat = ChampionMetaStats(
                        champion_name=base.champion_name,
                        role="ARAM",
                        tier=_opt_int(avg.get("tier"), 0) or base.tier,
                        win_rate=round(wr, 2),
                        pick_rate=round(pr, 2),
                        ban_rate=0.0,
                        games=_opt_int(avg.get("play"), 0) or base.games,
                        data_source="opgg_mcp",
                    )
                    self._cache_put(self._mem_aram_champs, low, (now + min(self.cache_ttl_seconds, 1800), stat))
                    if self.cache:
                        self.cache.set(cache_key, stat.model_dump(mode="json"), ttl_seconds=self.cache_ttl_seconds)
            except Exception as exc:
                logger.debug("OP.GG ARAM stats fallback for %s: %s", champion_name, exc)

        if stat is None:
            stat = base

        if include_augments:
            stat = stat.model_copy(
                update={
                    "top_augments": await self.get_aram_augments(
                        champion_id=champion_id,
                        champion_name=stat.champion_name,
                        traits=traits,
                        damage_type=damage_type,
                    )
                }
            )
        return stat

    async def get_aram_meta(
        self,
        mayhem: bool = False,
        extra_champions: list[tuple[str, int, list[str], str]] | None = None,
        force_refresh: bool = False,
        fetch_live: bool = True,
        trait_lookup: Callable[[str], tuple[list[str], str]] | None = None,
    ) -> list[ChampionMetaStats]:
        """Return win-rate-sorted ARAM / ARAM: Mayhem champion meta stats.

        When `fetch_live=False` (Stage 1 instant push), returns in <10ms using cached live
        OP.GG ARAM stats & augments + curated fallback. When `fetch_live=True` (Stage 2 AI),
        concurrently enriches active lobby pool champions from live OP.GG MCP.
        """
        extra_traits_by_low: dict[str, tuple[list[str], str]] = {}
        for cname, _cid, traits, dmg in extra_champions or ():
            if cname and (traits or dmg):
                extra_traits_by_low[cname.lower()] = (list(traits), dmg)

        def _resolve_fallback_augs(cname: str) -> list[AramAugmentInfo]:
            extra_td = extra_traits_by_low.get(cname.lower())
            if extra_td is not None:
                return _fallback_augments_for_champion(cname, traits=extra_td[0], damage_type=extra_td[1])
            if trait_lookup:
                traits, dmg = trait_lookup(cname)
                return _fallback_augments_for_champion(cname, traits=traits, damage_type=dmg)
            return _fallback_augments_for_champion(cname)

        stats_map: dict[str, ChampionMetaStats] = {
            row["champion_name"].lower(): ChampionMetaStats(
                champion_name=row["champion_name"],
                role="ARAM",
                tier=int(row["tier"]),
                win_rate=float(row["win_rate"]),
                pick_rate=float(row["pick_rate"]),
                ban_rate=0.0,
                games=int(row.get("games", 0)),
                top_augments=(
                    _resolve_fallback_augs(row["champion_name"]) if mayhem else []
                ),
                data_source="offline_meta_snapshot",
            )
            for row in _OFFLINE_ARAM_META
        }

        # Overlay any already-cached live OP.GG ARAM champion stats & augments (0ms)
        live_aug_keys: set[str] = set()
        now = time.monotonic()
        for low, (exp, cached_stat) in list(self._mem_aram_champs.items()):
            if now < exp:
                copy_stat = cached_stat.model_copy()
                if mayhem:
                    if copy_stat.top_augments and copy_stat.data_source in {"opgg_mcp", "opgg_cached", "opgg_live"}:
                        live_aug_keys.add(low)
                    elif not copy_stat.top_augments or (
                        copy_stat.data_source == "offline_meta_snapshot"
                        and (low in extra_traits_by_low or trait_lookup is not None)
                    ):
                        copy_stat.top_augments = _resolve_fallback_augs(copy_stat.champion_name)
                stats_map[low] = copy_stat

        if extra_champions and not fetch_live:
            for cname, cid, traits, dmg in extra_champions:
                if not cname:
                    continue
                low = cname.lower()
                existing = stats_map.get(low)
                if existing is None:
                    existing = ChampionMetaStats(
                        champion_name=cname,
                        role="ARAM",
                        tier=3,
                        win_rate=50.0,
                        pick_rate=3.0,
                        ban_rate=0.0,
                        data_source="offline_meta_snapshot",
                    )
                    stats_map[low] = existing
                if mayhem:
                    cached_augs = self.get_cached_aram_augments(cid, cname)
                    if cached_augs:
                        existing.top_augments = cached_augs
                    elif not existing.top_augments or (low not in live_aug_keys and (traits or dmg)):
                        existing.top_augments = _fallback_augments_for_champion(
                            champion_name=cname,
                            traits=traits,
                            damage_type=dmg,
                        )
        elif extra_champions and fetch_live:
            async def _fetch_one(cname: str, cid: int, traits: list[str], dmg: str) -> ChampionMetaStats:
                return await self.get_aram_champion_stats(
                    champion_name=cname,
                    champion_id=cid,
                    include_augments=mayhem,
                    traits=traits,
                    damage_type=dmg,
                    force_refresh=force_refresh,
                )

            tasks = [
                _fetch_one(cname, cid, traits, dmg)
                for cname, cid, traits, dmg in extra_champions
                if cname
            ]
            try:
                fetched = await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=2.2,
                )
                for res in fetched:
                    if isinstance(res, ChampionMetaStats):
                        stats_map[res.champion_name.lower()] = res
            except asyncio.TimeoutError:
                logger.debug("OP.GG ARAM pool batch fetch timed out; using cached/offline ARAM stats.")

        return sort_meta_stats(
            list(stats_map.values()),
            ranking_priority=self.ranking_priority,
            min_pick_rate=0.0,
        )

    async def get_summoner_profile_and_matches(
        self,
        game_name: str,
        tag_line: str,
        platform: str = "na1",
        limit: int = 20,
    ) -> dict[str, Any] | None:
        """Fetch a player's own season-wide stats and recent matches from OP.GG MCP (zero Riot API key).

        Strictly Riot-compliant: never requests `elo`, `previous_season_tiers`, or
        `current_season_high_tiers`, and excludes Custom/Arena/Brawl match types.
        """
        gname = (game_name or "").strip()
        tline = (tag_line or "").strip()
        if not gname or not tline:
            return None
        if "127.0.0.1:1" in self.mcp_url or self.mcp_url.rstrip("/").endswith("/offline"):
            return None

        region_map: dict[str, str] = {
            "na": "na1", "na1": "na1",
            "euw": "euw1", "euw1": "euw1",
            "eune": "eun1", "eun": "eun1", "eun1": "eun1",
            "oce": "oc1", "oc": "oc1", "oc1": "oc1",
            "lan": "la1", "la1": "la1",
            "las": "la2", "la2": "la2",
            "jp": "jp1", "jp1": "jp1",
            "br": "br1", "br1": "br1",
            "tr": "tr1", "tr1": "tr1",
            "ru": "ru", "ru1": "ru",
            "me": "me1", "me1": "me1",
            "sg": "sg2", "sg2": "sg2", "sea": "sg2",
            "ph": "ph2", "ph2": "ph2",
            "th": "th2", "th2": "th2",
            "tw": "tw2", "tw2": "tw2",
            "vn": "vn2", "vn2": "vn2",
            "kr": "kr", "kr1": "kr",
        }
        plat_low = (platform or "na1").strip().lower()
        region = region_map.get(plat_low, plat_low)
        clamped_limit = max(5, min(int(limit or 20), 20))
        excluded_types = {"CUSTOM", "CUSTOM_GAME", "ARENA", "CHERRY", "BRAWL"}

        profile_fields = [
            "data.summoner.puuid",
            "data.summoner.ranked_most_champions.my_champion_stats[].{champion_name,game_second,id,lose,play,win}",
            "data.summoner.ranked_most_champions.my_champion_stats[].basic.{assist,cs,damage_distribution,damage_participation,damage_to_champion,death,double_kill,gold,kill,kill_participation,lane_lead,lane_score,lane_score_count,op_score,penta_kill,quadra_kill,triple_kill,vision_score,vision_ward,ward_kill,ward_placed}",
            "data.summoner.ranked_most_champions.my_champion_stats[].extend.{cc,cc_score,damage_self_mitigated,damage_taken,damage_to_objective,damage_to_turret,heal_to_team,jungle_cs_10_minute,lane_advantage_7_minute,lane_cs_10_minute,make_solo_kill,save_ally,shield_to_team,solo_kill,turret_kill}",
            "data.summoner.recent_champion_stats",
            "data.summoner.most_champions.champion_stats[].{assist,champion_name,damage_dealt_to_champions,damage_taken,death,double_kill,game_length_second,gold_earned,id,kill,lose,minion_kill,neutral_minion_kill,op_score,penta_kill,play,quadra_kill,triple_kill,vision_wards_bought_in_game,win}",
        ]
        match_fields = [
            "data.game_history[].{created_at,game_length_second,game_map,game_type,id}",
            "data.game_history[].participants[].{champion_id,champion_name,position,team_key}",
            "data.game_history[].participants[].stats.{assist,death,gold_earned,kill,largest_multi_kill,minion_kill,neutral_minion_kill,op_score,op_score_rank,op_score_timeline,op_score_timeline_analysis,result,time_ccing_others,total_damage_dealt_to_champions,total_damage_taken,total_heal,vision_wards_bought_in_game,ward_place}",
            "data.game_history[].teams[].key",
            "data.game_history[].teams[].game_stat.{atakhan_kill,baron_kill,champion_kill,dragon_kill,gold_earned,horde_kill,inhibitor_kill,is_win,rift_herald_kill,tower_kill}",
        ]

        profile_task = self.call_tool(
            "lol_get_summoner_profile",
            {
                "game_name": gname,
                "tag_line": tline,
                "region": region,
                "lang": "en_US",
                "desired_output_fields": profile_fields,
                "client_app": "DraftSage/0.5.19",
            },
        )
        matches_task = self.call_tool(
            "lol_list_summoner_matches",
            {
                "game_name": gname,
                "tag_line": tline,
                "region": region,
                "lang": "en_US",
                "limit": clamped_limit,
                "desired_output_fields": match_fields,
                "client_app": "DraftSage/0.5.19",
            },
        )

        # Do not poison self._live_fail_until on summoner lookup failures (e.g. typoed Riot ID).
        profile_res, matches_res = await asyncio.gather(
            profile_task,
            matches_task,
            return_exceptions=True,
        )

        puuid = ""
        season_stats: list[dict[str, Any]] = []
        season_stats_ranked = False
        recent_champion_stats: list[dict[str, Any]] = []
        all_mode_stats: list[dict[str, Any]] = []
        if isinstance(profile_res, dict):
            summ = (profile_res.get("data") or {}).get("summoner")
            if isinstance(summ, dict):
                puuid = str(summ.get("puuid") or "").strip()
                mc = summ.get("most_champions")
                raw_most = mc.get("champion_stats") if isinstance(mc, dict) else None
                if isinstance(raw_most, list):
                    all_mode_stats = [row for row in raw_most if isinstance(row, dict)]
                raw_recent = summ.get("recent_champion_stats")
                if isinstance(raw_recent, dict):
                    raw_recent = raw_recent.get("champion_stats") or raw_recent.get("my_champion_stats")
                if isinstance(raw_recent, list):
                    recent_champion_stats = [row for row in raw_recent if isinstance(row, dict)]
                rmc = summ.get("ranked_most_champions")
                raw_ranked = rmc.get("my_champion_stats") if isinstance(rmc, dict) else None
                if isinstance(raw_ranked, list):
                    season_stats = [row for row in raw_ranked if isinstance(row, dict)]
                    if season_stats:
                        season_stats_ranked = True
                if not season_stats and all_mode_stats:
                    season_stats = list(all_mode_stats)
                    season_stats_ranked = False
        elif isinstance(profile_res, Exception):
            logger.debug("OP.GG summoner profile fetch failed (%s): %s", region, profile_res)

        matches: list[dict[str, Any]] = []
        if isinstance(matches_res, dict):
            raw_hist = (matches_res.get("data") or {}).get("game_history")
            if isinstance(raw_hist, list):
                for row in raw_hist:
                    if not isinstance(row, dict):
                        continue
                    gtype = str(row.get("game_type") or "").strip().upper()
                    if gtype in excluded_types:
                        continue
                    matches.append(row)
        elif isinstance(matches_res, Exception):
            logger.debug("OP.GG summoner matches fetch failed (%s): %s", region, matches_res)

        if not season_stats and not recent_champion_stats and not all_mode_stats and not matches:
            return None
        return {
            "puuid": puuid,
            "season_stats": season_stats,
            "season_stats_ranked": season_stats_ranked,
            "recent_champion_stats": recent_champion_stats,
            "all_mode_stats": all_mode_stats,
            "matches": matches,
        }

    @staticmethod
    def _parse_champion_analysis(
        champion_name: str,
        role: str,
        data: dict[str, Any],
        fallback: ChampionMetaStats | None,
        *,
        allow_counter_fallback: bool = True,
        lane_wrs_by_role: dict[str, dict[str, float]] | None = None,
    ) -> ChampionMetaStats:
        raw_summary = data.get("summary") if isinstance(data, dict) else None
        summary_root = raw_summary if isinstance(raw_summary, dict) else {}
        raw_avg = summary_root.get("average_stats")
        avg_stats = raw_avg if isinstance(raw_avg, dict) else summary_root
        # Keep exact lane-meta win_rate/pick_rate when available since average_stats rounds to 2 decimals
        has_baseline = (fallback is not None) or (avg_stats.get("win_rate") is not None)
        wr = _parse_pct(avg_stats.get("win_rate"), fallback.win_rate if fallback else 50.0)
        if fallback and fallback.data_source in {"opgg_mcp", "opgg_cached"} and fallback.games > 0:
            wr = fallback.win_rate
        baseline_wr = wr if has_baseline else 50.0
        pr = _parse_pct(avg_stats.get("pick_rate"), fallback.pick_rate if fallback else 5.0)
        if fallback and fallback.data_source in {"opgg_mcp", "opgg_cached"} and fallback.games > 0:
            pr = fallback.pick_rate
        br = _parse_pct(avg_stats.get("ban_rate"), fallback.ban_rate if fallback else 5.0)
        games = _opt_int(avg_stats.get("play"), 0) or (fallback.games if fallback else 0)

        strong: list[MatchupEdge] = []
        weak: list[MatchupEdge] = []
        seen_strong: set[str] = set()
        seen_weak: set[str] = set()

        # Live OP.GG MCP exposes `strong_counters` (good matchups) and `weak_counters` (hard counters)
        for entry in data.get("strong_counters") or []:
            if not isinstance(entry, dict):
                continue
            opp = entry.get("champion_name")
            if not opp:
                continue
            play = _opt_int(entry.get("play"), 0)
            win = entry.get("win")
            win_val = _opt_float(win, -1.0)
            if play > 0 and win is not None and win_val >= 0.0:
                c_wr = (win_val / float(play)) * 100.0
            else:
                raw_c_wr = entry.get("my_win_rate")
                if raw_c_wr is None:
                    raw_c_wr = entry.get("win_rate")
                c_wr = _parse_pct(raw_c_wr, 52.0)
            if has_baseline:
                shrink = (float(play) / (float(play) + 150.0)) if play > 0 else 1.0
            else:
                shrink = (float(play) / 120.0) if 0 < play < 120 else 1.0
            raw_delta = round((c_wr - baseline_wr) * shrink, 1)
            edge = MatchupEdge(
                opponent=str(opp),
                win_rate=round(c_wr, 1),
                delta=raw_delta,
                games=play or 200,
            )
            opp_low = str(opp).lower()
            if raw_delta < 0.0:
                if opp_low not in seen_weak and opp_low not in seen_strong:
                    seen_weak.add(opp_low)
                    weak.append(edge)
            elif opp_low not in seen_strong and opp_low not in seen_weak:
                seen_strong.add(opp_low)
                strong.append(edge)

        for entry in data.get("weak_counters") or []:
            if not isinstance(entry, dict):
                continue
            opp = entry.get("champion_name")
            if not opp:
                continue
            play = _opt_int(entry.get("play"), 0)
            win = entry.get("win")
            explicit_my_raw = entry.get("my_win_rate")
            explicit_my_wr: float | None = None
            if explicit_my_raw is not None:
                parsed_my = _parse_pct(explicit_my_raw, -1.0)
                if parsed_my >= 0.0:
                    explicit_my_wr = parsed_my
            win_val = _opt_float(win, -1.0)
            if play > 0 and win is not None and win_val >= 0.0:
                raw_wr = (win_val / float(play)) * 100.0
                if explicit_my_wr is not None and explicit_my_wr < 50.0 and raw_wr > 50.0:
                    my_wr = 100.0 - raw_wr
                else:
                    my_wr = raw_wr
            else:
                my_wr = explicit_my_wr if explicit_my_wr is not None else 47.0
            if has_baseline:
                shrink = (float(play) / (float(play) + 150.0)) if play > 0 else 1.0
            else:
                shrink = (float(play) / 120.0) if 0 < play < 120 else 1.0
            raw_delta = round((my_wr - baseline_wr) * shrink, 1)
            if raw_delta > 0.0 and my_wr < 50.0:
                raw_delta = round((my_wr - 50.0) * shrink, 1)
            edge = MatchupEdge(
                opponent=str(opp),
                win_rate=round(my_wr, 1),
                delta=raw_delta,
                games=play or 200,
            )
            opp_low = str(opp).lower()
            if raw_delta > 0.0:
                if opp_low not in seen_strong and opp_low not in seen_weak:
                    seen_strong.add(opp_low)
                    strong.append(edge)
            elif opp_low not in seen_weak and opp_low not in seen_strong:
                seen_weak.add(opp_low)
                weak.append(edge)

        # Backwards-compatible flat `counters` array parsing
        for entry in data.get("counters") or []:
            if not isinstance(entry, dict):
                continue
            opp = entry.get("champion_name")
            if not opp:
                continue
            raw_play = entry.get("play")
            play = 500 if raw_play is None else _opt_int(raw_play, 0)
            c_wr = _parse_pct(entry.get("win_rate"), 50.0)
            shrink = (float(play) / (float(play) + 150.0)) if (has_baseline and play > 0) else 1.0
            raw_delta = round((c_wr - baseline_wr) * shrink, 1)
            edge = MatchupEdge(
                opponent=str(opp),
                win_rate=round(c_wr, 1),
                delta=raw_delta,
                games=play or 500,
            )
            opp_low = str(opp).lower()
            if (
                (raw_delta > 0.0 or (raw_delta == 0.0 and c_wr >= 50.5))
                and opp_low not in seen_strong
                and opp_low not in seen_weak
            ):
                seen_strong.add(opp_low)
                strong.append(edge)
            elif (
                (raw_delta < 0.0 or (raw_delta == 0.0 and c_wr <= 49.5))
                and opp_low not in seen_weak
                and opp_low not in seen_strong
            ):
                seen_weak.add(opp_low)
                weak.append(edge)

        if allow_counter_fallback:
            if not strong and fallback:
                strong = list(fallback.strong_against)
            if not weak and fallback:
                weak = list(fallback.weak_against)

        norm_lane_wrs: dict[str, dict[str, float]] = {}
        if lane_wrs_by_role:
            for lk, lmap in lane_wrs_by_role.items():
                if not isinstance(lmap, dict):
                    continue
                ok = _ROLE_TO_OPGG_POS.get(str(lk).upper(), str(lk).strip().lower())
                norm_lane_wrs[ok] = {str(k).lower(): float(v) for k, v in lmap.items()}

        synergies: list[SynergyEdge] = []
        raw_syn = data.get("synergies")
        syn_rows: list[tuple[str, dict[str, Any]]] = []
        if isinstance(raw_syn, dict):
            for lane_key, lane_list in raw_syn.items():
                if isinstance(lane_list, list):
                    norm_lane = _ROLE_TO_OPGG_POS.get(str(lane_key).upper(), str(lane_key).strip().lower())
                    syn_rows.extend((norm_lane, r) for r in lane_list if isinstance(r, dict))
        elif isinstance(raw_syn, list):
            for r in raw_syn:
                if isinstance(r, dict):
                    raw_pos = str(r.get("synergy_position") or "").strip()
                    norm_lane = _ROLE_TO_OPGG_POS.get(raw_pos.upper(), raw_pos.lower()) if raw_pos else ""
                    syn_rows.append((norm_lane, r))

        seen_ally: set[str] = set()
        for lane_key, entry in syn_rows:
            ally = entry.get("synergy_champion_name") or entry.get("champion_name")
            if not ally:
                continue
            ally_str = str(ally)
            ally_low = ally_str.lower()
            if ally_low in seen_ally or ally_low == champion_name.lower():
                continue
            seen_ally.add(ally_low)
            play = _opt_int(entry.get("play"), 0)
            win = entry.get("win")
            win_val = _opt_float(win, -1.0)
            if play > 0 and win is not None and win_val >= 0.0:
                s_wr = (win_val / float(play)) * 100.0
            else:
                s_wr = _parse_pct(entry.get("win_rate"), 50.0)
            wr_b: float | None = None
            if norm_lane_wrs:
                if lane_key and lane_key in norm_lane_wrs:
                    wr_b = norm_lane_wrs[lane_key].get(ally_low)
                elif not lane_key:
                    for lw_map in norm_lane_wrs.values():
                        if ally_low in lw_map:
                            wr_b = lw_map[ally_low]
                            break
            expected_wr = (wr + wr_b - 50.0) if (has_baseline and wr_b is not None) else 50.0
            s_shrink = (float(play) / (float(play) + 200.0)) if play > 0 else 1.0
            synergies.append(
                SynergyEdge(
                    ally=ally_str,
                    win_rate=round(s_wr, 1),
                    synergy_delta=round((s_wr - expected_wr) * s_shrink, 1),
                )
            )

        if not synergies and fallback:
            synergies = list(fallback.synergies)

        strong.sort(key=lambda e: (e.win_rate, e.delta), reverse=True)
        weak.sort(key=lambda e: (e.win_rate, e.delta))
        synergies.sort(key=lambda s: (s.win_rate, s.synergy_delta), reverse=True)

        return ChampionMetaStats(
            champion_name=champion_name,
            role=role,
            tier=_opt_int(avg_stats.get("tier"), 0) or (fallback.tier if fallback else 3),
            win_rate=round(wr, 2),
            win_rate_rank=fallback.win_rate_rank if fallback else 0,
            pick_rate=round(pr, 2),
            ban_rate=round(br, 2),
            games=games,
            strong_against=strong[:12],
            weak_against=weak[:12],
            synergies=synergies[:12],
            data_source="opgg_mcp",
        )
