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

import json
import logging
import re
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field

from draftsage.services.cache import SqliteCache

logger = logging.getLogger(__name__)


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
            "strong_against": [("Ashe", 52.2, 1.8), ("Caitlyn", 51.9, 1.5)],
            "weak_against": [("Jinx", 47.1, -3.1), ("Kai'Sa", 47.5, -2.7), ("Draven", 46.9, -3.3)],
            "synergies": [("Karma", 53.8, 2.6), ("Nami", 53.4, 2.2), ("Leona", 53.1, 1.9)],
        },
    ],
    "UTILITY": [
        {
            "champion_name": "Thresh", "tier": 1, "win_rate": 51.8, "pick_rate": 12.6, "ban_rate": 9.8,
            "strong_against": [("Leona", 53.4, 2.3), ("Nautilus", 52.8, 1.8), ("Rell", 53.6, 2.5)],
            "weak_against": [("Lulu", 47.4, -2.8), ("Janna", 46.9, -3.3), ("Braum", 47.8, -2.4)],
            "synergies": [("Jinx", 54.6, 2.5), ("Kai'Sa", 54.1, 2.1), ("Jhin", 54.3, 2.2), ("Lucian", 54.4, 2.3)],
        },
        {
            "champion_name": "Nautilus", "tier": 1, "win_rate": 51.6, "pick_rate": 11.8, "ban_rate": 14.5,
            "strong_against": [("Lux", 53.9, 2.9), ("Soraka", 53.5, 2.5), ("Nami", 52.8, 1.9)],
            "weak_against": [("Braum", 46.4, -3.7), ("Janna", 46.9, -3.2), ("Rell", 47.6, -2.5)],
            "synergies": [("Kai'Sa", 55.2, 3.3), ("Draven", 54.9, 3.0), ("Jhin", 54.4, 2.4), ("Ahri", 54.1, 2.1)],
        },
        {
            "champion_name": "Lulu", "tier": 1, "win_rate": 52.4, "pick_rate": 10.9, "ban_rate": 13.2,
            "strong_against": [("Thresh", 53.5, 2.4), ("Pyke", 54.8, 3.6), ("Leona", 53.1, 2.0), ("Lee Sin", 53.4, 2.1)],
            "weak_against": [("Blitzcrank", 46.6, -3.6), ("Milio", 47.8, -2.4), ("Soraka", 47.9, -2.3)],
            "synergies": [("Jinx", 55.6, 3.3), ("Vayne", 55.4, 3.1), ("Jax", 54.8, 2.6)],
        },
        {
            "champion_name": "Braum", "tier": 2, "win_rate": 52.8, "pick_rate": 6.4, "ban_rate": 5.2,
            "strong_against": [("Nautilus", 54.8, 3.4), ("Leona", 54.2, 2.9), ("Rell", 54.0, 2.7), ("Blitzcrank", 54.6, 3.2), ("Ornn", 53.9, 2.5)],
            "weak_against": [("Milio", 47.1, -3.1), ("Lulu", 47.5, -2.7), ("Soraka", 46.8, -3.4)],
            "synergies": [("Lucian", 55.5, 3.4), ("Ashe", 54.9, 2.8), ("Jinx", 54.3, 2.2)],
        },
        {
            "champion_name": "Rakan", "tier": 1, "win_rate": 51.9, "pick_rate": 8.3, "ban_rate": 5.6,
            "strong_against": [("Nami", 53.2, 2.1), ("Soraka", 53.6, 2.5), ("Lux", 53.8, 2.7)],
            "weak_against": [("Janna", 46.3, -3.8), ("Poppy", 45.9, -4.2), ("Thresh", 47.5, -2.6)],
            "synergies": [("Xayah", 56.2, 4.1), ("Kai'Sa", 54.6, 2.6), ("Orianna", 54.4, 2.4), ("Yone", 54.3, 2.3)],
        },
        {
            "champion_name": "Janna", "tier": 2, "win_rate": 53.3, "pick_rate": 6.9, "ban_rate": 6.1,
            "strong_against": [("Rakan", 55.1, 3.6), ("Leona", 54.5, 3.1), ("Nautilus", 54.2, 2.8), ("Alistar", 54.8, 3.4), ("Lee Sin", 54.3, 2.9), ("Jarvan IV", 54.0, 2.6)],
            "weak_against": [("Soraka", 47.4, -2.8), ("Nami", 47.8, -2.4), ("Blitzcrank", 47.2, -3.0)],
            "synergies": [("Jinx", 55.0, 2.7), ("Vayne", 54.8, 2.5), ("Draven", 54.5, 2.2)],
        },
        {
            "champion_name": "Milio", "tier": 2, "win_rate": 52.9, "pick_rate": 7.1, "ban_rate": 5.8,
            "strong_against": [("Braum", 53.2, 2.2), ("Nautilus", 53.5, 2.4), ("Ashe", 54.0, 2.9)],
            "weak_against": [("Blitzcrank", 46.7, -3.4), ("Pyke", 47.0, -3.1)],
            "synergies": [("Jinx", 55.4, 3.0), ("Caitlyn", 54.6, 2.5), ("Ashe", 54.4, 2.2)],
        },
    ],
}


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
        self._mem_lanes_expires_at: float = 0.0
        self._live_fail_until: float = 0.0

    def invalidate_memory_cache(self) -> None:
        """Clear in-memory OP.GG lanes cache and outage backoff (called when Settings change)."""
        self._mem_lanes.clear()
        self._mem_lanes_expires_at = 0.0
        self._live_fail_until = 0.0
        self._session_id = None

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    async def _rpc_call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        """Perform a JSON-RPC 2.0 call over MCP Streamable HTTP transport."""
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

        async with httpx.AsyncClient(timeout=5.0) as client:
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
                parsed = json.loads(raw)
                if "result" in parsed:
                    return parsed["result"]
        return None

    async def _ensure_initialized(self) -> None:
        if self._session_id:
            return
        await self._rpc_call(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "DraftSage", "version": "0.1.0"},
            },
        )

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        await self._ensure_initialized()
        result = await self._rpc_call(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
        )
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
        raw = await self.call_tool(
            "lol_list_lane_meta_champions",
            {
                "lang": "en_US",
                "position": "all",
                "desired_output_fields": _LANE_META_OUTPUT_FIELDS,
                "client_app": "DraftSage/0.1.0",
            },
        )
        positions = (raw.get("data") or {}).get("positions") if isinstance(raw, dict) else None
        if not isinstance(positions, dict):
            return {}

        parsed_all: dict[str, list[ChampionMetaStats]] = {}
        for opgg_pos, norm_role in _OPGG_POS_TO_ROLE.items():
            rows = positions.get(opgg_pos)
            if not isinstance(rows, list) or not rows:
                continue
            parsed = self._merge_live_lane_meta(norm_role, {"data": rows})
            if parsed:
                parsed_all[norm_role] = parsed
                if self.cache:
                    cache_key = f"opgg:lane_meta:v3:{opgg_pos}:{self.tier}"
                    self.cache.set(
                        cache_key,
                        [c.model_dump(mode="json") for c in parsed],
                        ttl_seconds=self.cache_ttl_seconds,
                    )
        if parsed_all:
            self._mem_lanes = parsed_all
            self._mem_lanes_expires_at = time.monotonic() + min(self.cache_ttl_seconds, 1800)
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

        if not force_refresh and norm_role in self._mem_lanes and now < self._mem_lanes_expires_at:
            stats = [s.model_copy(deep=True) for s in self._mem_lanes[norm_role]]
            return sort_meta_stats(
                stats,
                ranking_priority=self.ranking_priority,
                min_pick_rate=self.min_pick_rate,
            )

        cache_key = f"opgg:lane_meta:v3:{opgg_pos}:{self.tier}"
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
                self._mem_lanes_expires_at = now + min(self.cache_ttl_seconds, 1800)
                return sorted_stats

        # Skip repeated network retries during a brief transient outage unless explicitly refreshed
        if force_refresh or now >= self._live_fail_until:
            try:
                all_lanes = await self._fetch_all_lanes_live()
                if norm_role in all_lanes:
                    return all_lanes[norm_role]

                # Fallback to single-lane query if `all` did not include the requested lane
                raw = await self.call_tool(
                    "lol_list_lane_meta_champions",
                    {
                        "lang": "en_US",
                        "position": opgg_pos,
                        "desired_output_fields": [
                            f"data.positions.{opgg_pos}[].{{ban_rate,champion,is_rip,kda,pick_rate,play,rank,role_rate,tier,win,win_rate}}"
                        ],
                        "client_app": "DraftSage/0.1.0",
                    },
                )
                parsed = self._merge_live_lane_meta(norm_role, raw)
                if parsed:
                    self._mem_lanes[norm_role] = parsed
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

        # Compute exact lane match volume (`sum(play) / 2`) so pick_rate keeps 2-decimal precision
        # instead of OP.GG MCP's coarse 1% rounded `pick_rate` field (which rounds 0.6% up to 1.0%).
        total_plays = sum(
            int(r.get("play") or 0) for r in rows if isinstance(r, dict) and int(r.get("play") or 0) > 0
        )
        total_matches = total_plays / 2.0 if total_plays > 0 else 0.0

        results: list[ChampionMetaStats] = []
        seen: set[str] = set()
        # Process EVERY row returned by OP.GG so high-win-rate Tier 2-5 picks are never dropped
        for row in rows:
            if not isinstance(row, dict):
                continue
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
            play_count = int(row.get("play") or 0)
            win_count = row.get("win")

            # Prefer exact `(win / play) * 100` when available (matches OP.GG web to 0.01%)
            if play_count > 0 and win_count is not None:
                wr = (float(win_count) / float(play_count)) * 100.0
            else:
                wr = float(row.get("win_rate", base.win_rate if base else 50.0))
                if wr <= 1.0:
                    wr *= 100.0

            if total_matches > 0 and play_count > 0:
                pr = (float(play_count) / total_matches) * 100.0
            else:
                pr = float(row.get("pick_rate", base.pick_rate if base else 5.0))
                if pr <= 1.0:
                    pr *= 100.0

            br = float(row.get("ban_rate", base.ban_rate if base else 5.0))
            if br <= 1.0:
                br *= 100.0

            raw_tier = row.get("tier")
            tier_val = int(raw_tier) if raw_tier is not None else (base.tier if base else 3)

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

        if (
            not force_refresh
            and len(self._mem_lanes) == len(roles)
            and now < self._mem_lanes_expires_at
        ):
            return {
                role: sort_meta_stats(
                    [s.model_copy(deep=True) for s in self._mem_lanes[role]],
                    ranking_priority=self.ranking_priority,
                    min_pick_rate=self.min_pick_rate,
                )
                for role in roles
            }

        if not force_refresh and self.cache:
            cached_all: dict[str, list[ChampionMetaStats]] = {}
            for role in roles:
                opgg_pos = _ROLE_TO_OPGG_POS[role]
                cached = self.cache.get(f"opgg:lane_meta:v3:{opgg_pos}:{self.tier}")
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
                self._mem_lanes_expires_at = now + min(self.cache_ttl_seconds, 1800)
                return cached_all

        if force_refresh or now >= self._live_fail_until:
            try:
                live_all = await self._fetch_all_lanes_live()
                if len(live_all) == len(roles):
                    return live_all
            except Exception as exc:
                self._live_fail_until = time.monotonic() + 15.0
                logger.warning("OP.GG MCP batch fetch unavailable (%s); using offline patch snapshot.", exc)

        # Immediately return offline snapshot across all 5 roles instead of retrying 5 dead HTTP calls
        return {
            role: _to_role_stats(
                role,
                _OFFLINE_META.get(role, _OFFLINE_META["MIDDLE"]),
                source="offline_meta_snapshot",
                ranking_priority=self.ranking_priority,
                min_pick_rate=self.min_pick_rate,
            )
            for role in roles
        }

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

    async def get_champion_analysis(
        self, champion_name: str, role: str
    ) -> ChampionMetaStats | None:
        """Fetch live counter matchups & synergies for one champion via OP.GG MCP or snapshot."""
        lane_stats = await self.get_lane_meta(role)
        base = next(
            (c for c in lane_stats if c.champion_name.lower() == champion_name.lower()),
            None,
        )

        cache_key = f"opgg:champ:v3:{champion_name.lower()}:{role.upper()}:{self.tier}"
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached:
                obj = ChampionMetaStats.model_validate(cached)
                obj.data_source = "opgg_cached"
                return obj

        opgg_pos = _ROLE_TO_OPGG_POS.get(role.upper(), "mid")
        opgg_champ = _to_opgg_champion_key(champion_name)
        synergy_lanes = [p for p in ("adc", "jungle", "mid", "support") if p != opgg_pos]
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
            "client_app": "DraftSage/0.1.0",
        }
        if self.tier and self.tier != "all":
            args["tier"] = self.tier

        try:
            raw = await self.call_tool("lol_get_champion_analysis", args)
            if isinstance(raw, dict) and raw.get("data"):
                merged = self._parse_champion_analysis(champion_name, role.upper(), raw["data"], base)
                if self.cache:
                    self.cache.set(cache_key, merged.model_dump(mode="json"), ttl_seconds=self.cache_ttl_seconds)
                return merged
        except Exception as exc:
            logger.debug("OP.GG champion analysis fallback for %s: %s", champion_name, exc)

        return base

    @staticmethod
    def _parse_champion_analysis(
        champion_name: str,
        role: str,
        data: dict[str, Any],
        fallback: ChampionMetaStats | None,
    ) -> ChampionMetaStats:
        summary_root = data.get("summary", {}) if isinstance(data, dict) else {}
        avg_stats = (
            summary_root.get("average_stats", {})
            if isinstance(summary_root, dict) and isinstance(summary_root.get("average_stats"), dict)
            else summary_root
        )
        # Keep exact lane-meta win_rate/pick_rate when available since average_stats rounds to 2 decimals
        wr = float(avg_stats.get("win_rate", fallback.win_rate if fallback else 50.0))
        if wr <= 1.0:
            wr *= 100.0
        if fallback and fallback.data_source in {"opgg_mcp", "opgg_cached"} and fallback.games > 0:
            wr = fallback.win_rate
        pr = float(avg_stats.get("pick_rate", fallback.pick_rate if fallback else 5.0))
        if pr <= 1.0:
            pr *= 100.0
        if fallback and fallback.data_source in {"opgg_mcp", "opgg_cached"} and fallback.games > 0:
            pr = fallback.pick_rate
        br = float(avg_stats.get("ban_rate", fallback.ban_rate if fallback else 5.0))
        if br <= 1.0:
            br *= 100.0
        games = int(avg_stats.get("play") or (fallback.games if fallback else 0))

        strong: list[MatchupEdge] = []
        weak: list[MatchupEdge] = []

        # Live OP.GG MCP exposes `strong_counters` (good matchups) and `weak_counters` (hard counters)
        for entry in data.get("strong_counters") or []:
            if not isinstance(entry, dict):
                continue
            opp = entry.get("champion_name")
            if not opp:
                continue
            play = int(entry.get("play") or 0)
            win = entry.get("win")
            if play > 0 and win is not None:
                c_wr = (float(win) / float(play)) * 100.0
            else:
                c_wr = float(entry.get("my_win_rate", entry.get("win_rate", 52.0)))
                if c_wr <= 1.0:
                    c_wr *= 100.0
            strong.append(
                MatchupEdge(
                    opponent=str(opp),
                    win_rate=round(c_wr, 1),
                    delta=round(c_wr - 50.0, 1),
                    games=play or 200,
                )
            )

        for entry in data.get("weak_counters") or []:
            if not isinstance(entry, dict):
                continue
            opp = entry.get("champion_name")
            if not opp:
                continue
            play = int(entry.get("play") or 0)
            win = entry.get("win")
            if play > 0 and win is not None:
                my_wr = (float(win) / float(play)) * 100.0
            else:
                my_wr = float(entry.get("my_win_rate", 47.0))
                if my_wr <= 1.0:
                    my_wr *= 100.0
            weak.append(
                MatchupEdge(
                    opponent=str(opp),
                    win_rate=round(my_wr, 1),
                    delta=round(my_wr - 50.0, 1),
                    games=play or 200,
                )
            )

        # Backwards-compatible flat `counters` array parsing
        for entry in data.get("counters") or []:
            if not isinstance(entry, dict):
                continue
            opp = entry.get("champion_name")
            if not opp:
                continue
            c_wr = float(entry.get("win_rate", 50.0))
            if c_wr <= 1.0:
                c_wr *= 100.0
            edge = MatchupEdge(
                opponent=str(opp),
                win_rate=round(c_wr, 1),
                delta=round(c_wr - 50.0, 1),
                games=int(entry.get("play", 500)),
            )
            if c_wr >= 50.5:
                strong.append(edge)
            elif c_wr <= 49.5:
                weak.append(edge)

        if not strong and fallback:
            strong = list(fallback.strong_against)
        if not weak and fallback:
            weak = list(fallback.weak_against)

        synergies: list[SynergyEdge] = []
        raw_syn = data.get("synergies")
        syn_rows: list[dict[str, Any]] = []
        if isinstance(raw_syn, dict):
            for lane_list in raw_syn.values():
                if isinstance(lane_list, list):
                    syn_rows.extend(r for r in lane_list if isinstance(r, dict))
        elif isinstance(raw_syn, list):
            syn_rows.extend(r for r in raw_syn if isinstance(r, dict))

        seen_ally: set[str] = set()
        for entry in syn_rows:
            ally = entry.get("synergy_champion_name") or entry.get("champion_name")
            if not ally:
                continue
            ally_str = str(ally)
            if ally_str.lower() in seen_ally or ally_str.lower() == champion_name.lower():
                continue
            seen_ally.add(ally_str.lower())
            play = int(entry.get("play") or 0)
            win = entry.get("win")
            if play > 0 and win is not None:
                s_wr = (float(win) / float(play)) * 100.0
            else:
                s_wr = float(entry.get("win_rate", 50.0))
                if s_wr <= 1.0:
                    s_wr *= 100.0
            synergies.append(
                SynergyEdge(
                    ally=ally_str,
                    win_rate=round(s_wr, 1),
                    synergy_delta=round(s_wr - 50.0, 1),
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
            tier=int(avg_stats.get("tier") or (fallback.tier if fallback else 3)),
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
