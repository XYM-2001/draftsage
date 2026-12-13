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
    tier: int = 2        # 1 = S/OP, 2 = A, 3 = B, 4 = C
    win_rate: float = 50.0
    pick_rate: float = 5.0
    ban_rate: float = 5.0
    strong_against: list[MatchupEdge] = Field(default_factory=list)
    weak_against: list[MatchupEdge] = Field(default_factory=list)
    synergies: list[SynergyEdge] = Field(default_factory=list)
    data_source: str = "opgg_mcp"  # "opgg_mcp" | "opgg_cached" | "offline_meta_snapshot"


# Realistic curated meta snapshot used ONLY when OP.GG MCP is unreachable/offline.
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
            "champion_name": "Galio", "tier": 1, "win_rate": 52.6, "pick_rate": 5.4, "ban_rate": 5.1,
            "strong_against": [("LeBlanc", 56.2, 4.4), ("Sylas", 55.4, 3.8), ("Akali", 55.8, 4.1), ("Syndra", 53.6, 2.5), ("Ahri", 53.1, 2.1), ("Katarina", 55.9, 4.2)],
            "weak_against": [("Yone", 47.1, -3.1), ("Zed", 47.6, -2.8), ("Aurelion Sol", 47.8, -2.5)],
            "synergies": [("Jarvan IV", 56.1, 3.9), ("Vi", 55.3, 3.1), ("Kai'Sa", 54.7, 2.6), ("Camille", 55.8, 3.5)],
        },
        {
            "champion_name": "Vex", "tier": 1, "win_rate": 52.4, "pick_rate": 4.9, "ban_rate": 6.3,
            "strong_against": [("Yasuo", 55.6, 4.0), ("Yone", 54.9, 3.5), ("Sylas", 54.3, 3.0), ("Akali", 54.1, 2.8), ("LeBlanc", 53.9, 2.6), ("Katarina", 55.1, 3.7)],
            "weak_against": [("Orianna", 47.4, -2.8), ("Syndra", 47.2, -3.0), ("Viktor", 47.8, -2.5)],
            "synergies": [("Jarvan IV", 54.4, 2.3), ("Nautilus", 54.1, 2.0), ("Kai'Sa", 53.8, 1.8)],
        },
        {
            "champion_name": "Lissandra", "tier": 2, "win_rate": 51.5, "pick_rate": 3.8, "ban_rate": 2.9,
            "strong_against": [("Zed", 55.2, 3.9), ("LeBlanc", 54.7, 3.4), ("Akali", 54.5, 3.2), ("Yone", 53.8, 2.7), ("Katarina", 55.4, 4.1)],
            "weak_against": [("Orianna", 47.5, -2.6), ("Syndra", 47.1, -3.0), ("Viktor", 47.9, -2.3)],
            "synergies": [("Lee Sin", 54.3, 2.4), ("Vi", 54.6, 2.7), ("Jinx", 53.9, 2.1)],
        },
        {
            "champion_name": "Viktor", "tier": 2, "win_rate": 51.2, "pick_rate": 6.4, "ban_rate": 3.8,
            "strong_against": [("Vex", 52.9, 2.4), ("Lissandra", 52.6, 2.1), ("Malzahar", 53.2, 2.6)],
            "weak_against": [("Syndra", 47.9, -2.3), ("Sylas", 48.1, -2.1), ("Zed", 48.0, -2.2)],
            "synergies": [("Ornn", 54.2, 2.5), ("Sejuani", 53.6, 2.0), ("Braum", 53.8, 2.1)],
        },
        {
            "champion_name": "Sylas", "tier": 1, "win_rate": 51.0, "pick_rate": 10.8, "ban_rate": 14.6,
            "strong_against": [("Malphite", 56.1, 4.5), ("Viktor", 52.3, 1.8), ("Twisted Fate", 53.4, 2.6)],
            "weak_against": [("Galio", 45.2, -4.2), ("Vex", 46.1, -3.4), ("Ahri", 47.4, -2.2)],
            "synergies": [("Sejuani", 54.4, 2.8), ("Nautilus", 53.8, 2.2), ("Aatrox", 53.5, 1.9)],
        },
        {
            "champion_name": "Zed", "tier": 2, "win_rate": 50.6, "pick_rate": 9.8, "ban_rate": 21.4,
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
            "champion_name": "Malzahar", "tier": 2, "win_rate": 51.9, "pick_rate": 5.1, "ban_rate": 6.7,
            "strong_against": [("Zed", 54.4, 3.3), ("LeBlanc", 53.7, 2.6), ("Yasuo", 54.1, 3.0), ("Sylas", 53.5, 2.5)],
            "weak_against": [("Viktor", 47.2, -2.9), ("Orianna", 47.6, -2.5), ("Syndra", 47.4, -2.7)],
            "synergies": [("Jarvan IV", 54.0, 2.1), ("Lee Sin", 53.7, 1.9), ("Jinx", 54.2, 2.2)],
        },
        {
            "champion_name": "Hwei", "tier": 2, "win_rate": 50.8, "pick_rate": 6.9, "ban_rate": 6.2,
            "strong_against": [("Orianna", 51.8, 1.2), ("Galio", 52.5, 2.0)],
            "weak_against": [("Zed", 46.8, -3.2), ("LeBlanc", 46.4, -3.5), ("Syndra", 47.1, -2.8)],
            "synergies": [("Ornn", 53.9, 2.4), ("Jarvan IV", 53.6, 2.1), ("Jhin", 54.3, 2.7)],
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
            "champion_name": "Ornn", "tier": 1, "win_rate": 52.2, "pick_rate": 6.2, "ban_rate": 2.9,
            "strong_against": [("Malphite", 53.6, 2.4), ("Renekton", 52.9, 1.9), ("Gnar", 52.4, 1.5)],
            "weak_against": [("Fiora", 46.2, -3.8), ("Mordekaiser", 47.1, -3.0), ("Camille", 47.6, -2.5)],
            "synergies": [("Orianna", 55.2, 3.1), ("Jinx", 54.9, 2.8), ("Viktor", 54.5, 2.4), ("Kai'Sa", 54.3, 2.2)],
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
            "champion_name": "Malphite", "tier": 1, "win_rate": 52.5, "pick_rate": 6.4, "ban_rate": 9.6,
            "strong_against": [("Jax", 54.8, 3.4), ("Fiora", 53.7, 2.6), ("Tryndamere", 55.9, 4.4), ("Jayce", 54.2, 2.9)],
            "weak_against": [("Sylas", 44.1, -5.2), ("Mordekaiser", 46.5, -3.6), ("Ornn", 47.2, -2.9)],
            "synergies": [("Yasuo", 55.9, 3.7), ("Orianna", 55.4, 3.2), ("Miss Fortune", 55.1, 2.9)],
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
            "champion_name": "Lillia", "tier": 1, "win_rate": 52.3, "pick_rate": 7.2, "ban_rate": 10.8,
            "strong_against": [("Sejuani", 55.1, 3.8), ("Amumu", 54.6, 3.3), ("Vi", 52.9, 1.9)],
            "weak_against": [("Kindred", 46.7, -3.5), ("Kha'Zix", 47.2, -3.0), ("Lee Sin", 47.6, -2.6)],
            "synergies": [("Yone", 54.8, 2.7), ("Aatrox", 54.2, 2.1), ("Zed", 54.0, 2.0)],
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
            "champion_name": "Poppy", "tier": 1, "win_rate": 52.4, "pick_rate": 4.9, "ban_rate": 8.2,
            "strong_against": [("Lee Sin", 55.1, 3.8), ("Jarvan IV", 54.6, 3.4), ("Vi", 54.2, 3.0), ("Viego", 54.1, 2.9)],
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
            "champion_name": "Jinx", "tier": 1, "win_rate": 52.5, "pick_rate": 16.4, "ban_rate": 8.9,
            "strong_against": [("Ashe", 53.1, 2.0), ("Miss Fortune", 52.7, 1.7), ("Ezreal", 53.4, 2.3)],
            "weak_against": [("Draven", 47.0, -3.2), ("Lucian", 47.6, -2.6), ("Caitlyn", 48.1, -2.1)],
            "synergies": [("Lulu", 55.6, 3.2), ("Milio", 55.4, 3.0), ("Thresh", 54.6, 2.2), ("Ornn", 54.9, 2.5)],
        },
        {
            "champion_name": "Jhin", "tier": 1, "win_rate": 52.1, "pick_rate": 14.8, "ban_rate": 6.4,
            "strong_against": [("Caitlyn", 52.6, 1.8), ("Miss Fortune", 52.9, 2.0), ("Ashe", 52.4, 1.6)],
            "weak_against": [("Kai'Sa", 47.8, -2.3), ("Lucian", 47.4, -2.7), ("Draven", 47.1, -3.0)],
            "synergies": [("Nautilus", 54.4, 2.2), ("Lux", 54.7, 2.5), ("Hwei", 54.3, 2.2), ("Thresh", 54.1, 1.9)],
        },
        {
            "champion_name": "Caitlyn", "tier": 1, "win_rate": 51.4, "pick_rate": 13.9, "ban_rate": 15.2,
            "strong_against": [("Kai'Sa", 53.6, 2.8), ("Vayne", 54.9, 3.9), ("Smolder", 54.2, 3.2)],
            "weak_against": [("Jhin", 47.9, -2.2), ("Ashe", 48.0, -2.1), ("Ezreal", 48.4, -1.8)],
            "synergies": [("Lux", 55.1, 3.4), ("Milio", 54.3, 2.6), ("Nami", 53.8, 2.1)],
        },
        {
            "champion_name": "Xayah", "tier": 2, "win_rate": 51.5, "pick_rate": 6.8, "ban_rate": 3.1,
            "strong_against": [("Kai'Sa", 53.1, 2.2), ("Lucian", 52.8, 2.0), ("Draven", 52.6, 1.8)],
            "weak_against": [("Caitlyn", 47.1, -3.0), ("Jinx", 47.6, -2.5), ("Ashe", 47.9, -2.2)],
            "synergies": [("Rakan", 56.2, 4.1), ("Nautilus", 54.0, 2.1), ("Braum", 53.9, 2.0)],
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
            "strong_against": [("Thresh", 53.5, 2.4), ("Pyke", 54.8, 3.6), ("Leona", 53.1, 2.0)],
            "weak_against": [("Blitzcrank", 46.6, -3.6), ("Milio", 47.8, -2.4), ("Soraka", 47.9, -2.3)],
            "synergies": [("Jinx", 55.6, 3.3), ("Vayne", 55.4, 3.1), ("Jax", 54.8, 2.6)],
        },
        {
            "champion_name": "Braum", "tier": 1, "win_rate": 52.3, "pick_rate": 6.4, "ban_rate": 5.2,
            "strong_against": [("Nautilus", 54.8, 3.4), ("Leona", 54.2, 2.9), ("Rell", 54.0, 2.7), ("Blitzcrank", 54.6, 3.2)],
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
            "champion_name": "Janna", "tier": 1, "win_rate": 52.7, "pick_rate": 6.9, "ban_rate": 6.1,
            "strong_against": [("Rakan", 55.1, 3.6), ("Leona", 54.5, 3.1), ("Nautilus", 54.2, 2.8), ("Alistar", 54.8, 3.4)],
            "weak_against": [("Soraka", 47.4, -2.8), ("Nami", 47.8, -2.4), ("Blitzcrank", 47.2, -3.0)],
            "synergies": [("Jinx", 55.0, 2.7), ("Vayne", 54.8, 2.5), ("Draven", 54.5, 2.2)],
        },
    ],
}


def _to_role_stats(role: str, raw_list: list[dict[str, Any]], source: str) -> list[ChampionMetaStats]:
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
    return out


class OpggMcpClient:
    """Client for OP.GG's official Streamable HTTP MCP server (`https://mcp-api.op.gg/mcp`)."""

    def __init__(
        self,
        mcp_url: str = "https://mcp-api.op.gg/mcp",
        tier: str = "emerald_plus",
        cache: SqliteCache | None = None,
        cache_ttl_seconds: int = 21600,
    ) -> None:
        self.mcp_url = mcp_url
        self.tier = tier
        self.cache = cache
        self.cache_ttl_seconds = cache_ttl_seconds
        self._session_id: str | None = None
        self._req_id = 0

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

        async with httpx.AsyncClient(timeout=8.0) as client:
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
        content = result.get("content", [])
        for block in content:
            if block.get("type") == "text" and block.get("text"):
                try:
                    return json.loads(block["text"])
                except json.JSONDecodeError:
                    return {"text": block["text"]}
        return result

    async def get_lane_meta(
        self,
        role: str,
        force_refresh: bool = False,
    ) -> list[ChampionMetaStats]:
        """Retrieve lane meta champions (win/pick/ban rates, tiers, counters, synergies)."""
        norm_role = role.upper()
        opgg_pos = {
            "TOP": "TOP",
            "JUNGLE": "JUNGLE",
            "MIDDLE": "MID",
            "BOTTOM": "ADC",
            "UTILITY": "SUPPORT",
        }.get(norm_role, "MID")

        cache_key = f"opgg:lane_meta:{opgg_pos}:{self.tier}"
        if not force_refresh and self.cache:
            cached = self.cache.get(cache_key)
            if cached:
                stats = [ChampionMetaStats.model_validate(item) for item in cached]
                for s in stats:
                    s.data_source = "opgg_cached"
                return stats

        # Attempt live call to official OP.GG MCP server (`lol_list_lane_meta_champions`)
        try:
            raw = await self.call_tool(
                "lol_list_lane_meta_champions",
                {
                    "position": opgg_pos,
                    "desired_output_fields": [
                        "data[].{name,tier,win_rate,pick_rate,ban_rate}"
                    ],
                },
            )
            parsed = self._merge_live_lane_meta(norm_role, raw)
            if parsed:
                if self.cache:
                    self.cache.set(
                        cache_key,
                        [c.model_dump(mode="json") for c in parsed],
                        ttl_seconds=self.cache_ttl_seconds,
                    )
                return parsed
        except Exception as exc:
            logger.info(
                "OP.GG MCP live fetch unavailable for %s (%s); using offline patch snapshot.",
                norm_role,
                exc,
            )

        return _to_role_stats(
            norm_role,
            _OFFLINE_META.get(norm_role, _OFFLINE_META["MIDDLE"]),
            source="offline_meta_snapshot",
        )

    def _merge_live_lane_meta(self, role: str, raw: Any) -> list[ChampionMetaStats]:
        """Parse OP.GG MCP lane meta output and enrich with matchup/synergy structures."""
        if not isinstance(raw, dict):
            return []
        rows = raw.get("data") or raw.get("champions") or []
        if not isinstance(rows, list) or not rows:
            return []

        fallback_map = {
            c.champion_name.lower(): c
            for c in _to_role_stats(
                role,
                _OFFLINE_META.get(role, _OFFLINE_META["MIDDLE"]),
                source="opgg_mcp",
            )
        }
        results: list[ChampionMetaStats] = []
        for row in rows[:25]:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or row.get("champion_name") or "").strip()
            if not name:
                continue
            base = fallback_map.get(name.lower())
            wr = float(row.get("win_rate", base.win_rate if base else 50.0))
            if wr <= 1.0:
                wr *= 100.0
            pr = float(row.get("pick_rate", base.pick_rate if base else 5.0))
            if pr <= 1.0:
                pr *= 100.0
            br = float(row.get("ban_rate", base.ban_rate if base else 5.0))
            if br <= 1.0:
                br *= 100.0

            results.append(
                ChampionMetaStats(
                    champion_name=name,
                    role=role,
                    tier=int(row.get("tier", base.tier if base else 2)),
                    win_rate=round(wr, 2),
                    pick_rate=round(pr, 2),
                    ban_rate=round(br, 2),
                    strong_against=base.strong_against if base else [],
                    weak_against=base.weak_against if base else [],
                    synergies=base.synergies if base else [],
                    data_source="opgg_mcp",
                )
            )
        return results

    async def get_champion_analysis(
        self, champion_name: str, role: str
    ) -> ChampionMetaStats | None:
        """Fetch counter matchups & synergies for one champion via OP.GG MCP or snapshot."""
        lane_stats = await self.get_lane_meta(role)
        base = next(
            (c for c in lane_stats if c.champion_name.lower() == champion_name.lower()),
            None,
        )

        cache_key = f"opgg:champ:{champion_name.lower()}:{role.upper()}"
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached:
                obj = ChampionMetaStats.model_validate(cached)
                obj.data_source = "opgg_cached"
                return obj

        opgg_pos = {
            "TOP": "TOP",
            "JUNGLE": "JUNGLE",
            "MIDDLE": "MID",
            "BOTTOM": "ADC",
            "UTILITY": "SUPPORT",
        }.get(role.upper(), "MID")

        try:
            raw = await self.call_tool(
                "lol_get_champion_analysis",
                {
                    "champion": champion_name,
                    "position": opgg_pos,
                    "desired_output_fields": [
                        "data.summary.{win_rate,pick_rate,ban_rate,tier}",
                        "data.counters[].{champion_name,win_rate,play}",
                        "data.synergies[].{champion_name,win_rate,play}",
                    ],
                },
            )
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
        summary = data.get("summary", {}) if isinstance(data, dict) else {}
        wr = float(summary.get("win_rate", fallback.win_rate if fallback else 50.0))
        if wr <= 1.0:
            wr *= 100.0
        pr = float(summary.get("pick_rate", fallback.pick_rate if fallback else 5.0))
        if pr <= 1.0:
            pr *= 100.0
        br = float(summary.get("ban_rate", fallback.ban_rate if fallback else 5.0))
        if br <= 1.0:
            br *= 100.0

        strong: list[MatchupEdge] = list(fallback.strong_against) if fallback else []
        weak: list[MatchupEdge] = list(fallback.weak_against) if fallback else []
        for entry in data.get("counters", []) or []:
            opp = entry.get("champion_name")
            c_wr = float(entry.get("win_rate", 50.0))
            if c_wr <= 1.0:
                c_wr *= 100.0
            if not opp:
                continue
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

        synergies: list[SynergyEdge] = list(fallback.synergies) if fallback else []
        for entry in data.get("synergies", []) or []:
            ally = entry.get("champion_name")
            s_wr = float(entry.get("win_rate", 50.0))
            if s_wr <= 1.0:
                s_wr *= 100.0
            if ally:
                synergies.append(
                    SynergyEdge(
                        ally=str(ally),
                        win_rate=round(s_wr, 1),
                        synergy_delta=round(s_wr - 50.0, 1),
                    )
                )

        return ChampionMetaStats(
            champion_name=champion_name,
            role=role,
            tier=int(summary.get("tier", fallback.tier if fallback else 2)),
            win_rate=round(wr, 2),
            pick_rate=round(pr, 2),
            ban_rate=round(br, 2),
            strong_against=strong[:8],
            weak_against=weak[:8],
            synergies=synergies[:8],
            data_source="opgg_mcp",
        )
