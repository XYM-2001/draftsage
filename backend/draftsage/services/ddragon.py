"""Official Riot Data Dragon static metadata and asset URL resolver.

Fetches the latest League of Legends patch version and champion catalog from
https://ddragon.leagueoflegends.com with SQLite caching and a built-in fallback
table for offline / sandbox / unit-test execution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx

from draftsage.services.cache import SqliteCache

logger = logging.getLogger(__name__)

DDRAGON_BASE = "https://ddragon.leagueoflegends.com"
FALLBACK_PATCH = "16.20.1"


@dataclass(frozen=True)
class ChampionInfo:
    champion_id: int
    key: str          # Data Dragon asset key, e.g. "MonkeyKing", "LeeSin", "Ahri"
    name: str         # Display name, e.g. "Wukong", "Lee Sin", "Ahri"
    roles: tuple[str, ...]
    damage_type: str  # "AD" | "AP" | "MIXED" | "UTILITY"
    traits: tuple[str, ...]
    icon_url: str


# Curated champion tactical metadata (numeric IDs match official Riot Data Dragon IDs).
# Used for team composition analysis (AD/AP/engage/tank/peel) and offline resilience.
_CORE_CHAMPIONS: tuple[tuple[int, str, str, tuple[str, ...], str, tuple[str, ...]], ...] = (
    # TOP
    (266, "Aatrox", "Aatrox", ("TOP",), "AD", ("bruiser", "teamfight", "sustain")),
    (122, "Darius", "Darius", ("TOP",), "AD", ("bruiser", "lane_bully", "frontline")),
    (86, "Garen", "Garen", ("TOP",), "AD", ("bruiser", "frontline", "splitpush")),
    (164, "Camille", "Camille", ("TOP",), "AD", ("diver", "splitpush", "pick")),
    (24, "Jax", "Jax", ("TOP", "JUNGLE"), "MIXED", ("bruiser", "splitpush", "scaling")),
    (516, "Ornn", "Ornn", ("TOP",), "AP", ("tank", "engage", "scaling")),
    (54, "Malphite", "Malphite", ("TOP",), "AP", ("tank", "engage", "anti_ad")),
    (897, "KSante", "K'Sante", ("TOP",), "AD", ("tank", "peel", "teamfight")),
    (58, "Renekton", "Renekton", ("TOP",), "AD", ("bruiser", "early", "engage")),
    (114, "Fiora", "Fiora", ("TOP",), "AD", ("duelist", "splitpush", "anti_tank")),
    (82, "Mordekaiser", "Mordekaiser", ("TOP",), "AP", ("bruiser", "anti_tank", "frontline")),
    (98, "Shen", "Shen", ("TOP", "UTILITY"), "MIXED", ("tank", "global", "peel")),
    (150, "Gnar", "Gnar", ("TOP",), "AD", ("engage", "teamfight", "blind_safe")),
    (126, "Jayce", "Jayce", ("TOP", "MIDDLE"), "AD", ("poke", "early", "flex")),
    (799, "Ambessa", "Ambessa", ("TOP", "JUNGLE"), "AD", ("diver", "skirmisher", "teamfight")),
    (62, "MonkeyKing", "Wukong", ("TOP", "JUNGLE"), "AD", ("bruiser", "engage", "teamfight")),
    # JUNGLE
    (64, "LeeSin", "Lee Sin", ("JUNGLE",), "AD", ("early", "playmaker", "diver")),
    (254, "Vi", "Vi", ("JUNGLE",), "AD", ("engage", "pick", "frontline")),
    (234, "Viego", "Viego", ("JUNGLE",), "AD", ("skirmisher", "reset", "scaling")),
    (59, "JarvanIV", "Jarvan IV", ("JUNGLE",), "AD", ("engage", "early", "frontline")),
    (113, "Sejuani", "Sejuani", ("JUNGLE",), "AP", ("tank", "engage", "peel")),
    (76, "Nidalee", "Nidalee", ("JUNGLE",), "AP", ("early", "poke", "tempo")),
    (876, "Lillia", "Lillia", ("JUNGLE",), "AP", ("skirmisher", "teamfight", "anti_tank")),
    (203, "Kindred", "Kindred", ("JUNGLE",), "AD", ("marksman", "scaling", "utility")),
    (120, "Hecarim", "Hecarim", ("JUNGLE",), "AD", ("engage", "tempo", "diver")),
    (78, "Poppy", "Poppy", ("JUNGLE", "TOP", "UTILITY"), "AD", ("tank", "anti_dash", "peel")),
    (121, "Khazix", "Kha'Zix", ("JUNGLE",), "AD", ("assassin", "pick", "snowball")),
    (60, "Elise", "Elise", ("JUNGLE",), "AP", ("early", "pick", "dive")),
    (421, "RekSai", "Rek'Sai", ("JUNGLE",), "AD", ("early", "engage", "frontline")),
    (5, "XinZhao", "Xin Zhao", ("JUNGLE",), "AD", ("early", "frontline", "engage")),
    (32, "Amumu", "Amumu", ("JUNGLE", "UTILITY"), "AP", ("tank", "engage", "teamfight")),
    # MIDDLE
    (103, "Ahri", "Ahri", ("MIDDLE",), "AP", ("pick", "mobility", "blind_safe")),
    (61, "Orianna", "Orianna", ("MIDDLE",), "AP", ("control_mage", "teamfight", "blind_safe")),
    (134, "Syndra", "Syndra", ("MIDDLE",), "AP", ("burst_mage", "lane_bully", "pick")),
    (238, "Zed", "Zed", ("MIDDLE",), "AD", ("assassin", "snowball", "splitpush")),
    (517, "Sylas", "Sylas", ("MIDDLE", "TOP"), "AP", ("skirmisher", "teamfight", "flex")),
    (112, "Viktor", "Viktor", ("MIDDLE",), "AP", ("control_mage", "scaling", "waveclear")),
    (268, "Azir", "Azir", ("MIDDLE",), "AP", ("control_mage", "scaling", "engage")),
    (7, "Leblanc", "LeBlanc", ("MIDDLE",), "AP", ("assassin", "pick", "early")),
    (777, "Yone", "Yone", ("MIDDLE", "TOP"), "MIXED", ("skirmisher", "engage", "scaling")),
    (157, "Yasuo", "Yasuo", ("MIDDLE", "TOP"), "AD", ("skirmisher", "teamfight", "windwall")),
    (3, "Galio", "Galio", ("MIDDLE", "UTILITY"), "AP", ("tank", "anti_ap", "global")),
    (711, "Vex", "Vex", ("MIDDLE",), "AP", ("anti_dash", "burst_mage", "engage")),
    (910, "Hwei", "Hwei", ("MIDDLE", "UTILITY"), "AP", ("control_mage", "poke", "waveclear")),
    (893, "Aurora", "Aurora", ("MIDDLE", "TOP"), "AP", ("skirmisher", "teamfight", "flex")),
    (127, "Lissandra", "Lissandra", ("MIDDLE",), "AP", ("anti_assassin", "engage", "peel")),
    (55, "Katarina", "Katarina", ("MIDDLE",), "MIXED", ("assassin", "reset", "roam")),
    (4, "TwistedFate", "Twisted Fate", ("MIDDLE",), "AP", ("global", "pick", "utility")),
    (38, "Kassadin", "Kassadin", ("MIDDLE",), "AP", ("anti_ap", "scaling", "assassin")),
    (136, "AurelionSol", "Aurelion Sol", ("MIDDLE",), "AP", ("scaling", "waveclear", "teamfight")),
    (84, "Akali", "Akali", ("MIDDLE", "TOP"), "AP", ("assassin", "skirmisher", "flex")),
    (90, "Malzahar", "Malzahar", ("MIDDLE",), "AP", ("anti_assassin", "pick", "waveclear")),
    (800, "Mel", "Mel", ("MIDDLE", "UTILITY"), "AP", ("control_mage", "poke", "anti_projectile")),
    (105, "Fizz", "Fizz", ("MIDDLE",), "AP", ("assassin", "snowball", "engage")),
    (101, "Xerath", "Xerath", ("MIDDLE", "UTILITY"), "AP", ("poke", "artillery", "waveclear")),
    (39, "Irelia", "Irelia", ("TOP", "MIDDLE"), "AD", ("diver", "skirmisher", "snowball")),
    (23, "Tryndamere", "Tryndamere", ("TOP",), "AD", ("splitpush", "skirmisher", "early")),
    (68, "Rumble", "Rumble", ("TOP", "MIDDLE"), "AP", ("teamfight", "lane_bully", "magic_damage")),
    (43, "Karma", "Karma", ("UTILITY", "MIDDLE"), "UTILITY", ("enchanter", "poke", "lane_bully")),
    # BOTTOM
    (145, "Kaisa", "Kai'Sa", ("BOTTOM",), "MIXED", ("hypercarry", "diver", "scaling")),
    (222, "Jinx", "Jinx", ("BOTTOM",), "AD", ("hypercarry", "reset", "teamfight")),
    (51, "Caitlyn", "Caitlyn", ("BOTTOM",), "AD", ("lane_bully", "poke", "siege")),
    (81, "Ezreal", "Ezreal", ("BOTTOM",), "MIXED", ("poke", "blind_safe", "mobility")),
    (202, "Jhin", "Jhin", ("BOTTOM",), "AD", ("pick", "utility", "blind_safe")),
    (498, "Xayah", "Xayah", ("BOTTOM",), "AD", ("anti_dive", "teamfight", "scaling")),
    (236, "Lucian", "Lucian", ("BOTTOM",), "AD", ("lane_bully", "early", "mobility")),
    (21, "MissFortune", "Miss Fortune", ("BOTTOM",), "AD", ("lane_bully", "teamfight", "early")),
    (22, "Ashe", "Ashe", ("BOTTOM", "UTILITY"), "AD", ("engage", "utility", "lane_bully")),
    (67, "Vayne", "Vayne", ("BOTTOM", "TOP"), "AD", ("anti_tank", "hypercarry", "duelist")),
    (119, "Draven", "Draven", ("BOTTOM",), "AD", ("lane_bully", "snowball", "early")),
    (901, "Smolder", "Smolder", ("BOTTOM", "MIDDLE"), "MIXED", ("scaling", "poke", "waveclear")),
    (360, "Samira", "Samira", ("BOTTOM",), "AD", ("diver", "reset", "snowball")),
    (96, "KogMaw", "Kog'Maw", ("BOTTOM",), "MIXED", ("hypercarry", "anti_tank", "scaling")),
    (15, "Sivir", "Sivir", ("BOTTOM",), "AD", ("waveclear", "teamfight", "scaling")),
    (110, "Varus", "Varus", ("BOTTOM",), "MIXED", ("poke", "engage", "anti_tank")),
    (235, "Senna", "Senna", ("UTILITY", "BOTTOM"), "AD", ("poke", "sustain", "scaling")),
    # UTILITY (SUPPORT) & ICONIC ARAM CHAMPIONS
    (412, "Thresh", "Thresh", ("UTILITY",), "UTILITY", ("playmaker", "engage", "peel")),
    (111, "Nautilus", "Nautilus", ("UTILITY",), "UTILITY", ("tank", "engage", "pick")),
    (89, "Leona", "Leona", ("UTILITY",), "UTILITY", ("tank", "engage", "frontline")),
    (117, "Lulu", "Lulu", ("UTILITY",), "UTILITY", ("enchanter", "peel", "anti_assassin")),
    (40, "Janna", "Janna", ("UTILITY",), "UTILITY", ("enchanter", "peel", "anti_dive")),
    (267, "Nami", "Nami", ("UTILITY",), "UTILITY", ("enchanter", "lane_bully", "sustain")),
    (201, "Braum", "Braum", ("UTILITY",), "UTILITY", ("tank", "peel", "anti_dive")),
    (497, "Rakan", "Rakan", ("UTILITY",), "UTILITY", ("engage", "playmaker", "mobility")),
    (526, "Rell", "Rell", ("UTILITY",), "UTILITY", ("tank", "engage", "teamfight")),
    (902, "Milio", "Milio", ("UTILITY",), "UTILITY", ("enchanter", "peel", "scaling")),
    (12, "Alistar", "Alistar", ("UTILITY",), "UTILITY", ("tank", "engage", "peel")),
    (555, "Pyke", "Pyke", ("UTILITY",), "AD", ("assassin", "pick", "roam")),
    (53, "Blitzcrank", "Blitzcrank", ("UTILITY",), "UTILITY", ("pick", "engage", "tank")),
    (99, "Lux", "Lux", ("UTILITY", "MIDDLE"), "AP", ("poke", "pick", "burst_mage")),
    (16, "Soraka", "Soraka", ("UTILITY",), "UTILITY", ("enchanter", "sustain", "peel")),
    (37, "Sona", "Sona", ("UTILITY",), "AP", ("enchanter", "sustain", "teamfight")),
    (147, "Seraphine", "Seraphine", ("UTILITY", "MIDDLE", "BOTTOM"), "AP", ("enchanter", "teamfight", "waveclear")),
    (57, "Maokai", "Maokai", ("UTILITY", "TOP", "JUNGLE"), "AP", ("tank", "engage", "frontline")),
    (115, "Ziggs", "Ziggs", ("MIDDLE", "BOTTOM"), "AP", ("poke", "siege", "waveclear")),
    (63, "Brand", "Brand", ("UTILITY", "MIDDLE", "JUNGLE"), "AP", ("burst_mage", "anti_tank", "teamfight")),
    (50, "Swain", "Swain", ("UTILITY", "MIDDLE", "TOP"), "AP", ("bruiser", "frontline", "teamfight")),
    (25, "Morgana", "Morgana", ("UTILITY", "MIDDLE"), "AP", ("peel", "pick", "anti_engage")),
    (161, "Velkoz", "Vel'Koz", ("UTILITY", "MIDDLE"), "AP", ("poke", "artillery", "anti_tank")),
    (143, "Zyra", "Zyra", ("UTILITY", "JUNGLE"), "AP", ("poke", "anti_engage", "teamfight")),
    (26, "Zilean", "Zilean", ("UTILITY", "MIDDLE"), "AP", ("enchanter", "peel", "utility")),
    (223, "TahmKench", "Tahm Kench", ("TOP", "UTILITY"), "AP", ("tank", "peel", "frontline")),
    (11, "MasterYi", "Master Yi", ("JUNGLE",), "AD", ("skirmisher", "reset", "hypercarry")),
)


class DataDragonService:
    """Resolves official Riot Data Dragon patch versions, champion data, and portraits."""

    def __init__(self, cache: SqliteCache | None = None) -> None:
        self.cache = cache
        self.patch: str = FALLBACK_PATCH
        self._by_id: dict[int, ChampionInfo] = {}
        self._by_name: dict[str, ChampionInfo] = {}
        self._by_key: dict[str, ChampionInfo] = {}
        self._load_core_fallback(FALLBACK_PATCH)

    def _icon_url(self, patch: str, key: str) -> str:
        return f"{DDRAGON_BASE}/cdn/{patch}/img/champion/{key}.png"

    def _load_core_fallback(self, patch: str) -> None:
        self.patch = patch
        for cid, key, name, roles, dmg, traits in _CORE_CHAMPIONS:
            info = ChampionInfo(
                champion_id=cid,
                key=key,
                name=name,
                roles=roles,
                damage_type=dmg,
                traits=traits,
                icon_url=self._icon_url(patch, key),
            )
            self._register(info)

    def _register(self, info: ChampionInfo) -> None:
        self._by_id[info.champion_id] = info
        self._by_name[info.name.lower()] = info
        self._by_key[info.key.lower()] = info

    async def refresh(self) -> str:
        """Fetch latest Data Dragon version and full champion list (cached 24h)."""
        if self.cache:
            cached = self.cache.get("ddragon:catalog")
            if cached and isinstance(cached, dict) and cached.get("patch"):
                self._apply_ddragon_payload(cached["patch"], cached.get("data", {}))
                return self.patch

        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                ver_resp = await client.get(f"{DDRAGON_BASE}/api/versions.json")
                ver_resp.raise_for_status()
                versions = ver_resp.json()
                latest_patch = versions[0] if versions else FALLBACK_PATCH

                champ_resp = await client.get(
                    f"{DDRAGON_BASE}/cdn/{latest_patch}/data/en_US/champion.json"
                )
                champ_resp.raise_for_status()
                champ_data = champ_resp.json().get("data", {})

                self._apply_ddragon_payload(latest_patch, champ_data)
                if self.cache:
                    self.cache.set(
                        "ddragon:catalog",
                        {"patch": latest_patch, "data": champ_data},
                        ttl_seconds=86400,
                    )
                return self.patch
        except Exception as exc:
            logger.info("Data Dragon live fetch unavailable (%s); using built-in catalog %s.", exc, self.patch)
            return self.patch

    def _apply_ddragon_payload(self, patch: str, data: dict[str, Any]) -> None:
        # Refresh fallback icon URLs to latest patch first
        self._load_core_fallback(patch)
        for key, item in data.items():
            try:
                cid = int(item["key"])
            except (KeyError, ValueError, TypeError):
                continue
            name = item.get("name", key)
            existing = self._by_id.get(cid)
            if existing:
                info = ChampionInfo(
                    champion_id=cid,
                    key=key,
                    name=name,
                    roles=existing.roles,
                    damage_type=existing.damage_type,
                    traits=existing.traits,
                    icon_url=self._icon_url(patch, key),
                )
            else:
                tags = tuple(t.lower() for t in item.get("tags", []))
                dmg = "AP" if "mage" in tags else ("UTILITY" if "support" in tags else "AD")
                info = ChampionInfo(
                    champion_id=cid,
                    key=key,
                    name=name,
                    roles=(),
                    damage_type=dmg,
                    traits=tags,
                    icon_url=self._icon_url(patch, key),
                )
            self._register(info)

    def get_by_id(self, champion_id: int) -> ChampionInfo | None:
        return self._by_id.get(champion_id)

    def get_by_name(self, name_or_key: str) -> ChampionInfo | None:
        norm = name_or_key.strip().lower()
        if norm in self._by_name:
            return self._by_name[norm]
        if norm in self._by_key:
            return self._by_key[norm]
        cleaned = norm.replace("'", "").replace(" ", "").replace(".", "")
        return self._by_key.get(cleaned)

    def list_all(self) -> list[ChampionInfo]:
        return sorted(self._by_id.values(), key=lambda c: c.name)

    def list_by_role(self, role: str) -> list[ChampionInfo]:
        role_upper = role.upper()
        return [c for c in self.list_all() if role_upper in c.roles]

    def serialize_champion(self, info: ChampionInfo) -> dict[str, Any]:
        return {
            "champion_id": info.champion_id,
            "key": info.key,
            "name": info.name,
            "roles": list(info.roles),
            "damage_type": info.damage_type,
            "traits": list(info.traits),
            "icon_url": info.icon_url,
        }
