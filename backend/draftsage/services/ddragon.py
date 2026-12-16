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
# Used for team composition analysis (AD/AP/MIXED/frontline/engage/peel/anti_tank/anti_dive/waveclear).
_CORE_CHAMPIONS: tuple[tuple[int, str, str, tuple[str, ...], str, tuple[str, ...]], ...] = (
    # TOP
    (266, "Aatrox", "Aatrox", ("TOP",), "AD", ("bruiser", "teamfight", "sustain", "frontline")),
    (122, "Darius", "Darius", ("TOP",), "AD", ("bruiser", "lane_bully", "frontline")),
    (86, "Garen", "Garen", ("TOP",), "AD", ("bruiser", "frontline", "splitpush")),
    (164, "Camille", "Camille", ("TOP",), "AD", ("diver", "splitpush", "pick", "mobility")),
    (24, "Jax", "Jax", ("TOP", "JUNGLE"), "MIXED", ("bruiser", "splitpush", "scaling", "anti_ad")),
    (516, "Ornn", "Ornn", ("TOP",), "AP", ("tank", "frontline", "engage", "knockup", "scaling")),
    (54, "Malphite", "Malphite", ("TOP", "UTILITY"), "AP", ("tank", "frontline", "engage", "knockup", "anti_ad")),
    (897, "KSante", "K'Sante", ("TOP",), "AD", ("tank", "frontline", "peel", "teamfight")),
    (58, "Renekton", "Renekton", ("TOP",), "AD", ("bruiser", "early", "engage", "frontline")),
    (114, "Fiora", "Fiora", ("TOP",), "AD", ("duelist", "splitpush", "anti_tank", "mobility")),
    (82, "Mordekaiser", "Mordekaiser", ("TOP", "JUNGLE"), "AP", ("bruiser", "anti_tank", "frontline")),
    (98, "Shen", "Shen", ("TOP", "UTILITY"), "MIXED", ("tank", "frontline", "global", "peel", "anti_ad")),
    (150, "Gnar", "Gnar", ("TOP",), "AD", ("engage", "teamfight", "blind_safe", "frontline")),
    (126, "Jayce", "Jayce", ("TOP", "MIDDLE"), "AD", ("poke", "early", "flex")),
    (799, "Ambessa", "Ambessa", ("TOP", "JUNGLE"), "AD", ("diver", "skirmisher", "teamfight", "mobility")),
    (62, "MonkeyKing", "Wukong", ("TOP", "JUNGLE"), "AD", ("bruiser", "engage", "knockup", "teamfight", "anti_ad")),
    (887, "Gwen", "Gwen", ("TOP", "JUNGLE"), "AP", ("skirmisher", "anti_tank", "splitpush", "scaling")),
    (875, "Sett", "Sett", ("TOP", "UTILITY"), "AD", ("bruiser", "frontline", "engage", "anti_dive")),
    (14, "Sion", "Sion", ("TOP",), "AD", ("tank", "frontline", "engage", "knockup")),
    (36, "DrMundo", "Dr. Mundo", ("TOP", "JUNGLE"), "AD", ("tank", "frontline", "sustain", "anti_ap")),
    (75, "Nasus", "Nasus", ("TOP",), "AD", ("bruiser", "frontline", "splitpush", "scaling")),
    (420, "Illaoi", "Illaoi", ("TOP",), "AD", ("bruiser", "frontline", "splitpush", "anti_engage")),
    (83, "Yorick", "Yorick", ("TOP",), "AD", ("bruiser", "splitpush", "frontline")),
    (41, "Gangplank", "Gangplank", ("TOP", "MIDDLE"), "AD", ("scaling", "poke", "global", "waveclear")),
    (48, "Trundle", "Trundle", ("TOP", "JUNGLE"), "AD", ("bruiser", "anti_tank", "splitpush", "frontline")),
    (92, "Riven", "Riven", ("TOP",), "AD", ("skirmisher", "mobility", "early", "knockup")),
    (6, "Urgot", "Urgot", ("TOP",), "AD", ("bruiser", "frontline", "anti_dive")),
    (2, "Olaf", "Olaf", ("TOP", "JUNGLE"), "AD", ("bruiser", "early", "frontline")),
    (27, "Singed", "Singed", ("TOP",), "AP", ("frontline", "anti_dash", "teamfight")),
    (17, "Teemo", "Teemo", ("TOP",), "AP", ("poke", "lane_bully", "anti_ad")),
    (85, "Kennen", "Kennen", ("TOP", "MIDDLE"), "AP", ("engage", "teamfight", "poke")),
    (10, "Kayle", "Kayle", ("TOP", "MIDDLE"), "AP", ("hypercarry", "scaling", "peel")),
    (31, "Chogath", "Cho'Gath", ("TOP", "MIDDLE"), "AP", ("tank", "frontline", "knockup", "sustain")),
    (79, "Gragas", "Gragas", ("TOP", "JUNGLE", "MIDDLE", "UTILITY"), "AP", ("tank", "frontline", "engage", "anti_dive", "knockup")),
    (106, "Volibear", "Volibear", ("TOP", "JUNGLE"), "MIXED", ("frontline", "diver", "early", "engage")),
    (74, "Heimerdinger", "Heimerdinger", ("TOP", "MIDDLE", "UTILITY", "BOTTOM"), "AP", ("poke", "siege", "waveclear", "anti_engage")),
    (240, "Kled", "Kled", ("TOP",), "AD", ("diver", "engage", "early", "frontline")),
    (133, "Quinn", "Quinn", ("TOP",), "AD", ("roam", "lane_bully", "mobility")),
    # JUNGLE
    (64, "LeeSin", "Lee Sin", ("JUNGLE",), "AD", ("early", "playmaker", "diver", "mobility")),
    (254, "Vi", "Vi", ("JUNGLE",), "AD", ("engage", "pick", "frontline", "knockup", "diver")),
    (234, "Viego", "Viego", ("JUNGLE",), "AD", ("skirmisher", "reset", "scaling")),
    (59, "JarvanIV", "Jarvan IV", ("JUNGLE",), "AD", ("engage", "early", "frontline", "knockup", "diver")),
    (113, "Sejuani", "Sejuani", ("JUNGLE", "TOP"), "AP", ("tank", "frontline", "engage", "peel")),
    (76, "Nidalee", "Nidalee", ("JUNGLE",), "AP", ("early", "poke", "tempo", "mobility")),
    (876, "Lillia", "Lillia", ("JUNGLE",), "AP", ("skirmisher", "teamfight", "anti_tank", "mobility")),
    (203, "Kindred", "Kindred", ("JUNGLE",), "AD", ("marksman", "scaling", "utility", "anti_tank")),
    (120, "Hecarim", "Hecarim", ("JUNGLE",), "AD", ("engage", "tempo", "diver", "mobility")),
    (78, "Poppy", "Poppy", ("JUNGLE", "TOP", "UTILITY"), "AD", ("tank", "frontline", "anti_dash", "peel", "anti_dive")),
    (121, "Khazix", "Kha'Zix", ("JUNGLE",), "AD", ("assassin", "pick", "snowball", "mobility")),
    (60, "Elise", "Elise", ("JUNGLE",), "AP", ("early", "pick", "diver")),
    (421, "RekSai", "Rek'Sai", ("JUNGLE",), "AD", ("early", "engage", "frontline", "knockup")),
    (5, "XinZhao", "Xin Zhao", ("JUNGLE",), "AD", ("early", "frontline", "engage", "knockup", "diver")),
    (32, "Amumu", "Amumu", ("JUNGLE", "UTILITY"), "AP", ("tank", "frontline", "engage", "teamfight")),
    (131, "Diana", "Diana", ("JUNGLE", "MIDDLE"), "AP", ("diver", "engage", "knockup", "teamfight")),
    (245, "Ekko", "Ekko", ("JUNGLE", "MIDDLE"), "AP", ("assassin", "skirmisher", "mobility")),
    (28, "Evelynn", "Evelynn", ("JUNGLE",), "AP", ("assassin", "anti_tank", "pick")),
    (9, "Fiddlesticks", "Fiddlesticks", ("JUNGLE", "UTILITY"), "AP", ("engage", "teamfight", "anti_dive")),
    (30, "Karthus", "Karthus", ("JUNGLE", "BOTTOM", "MIDDLE"), "AP", ("scaling", "teamfight", "global", "immobile")),
    (154, "Zac", "Zac", ("JUNGLE", "TOP", "UTILITY"), "AP", ("tank", "frontline", "engage", "knockup")),
    (33, "Rammus", "Rammus", ("JUNGLE",), "AP", ("tank", "frontline", "anti_ad", "engage")),
    (20, "Nunu", "Nunu & Willump", ("JUNGLE",), "AP", ("tank", "frontline", "engage", "sustain")),
    (56, "Nocturne", "Nocturne", ("JUNGLE",), "AD", ("diver", "global", "pick", "assassin")),
    (233, "Briar", "Briar", ("JUNGLE",), "AD", ("diver", "sustain", "engage")),
    (104, "Graves", "Graves", ("JUNGLE",), "AD", ("skirmisher", "anti_ad", "early")),
    (141, "Kayn", "Kayn", ("JUNGLE",), "AD", ("skirmisher", "assassin", "mobility")),
    (200, "Belveth", "Bel'Veth", ("JUNGLE",), "AD", ("skirmisher", "anti_tank", "scaling", "mobility")),
    (107, "Rengar", "Rengar", ("JUNGLE", "TOP"), "AD", ("assassin", "snowball", "pick")),
    (35, "Shaco", "Shaco", ("JUNGLE", "UTILITY"), "AD", ("assassin", "pick", "early")),
    (77, "Udyr", "Udyr", ("JUNGLE", "TOP"), "MIXED", ("frontline", "bruiser", "anti_dive")),
    (102, "Shyvana", "Shyvana", ("JUNGLE",), "MIXED", ("bruiser", "scaling", "teamfight")),
    (19, "Warwick", "Warwick", ("JUNGLE", "TOP"), "MIXED", ("bruiser", "frontline", "early", "sustain", "engage")),
    (72, "Skarner", "Skarner", ("JUNGLE", "TOP"), "AD", ("tank", "frontline", "engage", "peel")),
    (11, "MasterYi", "Master Yi", ("JUNGLE",), "AD", ("skirmisher", "reset", "hypercarry", "anti_tank")),
    (163, "Taliyah", "Taliyah", ("JUNGLE", "MIDDLE"), "AP", ("anti_dash", "roam", "control_mage", "waveclear")),
    (80, "Pantheon", "Pantheon", ("JUNGLE", "TOP", "MIDDLE", "UTILITY"), "AD", ("early", "pick", "global", "bruiser")),
    # MIDDLE
    (103, "Ahri", "Ahri", ("MIDDLE",), "AP", ("pick", "mobility", "blind_safe", "waveclear")),
    (61, "Orianna", "Orianna", ("MIDDLE",), "AP", ("control_mage", "teamfight", "blind_safe", "waveclear", "immobile")),
    (134, "Syndra", "Syndra", ("MIDDLE", "BOTTOM"), "AP", ("burst_mage", "lane_bully", "pick", "waveclear", "immobile")),
    (238, "Zed", "Zed", ("MIDDLE", "JUNGLE"), "AD", ("assassin", "snowball", "splitpush", "mobility")),
    (517, "Sylas", "Sylas", ("MIDDLE", "TOP", "JUNGLE"), "AP", ("skirmisher", "teamfight", "flex", "mobility")),
    (112, "Viktor", "Viktor", ("MIDDLE", "BOTTOM"), "AP", ("control_mage", "scaling", "waveclear", "immobile")),
    (268, "Azir", "Azir", ("MIDDLE",), "AP", ("control_mage", "scaling", "engage", "anti_tank", "waveclear")),
    (7, "Leblanc", "LeBlanc", ("MIDDLE",), "AP", ("assassin", "pick", "early", "mobility")),
    (777, "Yone", "Yone", ("MIDDLE", "TOP"), "MIXED", ("skirmisher", "engage", "knockup", "scaling", "mobility")),
    (157, "Yasuo", "Yasuo", ("MIDDLE", "TOP", "BOTTOM"), "AD", ("skirmisher", "teamfight", "windwall", "knockup", "mobility")),
    (3, "Galio", "Galio", ("MIDDLE", "UTILITY"), "AP", ("tank", "frontline", "anti_ap", "global", "engage", "peel")),
    (711, "Vex", "Vex", ("MIDDLE",), "AP", ("anti_dash", "anti_dive", "burst_mage", "engage", "waveclear")),
    (910, "Hwei", "Hwei", ("MIDDLE", "UTILITY", "BOTTOM"), "AP", ("control_mage", "poke", "waveclear", "immobile")),
    (893, "Aurora", "Aurora", ("MIDDLE", "TOP"), "AP", ("skirmisher", "teamfight", "flex", "mobility")),
    (127, "Lissandra", "Lissandra", ("MIDDLE",), "AP", ("anti_assassin", "anti_dive", "engage", "peel")),
    (55, "Katarina", "Katarina", ("MIDDLE",), "MIXED", ("assassin", "reset", "roam", "mobility")),
    (4, "TwistedFate", "Twisted Fate", ("MIDDLE",), "AP", ("global", "pick", "utility", "waveclear", "immobile")),
    (38, "Kassadin", "Kassadin", ("MIDDLE",), "AP", ("anti_ap", "scaling", "assassin", "mobility")),
    (136, "AurelionSol", "Aurelion Sol", ("MIDDLE", "BOTTOM"), "AP", ("scaling", "waveclear", "teamfight", "anti_tank")),
    (84, "Akali", "Akali", ("MIDDLE", "TOP"), "AP", ("assassin", "skirmisher", "flex", "mobility")),
    (90, "Malzahar", "Malzahar", ("MIDDLE",), "AP", ("anti_assassin", "anti_dive", "pick", "waveclear", "immobile")),
    (800, "Mel", "Mel", ("MIDDLE", "UTILITY", "BOTTOM"), "AP", ("control_mage", "poke", "anti_projectile", "waveclear", "immobile")),
    (105, "Fizz", "Fizz", ("MIDDLE",), "AP", ("assassin", "snowball", "engage", "mobility")),
    (101, "Xerath", "Xerath", ("MIDDLE", "UTILITY"), "AP", ("poke", "artillery", "waveclear", "immobile")),
    (39, "Irelia", "Irelia", ("TOP", "MIDDLE"), "AD", ("diver", "skirmisher", "snowball", "mobility")),
    (23, "Tryndamere", "Tryndamere", ("TOP",), "AD", ("splitpush", "skirmisher", "early", "mobility")),
    (68, "Rumble", "Rumble", ("TOP", "MIDDLE"), "AP", ("teamfight", "lane_bully", "magic_damage", "waveclear")),
    (43, "Karma", "Karma", ("UTILITY", "MIDDLE", "TOP"), "UTILITY", ("enchanter", "poke", "lane_bully", "peel")),
    (69, "Cassiopeia", "Cassiopeia", ("MIDDLE", "TOP", "BOTTOM"), "AP", ("anti_tank", "anti_dash", "scaling", "immobile")),
    (45, "Veigar", "Veigar", ("MIDDLE", "BOTTOM"), "AP", ("burst_mage", "scaling", "anti_dash", "waveclear", "immobile")),
    (8, "Vladimir", "Vladimir", ("MIDDLE", "TOP"), "AP", ("scaling", "sustain", "teamfight")),
    (34, "Anivia", "Anivia", ("MIDDLE",), "AP", ("control_mage", "waveclear", "anti_dive", "immobile")),
    (1, "Annie", "Annie", ("MIDDLE", "UTILITY"), "AP", ("burst_mage", "engage", "immobile")),
    (13, "Ryze", "Ryze", ("MIDDLE", "TOP"), "AP", ("scaling", "waveclear", "roam")),
    (518, "Neeko", "Neeko", ("MIDDLE", "UTILITY"), "AP", ("engage", "burst_mage", "teamfight")),
    (142, "Zoe", "Zoe", ("MIDDLE",), "AP", ("poke", "pick", "immobile")),
    (91, "Talon", "Talon", ("MIDDLE", "JUNGLE"), "AD", ("assassin", "roam", "early", "mobility")),
    (950, "Naafiri", "Naafiri", ("MIDDLE", "JUNGLE"), "AD", ("assassin", "pick", "diver", "mobility")),
    (42, "Corki", "Corki", ("BOTTOM", "MIDDLE"), "AD", ("poke", "early", "mobility", "marksman")),
    # BOTTOM (ADCs + Bot Mages accurately classified!)
    (145, "Kaisa", "Kai'Sa", ("BOTTOM",), "MIXED", ("marksman", "hypercarry", "diver", "anti_tank", "scaling", "mobility")),
    (222, "Jinx", "Jinx", ("BOTTOM",), "AD", ("marksman", "hypercarry", "reset", "teamfight", "waveclear", "immobile")),
    (51, "Caitlyn", "Caitlyn", ("BOTTOM",), "AD", ("marksman", "lane_bully", "poke", "siege", "waveclear")),
    (81, "Ezreal", "Ezreal", ("BOTTOM",), "MIXED", ("marksman", "poke", "blind_safe", "mobility", "anti_dive")),
    (202, "Jhin", "Jhin", ("BOTTOM",), "AD", ("marksman", "pick", "utility", "blind_safe", "immobile")),
    (498, "Xayah", "Xayah", ("BOTTOM",), "AD", ("marksman", "anti_dive", "anti_assassin", "teamfight", "scaling")),
    (236, "Lucian", "Lucian", ("BOTTOM", "MIDDLE"), "AD", ("marksman", "lane_bully", "early", "mobility")),
    (21, "MissFortune", "Miss Fortune", ("BOTTOM",), "AD", ("marksman", "lane_bully", "teamfight", "early", "immobile")),
    (22, "Ashe", "Ashe", ("BOTTOM", "UTILITY"), "AD", ("marksman", "engage", "utility", "lane_bully", "immobile")),
    (67, "Vayne", "Vayne", ("BOTTOM", "TOP"), "AD", ("marksman", "anti_tank", "hypercarry", "duelist", "mobility")),
    (119, "Draven", "Draven", ("BOTTOM",), "AD", ("marksman", "lane_bully", "snowball", "early")),
    (901, "Smolder", "Smolder", ("BOTTOM", "MIDDLE"), "MIXED", ("marksman", "scaling", "poke", "waveclear", "anti_tank")),
    (360, "Samira", "Samira", ("BOTTOM",), "AD", ("marksman", "diver", "reset", "snowball", "mobility")),
    (96, "KogMaw", "Kog'Maw", ("BOTTOM",), "MIXED", ("marksman", "hypercarry", "anti_tank", "scaling", "immobile")),
    (15, "Sivir", "Sivir", ("BOTTOM",), "AD", ("marksman", "waveclear", "anti_dive", "teamfight", "scaling")),
    (110, "Varus", "Varus", ("BOTTOM",), "MIXED", ("marksman", "poke", "engage", "anti_tank", "immobile")),
    (235, "Senna", "Senna", ("UTILITY", "BOTTOM"), "AD", ("marksman", "poke", "sustain", "scaling", "immobile")),
    (18, "Tristana", "Tristana", ("BOTTOM", "MIDDLE"), "AD", ("marksman", "hypercarry", "mobility", "siege", "waveclear", "anti_dive")),
    (29, "Twitch", "Twitch", ("BOTTOM",), "AD", ("marksman", "hypercarry", "scaling", "teamfight", "immobile")),
    (523, "Aphelios", "Aphelios", ("BOTTOM",), "AD", ("marksman", "hypercarry", "scaling", "teamfight", "immobile")),
    (221, "Zeri", "Zeri", ("BOTTOM",), "AD", ("marksman", "hypercarry", "mobility", "scaling")),
    (429, "Kalista", "Kalista", ("BOTTOM",), "AD", ("marksman", "lane_bully", "early", "mobility")),
    (895, "Nilah", "Nilah", ("BOTTOM",), "AD", ("marksman", "diver", "anti_ad", "scaling", "mobility")),
    (804, "Yunara", "Yunara", ("BOTTOM",), "AD", ("marksman", "hypercarry", "scaling", "teamfight")),
    # UTILITY (SUPPORT) & ICONIC ARAM / BOT MAGES
    (412, "Thresh", "Thresh", ("UTILITY",), "UTILITY", ("playmaker", "engage", "peel")),
    (111, "Nautilus", "Nautilus", ("UTILITY",), "UTILITY", ("tank", "frontline", "engage", "knockup", "pick")),
    (89, "Leona", "Leona", ("UTILITY",), "UTILITY", ("tank", "engage", "frontline")),
    (117, "Lulu", "Lulu", ("UTILITY",), "UTILITY", ("enchanter", "peel", "anti_assassin", "anti_dive")),
    (40, "Janna", "Janna", ("UTILITY",), "UTILITY", ("enchanter", "peel", "anti_dive", "anti_engage", "knockup")),
    (267, "Nami", "Nami", ("UTILITY",), "UTILITY", ("enchanter", "lane_bully", "sustain", "knockup")),
    (201, "Braum", "Braum", ("UTILITY",), "UTILITY", ("tank", "frontline", "peel", "anti_dive", "anti_engage", "knockup")),
    (497, "Rakan", "Rakan", ("UTILITY",), "UTILITY", ("engage", "playmaker", "mobility", "knockup")),
    (526, "Rell", "Rell", ("UTILITY",), "UTILITY", ("tank", "frontline", "engage", "knockup", "teamfight")),
    (902, "Milio", "Milio", ("UTILITY",), "UTILITY", ("enchanter", "peel", "sustain", "scaling", "anti_dive")),
    (12, "Alistar", "Alistar", ("UTILITY",), "UTILITY", ("tank", "frontline", "engage", "peel", "knockup", "anti_dive")),
    (555, "Pyke", "Pyke", ("UTILITY",), "AD", ("assassin", "pick", "roam", "mobility")),
    (53, "Blitzcrank", "Blitzcrank", ("UTILITY",), "UTILITY", ("pick", "engage", "knockup", "tank")),
    (99, "Lux", "Lux", ("UTILITY", "MIDDLE", "BOTTOM"), "AP", ("poke", "pick", "burst_mage", "waveclear", "immobile")),
    (16, "Soraka", "Soraka", ("UTILITY",), "UTILITY", ("enchanter", "sustain", "peel", "immobile")),
    (37, "Sona", "Sona", ("UTILITY",), "AP", ("enchanter", "sustain", "teamfight", "immobile")),
    (147, "Seraphine", "Seraphine", ("UTILITY", "MIDDLE", "BOTTOM"), "AP", ("enchanter", "teamfight", "waveclear", "sustain", "immobile")),
    (57, "Maokai", "Maokai", ("UTILITY", "TOP", "JUNGLE"), "AP", ("tank", "engage", "frontline", "anti_dive")),
    (115, "Ziggs", "Ziggs", ("MIDDLE", "BOTTOM"), "AP", ("poke", "siege", "waveclear", "immobile")),
    (63, "Brand", "Brand", ("UTILITY", "MIDDLE", "JUNGLE", "BOTTOM"), "AP", ("burst_mage", "anti_tank", "teamfight", "immobile")),
    (50, "Swain", "Swain", ("UTILITY", "MIDDLE", "TOP", "BOTTOM"), "AP", ("bruiser", "frontline", "teamfight", "sustain")),
    (25, "Morgana", "Morgana", ("UTILITY", "MIDDLE"), "AP", ("peel", "pick", "anti_engage", "immobile")),
    (161, "Velkoz", "Vel'Koz", ("UTILITY", "MIDDLE"), "AP", ("poke", "artillery", "anti_tank", "waveclear", "immobile")),
    (143, "Zyra", "Zyra", ("UTILITY", "JUNGLE"), "AP", ("poke", "anti_engage", "teamfight", "immobile")),
    (26, "Zilean", "Zilean", ("UTILITY", "MIDDLE"), "AP", ("enchanter", "peel", "utility", "anti_assassin")),
    (223, "TahmKench", "Tahm Kench", ("TOP", "UTILITY"), "AP", ("tank", "peel", "frontline", "anti_assassin")),
    (888, "Renata", "Renata Glasc", ("UTILITY",), "UTILITY", ("enchanter", "peel", "anti_dive", "anti_engage")),
    (44, "Taric", "Taric", ("UTILITY",), "UTILITY", ("tank", "frontline", "peel", "anti_ad", "anti_dive")),
    (350, "Yuumi", "Yuumi", ("UTILITY",), "UTILITY", ("enchanter", "peel", "sustain")),
    (432, "Bard", "Bard", ("UTILITY",), "UTILITY", ("playmaker", "roam", "pick")),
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
                stat_info = item.get("info") or {}
                atk_rating = int(stat_info.get("attack", 5) or 0)
                mag_rating = int(stat_info.get("magic", 5) or 0)
                if "marksman" in tags and "mage" not in tags:
                    dmg = "AD"
                elif "mage" in tags and atk_rating <= 5:
                    dmg = "AP"
                elif "support" in tags and mag_rating <= 6 and atk_rating <= 5:
                    dmg = "UTILITY"
                elif mag_rating >= atk_rating + 2:
                    dmg = "AP"
                elif atk_rating >= mag_rating + 2:
                    dmg = "AD"
                else:
                    dmg = "MIXED"
                derived_traits = list(tags)
                if "tank" in tags and "frontline" not in derived_traits:
                    derived_traits.append("frontline")
                if "support" in tags and "peel" not in derived_traits:
                    derived_traits.append("peel")
                info = ChampionInfo(
                    champion_id=cid,
                    key=key,
                    name=name,
                    roles=(),
                    damage_type=dmg,
                    traits=tuple(dict.fromkeys(derived_traits)),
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
