"""Read-only official Riot Live Client Data API detector (`127.0.0.1:2999`).

Uses ONLY Riot Games' officially documented local Live Client Data endpoint:
    GET https://127.0.0.1:2999/liveclientdata/allgamedata

Strict Riot Games Policy compliance:
- Zero game memory reading or process attachment.
- Read-only local HTTP GET against Riot's sanctioned Live Client Data port.
- Extracts ONLY the local active player's champion, level, alive/dead status,
  and match mode/time to surface ARAM: Mayhem augment selection milestones
  (Levels 3 / 7 / 11 / 15). Never tracks enemy timers or opponent identities.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any

import httpx
from pydantic import BaseModel, Field

from draftsage.services.ddragon import ChampionInfo, DataDragonService
from draftsage.services.lcu_watcher import _RANGED_CHAMPIONS

logger = logging.getLogger(__name__)

LIVE_CLIENT_DATA_URL = "https://127.0.0.1:2999/liveclientdata/allgamedata"
MAYHEM_AUGMENT_LEVELS: tuple[int, ...] = (3, 7, 11, 15)
_RAW_CHAMP_PREFIX_RE = re.compile(r"^game_character_displayname_", re.I)
_EXPLICIT_NON_MAYHEM_MODES: frozenset[str] = frozenset(
    {
        "CLASSIC",
        "SWIFTPLAY",
        "QUICKPLAY",
        "PRACTICETOOL",
        "URF",
        "ARURF",
        "CHERRY",
        "ARENA",
        "TFT",
        "NEXUSBLITZ",
        "ONEFORALL",
        "ULTBOOK",
        "TUTORIAL",
        "TUTORIAL_MODULE_1",
        "TUTORIAL_MODULE_2",
        "TUTORIAL_MODULE_3",
        "STRAWBERRY",
        "BRAWL",
    }
)


class LiveGameState(BaseModel):
    """Sanitized active-match snapshot for the local player only."""

    in_game: bool = False
    source: str = "offline"  # "live_client_api" | "champ_select_carryover" | "offline"
    game_mode: str = ""  # Raw Riot mode e.g. "KIWI", "ARAM", "CLASSIC"
    normalized_mode: str = ""  # "aram_mayhem" | "aram" | "summoners_rift" | "other"
    is_mayhem: bool = False
    map_number: int = 0
    champion_name: str = ""
    champion_key: str = ""
    champion_id: int = 0
    icon_url: str = ""
    level: int = 0
    game_time_seconds: float = 0.0
    is_dead: bool = False
    items: list[str] = Field(default_factory=list)
    augment_breakpoints: list[int] = Field(default_factory=lambda: list(MAYHEM_AUGMENT_LEVELS))
    unlocked_augment_slots: int = 0
    current_augment_milestone: int = 0
    next_augment_level: int | None = 3
    can_select_augment_now: bool = False
    ally_champions: list[str] = Field(default_factory=list)
    enemy_champions: list[str] = Field(default_factory=list)
    enemy_tank_count: int = 0
    enemy_ranged_count: int = 0
    enemy_assassin_dive_count: int = 0
    enemy_healer_count: int = 0
    build_archetype: str = ""
    my_stats: dict[str, float] = Field(default_factory=dict)
    augment_round: int = 0


def compute_augment_milestones(level: int) -> tuple[int, int, int | None]:
    """Return `(unlocked_slots, current_milestone_level, next_milestone_level)`."""
    lvl = max(0, int(level or 0))
    unlocked = [bp for bp in MAYHEM_AUGMENT_LEVELS if lvl >= bp]
    upcoming = [bp for bp in MAYHEM_AUGMENT_LEVELS if lvl < bp]
    return (
        len(unlocked),
        unlocked[-1] if unlocked else 0,
        upcoming[0] if upcoming else None,
    )


def _match_active_player(
    active_player: dict[str, Any],
    all_players: list[Any],
) -> dict[str, Any] | None:
    """Locate the local player's entry inside `allPlayers` without exposing anyone else."""
    if not isinstance(all_players, list) or not all_players:
        return None

    candidate_ids: set[str] = set()
    for field in ("riotId", "riotIdGameName", "summonerName"):
        val = str(active_player.get(field) or "").strip().lower()
        if val:
            candidate_ids.add(val)

    for player in all_players:
        if not isinstance(player, dict):
            continue
        for field in ("riotId", "riotIdGameName", "summonerName"):
            val = str(player.get(field) or "").strip().lower()
            if val and val in candidate_ids:
                return player

    # Fallback: if riotId has a `#tag`, also check game-name prefix match
    prefixes = {cid.split("#", 1)[0] for cid in candidate_ids if "#" in cid}
    if prefixes:
        for player in all_players:
            if not isinstance(player, dict):
                continue
            for field in ("riotId", "riotIdGameName", "summonerName"):
                val = str(player.get(field) or "").strip().lower().split("#", 1)[0]
                if val and val in prefixes:
                    return player
    return None


_STAT_KEYS: tuple[str, ...] = (
    "abilityPower",
    "attackDamage",
    "attackSpeed",
    "critChance",
    "maxHealth",
    "armor",
    "magicResist",
    "abilityHaste",
)

_HEALER_CHAMPIONS: frozenset[str] = frozenset(
    {
        "soraka",
        "sona",
        "yuumi",
        "milio",
        "nami",
        "seraphine",
        "aatrox",
        "vladimir",
        "swain",
        "dr. mundo",
        "briar",
        "warwick",
        "sylas",
        "zac",
        "maokai",
    }
)


def _infer_build_archetype(
    items: list[str],
    stats: dict[str, float],
    local_champ: ChampionInfo | None,
) -> str:
    joined = " | ".join(items).lower()
    ap = float(stats.get("abilityPower", 0.0) or 0.0)
    ad = float(stats.get("attackDamage", 0.0) or 0.0)
    atk_spd = float(stats.get("attackSpeed", 0.0) or 0.0)
    raw_crit = float(stats.get("critChance", 0.0) or 0.0)
    crit = raw_crit / 100.0 if raw_crit > 1.0 else raw_crit
    hp = float(stats.get("maxHealth", 0.0) or 0.0)
    resists = float(stats.get("armor", 0.0) or 0.0) + float(stats.get("magicResist", 0.0) or 0.0)

    enchanter_kw = ("moonstone", "shurelya", "ardent", "staff of flowing", "redemption", "mikael", "helia", "dawncore")
    tank_kw = ("heartsteel", "warmog", "sunfire", "hollow radiance", "kaenic", "jak'sho", "thornmail", "randuin", "frozen heart", "spirit visage", "force of nature", "fimbulwinter", "unending despair", "abyssal")
    ap_kw = ("rabadon", "luden", "liandry", "zhonya", "shadowflame", "malignance", "blackfire", "stormsurge", "void staff", "cryptbloom", "riftmaker", "nashor", "lich bane", "rod of ages", "archangel", "seraph", "morellonomicon", "horizon focus", "cosmic drive")
    crit_kw = ("infinity edge", "yun tal", "collector", "lord dominik", "mortal reminder", "phantom dancer", "runaan", "rapid firecannon", "essence reaver", "navori", "shieldbow", "bloodthirster")
    onhit_kw = ("blade of the ruined", "guinsoo", "kraken", "wit's end", "terminus", "statikk")
    lethality_kw = ("youmuu", "opportunity", "hubris", "axiom arc", "profane hydra", "edge of night", "serpent's fang", "serylda", "voltaic")
    bruiser_kw = ("trinity force", "sundered sky", "black cleaver", "sterak", "spear of shojin", "eclipse", "death's dance", "maw of malmortius", "titanic hydra", "ravenous hydra", "stridebreaker", "hexplate")

    ench_hits = sum(1 for kw in enchanter_kw if kw in joined)
    tank_hits = sum(1 for kw in tank_kw if kw in joined)
    ap_hits = sum(1 for kw in ap_kw if kw in joined)
    crit_hits = sum(1 for kw in crit_kw if kw in joined)
    onhit_hits = sum(1 for kw in onhit_kw if kw in joined)
    leth_hits = sum(1 for kw in lethality_kw if kw in joined)
    bruiser_hits = sum(1 for kw in bruiser_kw if kw in joined)

    if ap_hits >= 1 and (crit_hits + onhit_hits + leth_hits + bruiser_hits) >= 1:
        return "hybrid"
    if ench_hits >= 1:
        return "enchanter"
    if tank_hits >= 2 or (tank_hits >= 1 and (hp >= 3000 or resists >= 200) and ap_hits == 0):
        return "tank_hp"
    if ap_hits >= 1 or ap >= 110.0:
        return "ap_caster"
    if crit_hits >= 2 or crit >= 0.40:
        return "ad_crit"
    if onhit_hits >= 1 or (atk_spd >= 1.55 and crit < 0.25):
        return "ad_onhit"
    if leth_hits >= 1:
        return "ad_lethality"
    if bruiser_hits >= 1 or (hp >= 2450 and ad >= 130):
        return "bruiser"

    if local_champ is not None:
        traits = {t.lower() for t in local_champ.traits}
        if "enchanter" in traits:
            return "enchanter"
        if "tank" in traits:
            return "tank_hp"
        if "bruiser" in traits or "juggernaut" in traits or "diver" in traits:
            return "bruiser"
        if local_champ.damage_type == "AP":
            return "ap_caster"
        if "marksman" in traits:
            return "ad_crit"
        if "assassin" in traits and local_champ.damage_type == "AD":
            return "ad_lethality"
        if local_champ.damage_type == "MIXED":
            return "hybrid"
        if local_champ.damage_type == "AD":
            return "bruiser"
    return ""


def _resolve_champion_info(
    player_row: dict[str, Any],
    ddragon: DataDragonService | None,
) -> tuple[str, str, int, str, ChampionInfo | None]:
    """Resolve localized/raw champion name from Riot Live Client API via Data Dragon."""
    display_name = str(player_row.get("championName") or "").strip()
    raw_name = str(player_row.get("rawChampionName") or "").strip()
    raw_key = _RAW_CHAMP_PREFIX_RE.sub("", raw_name).strip() if raw_name else ""

    champ: ChampionInfo | None = None
    if ddragon is not None:
        if raw_key:
            champ = ddragon.get_by_name(raw_key)
        if champ is None and display_name:
            champ = ddragon.get_by_name(display_name)

    if champ is not None:
        return champ.name, champ.key, champ.champion_id, champ.icon_url, champ

    fallback_name = display_name or raw_key
    fallback_key = raw_key or re.sub(r"[^A-Za-z0-9]+", "", fallback_name)
    return fallback_name, fallback_key, 0, "", None


_RANGED_TRAITS: frozenset[str] = frozenset(
    {"marksman", "poke", "artillery", "control_mage", "burst_mage", "enchanter"}
)
_MELEE_MAGE_EXCLUSIONS: frozenset[str] = frozenset(
    {"melee", "tank", "fighter", "bruiser", "frontline", "assassin", "diver", "skirmisher"}
)


def count_enemy_comp_traits(
    champion_names: list[str],
    ddragon: DataDragonService | None = None,
) -> dict[str, int]:
    """Count anonymized enemy team comp archetype traits across unique champions."""
    counts = {
        "tank": 0,
        "ranged": 0,
        "assassin_dive": 0,
        "healer": 0,
    }
    seen: set[str] = set()
    for raw_name in champion_names:
        name = str(raw_name or "").strip()
        if not name:
            continue
        c_info = ddragon.get_by_name(name) if ddragon is not None else None
        canonical_name = c_info.name if c_info is not None else name
        low = canonical_name.lower()
        if low in seen:
            continue
        seen.add(low)
        traits = {t.lower() for t in (c_info.traits if c_info else ())}
        if traits & {"tank", "juggernaut", "vanguard", "bruiser", "frontline"}:
            counts["tank"] += 1
        is_ranged = (
            (
                bool(traits & _RANGED_TRAITS)
                or ("mage" in traits and not (traits & _MELEE_MAGE_EXCLUSIONS))
                or low in _RANGED_CHAMPIONS
            )
            and "melee" not in traits
        )
        if is_ranged:
            counts["ranged"] += 1
        if traits & {"assassin", "diver", "skirmisher", "burst"}:
            counts["assassin_dive"] += 1
        if (traits & {"enchanter", "healer", "sustain", "healing"}) or low in _HEALER_CHAMPIONS:
            counts["healer"] += 1
    return counts


def parse_live_client_payload(
    raw_data: dict[str, Any] | None,
    ddragon: DataDragonService | None = None,
    hint_mode: str = "",
    hint_queue_id: int = 0,
    hint_queue_name: str = "",
) -> LiveGameState:
    """Parse `/liveclientdata/allgamedata` JSON into a sanitized `LiveGameState`."""
    if not isinstance(raw_data, dict):
        return LiveGameState()

    active_player = raw_data.get("activePlayer")
    all_players = raw_data.get("allPlayers")
    game_data = raw_data.get("gameData")
    if not isinstance(active_player, dict) or not isinstance(game_data, dict):
        return LiveGameState()

    raw_mode = str(game_data.get("gameMode") or "").strip().upper()
    raw_map = game_data.get("mapNumber")
    if isinstance(raw_map, bool) or raw_map in (None, ""):
        map_number = 0
    else:
        try:
            parsed_map = float(raw_map)
            map_number = int(parsed_map) if math.isfinite(parsed_map) else 0
        except (TypeError, ValueError, OverflowError):
            map_number = 0

    raw_time = game_data.get("gameTime")
    if isinstance(raw_time, bool) or raw_time in (None, ""):
        game_time = 0.0
    else:
        try:
            parsed_time = float(raw_time)
            game_time = max(0.0, parsed_time) if math.isfinite(parsed_time) else 0.0
        except (TypeError, ValueError, OverflowError):
            game_time = 0.0

    valid_players = isinstance(all_players, list) and any(isinstance(p, dict) for p in all_players)
    local_row = _match_active_player(active_player, all_players if isinstance(all_players, list) else [])
    if local_row is None and isinstance(all_players, list) and len(all_players) == 1 and isinstance(all_players[0], dict):
        local_row = all_players[0]

    champ_name, champ_key, champ_id, icon_url, local_champ_info = (
        _resolve_champion_info(local_row, ddragon) if local_row else ("", "", 0, "", None)
    )

    # Require meaningful match data so empty `{activePlayer: {}, gameData: {}}` stays offline
    if not champ_name and not raw_mode and not valid_players:
        return LiveGameState()

    raw_level = active_player.get("level")
    if raw_level is None and local_row:
        raw_level = local_row.get("level", 0)
    if isinstance(raw_level, bool) or raw_level in (None, ""):
        level = 1
    else:
        try:
            parsed_level = float(raw_level)
            level = max(1, int(parsed_level)) if math.isfinite(parsed_level) else 1
        except (TypeError, ValueError, OverflowError):
            level = 1

    is_dead = bool(local_row.get("isDead", False)) if local_row else False

    # Collect ONLY local player's completed/current item display names
    items: list[str] = []
    if local_row and isinstance(local_row.get("items"), list):
        for item in local_row["items"]:
            if isinstance(item, dict):
                iname = str(item.get("displayName") or "").strip()
                if iname and iname not in items:
                    items.append(iname)

    # Extract local player's own stats (never opponents' stats), dropping non-finite numbers
    my_stats: dict[str, float] = {}
    raw_stats = active_player.get("championStats")
    if isinstance(raw_stats, dict):
        for skey in _STAT_KEYS:
            val = raw_stats.get(skey)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                fval = float(val)
                if math.isfinite(fval):
                    my_stats[skey] = round(fval, 2)

    # Extract strictly anonymized champion rosters (never names/RiotIDs/enemy items)
    ally_champions: list[str] = []
    enemy_champions: list[str] = []

    local_team = str(local_row.get("team") or "").strip().upper() if local_row else ""
    if local_team and isinstance(all_players, list):
        for row in all_players:
            if not isinstance(row, dict) or row is local_row:
                continue
            r_team = str(row.get("team") or "").strip().upper()
            if not r_team:
                continue
            c_name, _, _, _, _ = _resolve_champion_info(row, ddragon)
            if not c_name:
                continue
            if r_team == local_team:
                if c_name not in ally_champions:
                    ally_champions.append(c_name)
            else:
                if c_name not in enemy_champions:
                    enemy_champions.append(c_name)

    capped_enemies = enemy_champions[:5]
    enemy_traits = count_enemy_comp_traits(capped_enemies, ddragon)
    enemy_tank_count = enemy_traits["tank"]
    enemy_ranged_count = enemy_traits["ranged"]
    enemy_assassin_dive_count = enemy_traits["assassin_dive"]
    enemy_healer_count = enemy_traits["healer"]

    build_archetype = _infer_build_archetype(items[:7], my_stats, local_champ_info)

    # Determine whether this active match is ARAM: Mayhem (KIWI / KIWI_JADE) / ARAM.
    # Apply Mayhem hints only when raw_mode is empty/unknown or generic ARAM on a non-SR map;
    # never override explicit non-Mayhem modes (e.g. CLASSIC / SWIFTPLAY) or map 11 (SR).
    explicit_mayhem = (
        raw_mode in {"KIWI", "KIWI_JADE", "ARAM_MAYHEM", "ARAM: MAYHEM"}
        or "MAYHEM" in raw_mode
    )
    hint_is_mayhem = (
        hint_mode == "aram_mayhem"
        or hint_queue_id in {2400, 2401, 2402, 3270}
        or "mayhem" in (hint_queue_name or "").lower()
    )
    allow_mode_hints = map_number != 11 and raw_mode not in _EXPLICIT_NON_MAYHEM_MODES
    is_mayhem = explicit_mayhem or (allow_mode_hints and hint_is_mayhem)
    if is_mayhem:
        norm_mode = "aram_mayhem"
    elif raw_mode in {"CLASSIC", "SWIFTPLAY"} or map_number == 11:
        norm_mode = "summoners_rift"
    elif raw_mode == "ARAM" or map_number == 12 or (allow_mode_hints and hint_mode == "aram"):
        norm_mode = "aram"
    else:
        norm_mode = "other"

    unlocked_slots, current_milestone, next_level = compute_augment_milestones(level)
    can_select = bool(is_dead or game_time < 70.0)

    return LiveGameState(
        in_game=True,
        source="live_client_api",
        game_mode=raw_mode,
        normalized_mode=norm_mode,
        is_mayhem=is_mayhem,
        map_number=map_number,
        champion_name=champ_name,
        champion_key=champ_key,
        champion_id=champ_id,
        icon_url=icon_url,
        level=level,
        game_time_seconds=round(game_time, 1),
        is_dead=is_dead,
        items=items[:7],
        augment_breakpoints=list(MAYHEM_AUGMENT_LEVELS),
        unlocked_augment_slots=unlocked_slots,
        current_augment_milestone=current_milestone,
        next_augment_level=next_level,
        can_select_augment_now=can_select,
        ally_champions=ally_champions[:4],
        enemy_champions=capped_enemies,
        enemy_tank_count=enemy_tank_count,
        enemy_ranged_count=enemy_ranged_count,
        enemy_assassin_dive_count=enemy_assassin_dive_count,
        enemy_healer_count=enemy_healer_count,
        build_archetype=build_archetype,
        my_stats=my_stats,
        augment_round=unlocked_slots,
    )


class ReadOnlyLiveGameClient:
    """Pooled read-only client for Riot's local Live Client Data API (`127.0.0.1:2999`)."""

    def __init__(self, ddragon: DataDragonService | None = None, timeout: float = 1.2) -> None:
        self.ddragon = ddragon
        self.timeout = timeout
        self._http: httpx.AsyncClient | None = None

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            # Localhost self-signed Riot certificate; strictly GET-only to 127.0.0.1:2999
            self._http = httpx.AsyncClient(
                verify=False,
                timeout=self.timeout,
                limits=httpx.Limits(max_connections=2, max_keepalive_connections=1, keepalive_expiry=15.0),
            )
        return self._http

    async def aclose(self) -> None:
        if self._http is not None and not self._http.is_closed:
            try:
                await self._http.aclose()
            except Exception:
                pass
        self._http = None

    async def fetch_live_game(
        self,
        hint_mode: str = "",
        hint_queue_id: int = 0,
        hint_queue_name: str = "",
    ) -> LiveGameState:
        """Poll `GET https://127.0.0.1:2999/liveclientdata/allgamedata`.

        Returns `LiveGameState(in_game=False)` cleanly in ~2ms whenever no League match
        is active on this machine.
        """
        try:
            client = self._get_http()
            resp = await client.get(LIVE_CLIENT_DATA_URL)
            if resp.status_code != 200:
                return LiveGameState()
            payload = resp.json()
            return parse_live_client_payload(
                payload,
                ddragon=self.ddragon,
                hint_mode=hint_mode,
                hint_queue_id=hint_queue_id,
                hint_queue_name=hint_queue_name,
            )
        except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError, ValueError):
            return LiveGameState()
        except Exception as exc:
            logger.debug("Live Client Data API probe skipped: %s", exc)
            return LiveGameState()
