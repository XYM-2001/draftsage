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
import re
from typing import Any

import httpx
from pydantic import BaseModel, Field

from draftsage.services.ddragon import ChampionInfo, DataDragonService

logger = logging.getLogger(__name__)

LIVE_CLIENT_DATA_URL = "https://127.0.0.1:2999/liveclientdata/allgamedata"
MAYHEM_AUGMENT_LEVELS: tuple[int, ...] = (3, 7, 11, 15)
_RAW_CHAMP_PREFIX_RE = re.compile(r"^game_character_displayname_", re.I)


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


def _resolve_champion_info(
    player_row: dict[str, Any],
    ddragon: DataDragonService | None,
) -> tuple[str, str, int, str]:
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
        return champ.name, champ.key, champ.champion_id, champ.icon_url

    fallback_name = display_name or raw_key
    fallback_key = raw_key or re.sub(r"[^A-Za-z0-9]+", "", fallback_name)
    return fallback_name, fallback_key, 0, ""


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
    try:
        map_number = int(game_data.get("mapNumber") or 0)
    except (TypeError, ValueError):
        map_number = 0
    try:
        game_time = max(0.0, float(game_data.get("gameTime") or 0.0))
    except (TypeError, ValueError):
        game_time = 0.0

    local_row = _match_active_player(active_player, all_players if isinstance(all_players, list) else [])
    if local_row is None and isinstance(all_players, list) and len(all_players) == 1 and isinstance(all_players[0], dict):
        local_row = all_players[0]

    champ_name, champ_key, champ_id, icon_url = (
        _resolve_champion_info(local_row, ddragon) if local_row else ("", "", 0, "")
    )

    raw_level = active_player.get("level")
    if raw_level is None and local_row:
        raw_level = local_row.get("level", 0)
    try:
        level = max(1, int(raw_level or 1))
    except (TypeError, ValueError):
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

    # Determine whether this active match is ARAM: Mayhem (KIWI / KIWI_JADE) / ARAM
    is_mayhem = (
        raw_mode in {"KIWI", "KIWI_JADE", "ARAM_MAYHEM", "ARAM: MAYHEM"}
        or "MAYHEM" in raw_mode
        or hint_mode == "aram_mayhem"
        or hint_queue_id in {2400, 2401, 2402, 3270}
        or "mayhem" in (hint_queue_name or "").lower()
    )
    if is_mayhem:
        norm_mode = "aram_mayhem"
    elif raw_mode == "ARAM" or map_number == 12 or hint_mode == "aram":
        norm_mode = "aram"
    elif raw_mode in {"CLASSIC", "SWIFTPLAY"} or map_number == 11:
        norm_mode = "summoners_rift"
    else:
        norm_mode = "other"

    unlocked_slots, current_milestone, next_level = compute_augment_milestones(level)
    can_select = bool(is_dead or game_time < 55.0)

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
