"""Runtime Riot Games Developer Policy & Game Integrity enforcement.

References:
- Riot Games General Policies: https://developer.riotgames.com/policies/general
- League of Legends Game-Specific Policies: https://developer.riotgames.com/docs/lol
- Game Memory Access Policy (Oct 6, 2026): Official APIs & LCU only; zero memory reading.
- Champion Select Anonymity Policy: Non-party players in Champ Select must stay anonymized.
"""

from __future__ import annotations

import re
from typing import Any

from draftsage import APP_NAME

# Exact boilerplate required by Riot Games General Policies & Legal Jibber Jabber.
RIOT_LEGAL_DISCLAIMER = (
    f"{APP_NAME} isn't endorsed by Riot Games and doesn't reflect the views or opinions "
    "of Riot Games or anyone officially involved in producing or managing Riot Games "
    "properties. Riot Games, and all associated properties are trademarks or registered "
    "trademarks of Riot Games, Inc."
)

# Strict read-only allowlist of League Client API (LCU) endpoints.
# - No write actions (no auto-pick, auto-ban, auto-accept, auto-dodge, or chat injection).
# - No match-history or mastery endpoints via LCU (must use official Riot API instead).
# - No lobby-revealer or chat-participant endpoints (preserves Champ Select Anonymity).
ALLOWED_LCU_ENDPOINTS: frozenset[str] = frozenset(
    {
        "/lol-champ-select/v1/session",
        "/lol-gameflow/v1/gameflow-phase",
        "/lol-gameflow/v1/session",
        "/lol-summoner/v1/current-summoner",
    }
)

ALLOWED_LCU_WS_EVENTS: frozenset[str] = frozenset(
    {
        "OnJsonApiEvent_lol-champ-select_v1_session",
        "OnJsonApiEvent_lol-gameflow_v1_gameflow-phase",
    }
)

# Strict read-only allowlist for Riot's official local Live Client Data API (127.0.0.1:2999).
# Used ONLY for local active-player champion/level/mode detection in ARAM: Mayhem (zero memory access).
ALLOWED_LIVE_CLIENT_ENDPOINTS: frozenset[str] = frozenset(
    {
        "/liveclientdata/allgamedata",
    }
)

# Riot policy prohibits displaying custom match histories without RSO opt-in,
# Arena Augment win rates, Brawl mode data, or League Classic aggregated data.
EXCLUDED_QUEUE_IDS: frozenset[int] = frozenset(
    {
        0,     # Custom games (requires RSO opt-in to publicly expose)
        1700,  # Arena (no Augment/Arena win-rate display)
        1710,  # Arena
        2300,  # Brawl (disallowed by Riot policy)
    }
)

# Riot Game Integrity Policy:
# "Products should increase, and not decrease the diversity of game decisions...
#  Products should not remove game decisions, but may highlight decisions that are
#  important and give multiple choices to help players make good decisions."
MIN_RECOMMENDATION_CHOICES = 3

# Sensitive player identity fields scrubbed for non-self players in Champ Select.
_IDENTITY_FIELDS = frozenset(
    {
        "summonerName",
        "riotId",
        "gameName",
        "tagLine",
        "puuid",
        "summonerId",
        "accountId",
        "obfuscatedPuuid",
        "obfuscatedSummonerId",
        "nameVisibilityType",
    }
)

_FORBIDDEN_OUTPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("arena_augment_winrate", re.compile(r"\baugment\b.{0,30}\bwin\s*rate\b", re.I)),
    ("mmr_calculator", re.compile(r"\b(estimated|calculated|hidden)\s+(mmr|elo)\b", re.I)),
    ("enemy_cooldown_timer", re.compile(r"\benemy\s+(ult|ultimate|flash|summoner)\s+timer\b", re.I)),
)


class RiotComplianceViolationError(RuntimeError):
    """Raised whenever an operation would violate Riot Games Developer Policies."""


def assert_lcu_request_compliant(method: str, path: str) -> None:
    """Enforce read-only, allowlisted LCU API usage."""
    normalized_method = method.strip().upper()
    if normalized_method != "GET":
        raise RiotComplianceViolationError(
            f"Disallowed LCU HTTP method '{normalized_method}' on '{path}'. "
            "DraftSage enforces strict read-only LCU access (no auto-pick/ban/accept)."
        )

    clean_path = path.split("?", 1)[0].rstrip("/")
    if clean_path not in ALLOWED_LCU_ENDPOINTS:
        raise RiotComplianceViolationError(
            f"Disallowed LCU endpoint '{clean_path}'. "
            f"Only allowlisted read-only endpoints are permitted: {sorted(ALLOWED_LCU_ENDPOINTS)}."
        )


def assert_riot_api_path_compliant(path: str) -> None:
    """Block deprecated Summoner Name endpoints and ensure PUUID/Riot ID usage."""
    clean_path = path.split("?", 1)[0].lower()
    if "/summoners/by-name/" in clean_path:
        raise RiotComplianceViolationError(
            "Deprecated endpoint '/summoners/by-name/' is prohibited. "
            "Use ACCOUNT-V1 '/riot/account/v1/accounts/by-riot-id/{gameName}/{tagLine}' "
            "and PUUID-based endpoints instead."
        )


def extract_gameflow_queue_metadata(raw_gameflow: dict[str, Any] | None) -> dict[str, Any]:
    """Extract ONLY non-identifying queue & game-mode metadata from `/lol-gameflow/v1/session`.

    Never reads team rosters or player identities so Champ Select Anonymity stays intact.
    """
    if not isinstance(raw_gameflow, dict):
        return {"queue_id": 0, "raw_game_mode": "", "queue_name": "", "map_id": 0}
    game_data = raw_gameflow.get("gameData")
    game_data = game_data if isinstance(game_data, dict) else {}
    queue = game_data.get("queue")
    queue = queue if isinstance(queue, dict) else {}
    map_info = raw_gameflow.get("map")
    if not isinstance(map_info, dict):
        map_info = game_data.get("map")
    map_info = map_info if isinstance(map_info, dict) else {}

    raw_qid = queue.get("id", 0)
    try:
        queue_id = int(raw_qid) if raw_qid is not None and not isinstance(raw_qid, bool) else 0
    except (TypeError, ValueError):
        queue_id = 0

    raw_mid = map_info.get("id", queue.get("mapId", game_data.get("mapId", 0)))
    try:
        map_id = int(raw_mid) if raw_mid is not None and not isinstance(raw_mid, bool) else 0
    except (TypeError, ValueError):
        map_id = 0

    raw_mode = str(queue.get("gameMode") or map_info.get("gameMode") or "").strip().upper()
    queue_name = str(queue.get("name") or queue.get("description") or "").strip()
    return {
        "queue_id": queue_id,
        "raw_game_mode": raw_mode,
        "queue_name": queue_name,
        "map_id": map_id,
    }


def anonymize_champ_select_session(
    raw_session: dict[str, Any],
) -> dict[str, Any]:
    """Scrub all non-self player identity fields from an LCU champ-select payload.

    Enforces Riot's Champion Select Anonymity policy so teammates and opponents
    cannot be de-anonymized or scouted during Ranked Solo/Duo draft.
    """
    if not isinstance(raw_session, dict):
        raw_session = {}
    local_cell_id = raw_session.get("localPlayerCellId")

    def _scrub_team(members: Any, prefix: str) -> list[dict[str, Any]]:
        if not isinstance(members, list):
            return []
        scrubbed: list[dict[str, Any]] = []
        ally_counter = 0
        for idx, member in enumerate(members, start=1):
            if not isinstance(member, dict):
                continue
            cell_id = member.get("cellId")
            is_self = local_cell_id is not None and cell_id == local_cell_id
            if is_self:
                display_label = "You"
            elif prefix == "Ally":
                ally_counter += 1
                display_label = f"Ally {ally_counter}"
            else:
                display_label = f"Enemy {idx}"

            clean_member = {
                k: v for k, v in member.items() if k not in _IDENTITY_FIELDS
            }
            clean_member["displayLabel"] = display_label
            clean_member["isSelf"] = is_self
            scrubbed.append(clean_member)
        return scrubbed

    my_team = _scrub_team(raw_session.get("myTeam"), "Ally")
    their_team = _scrub_team(raw_session.get("theirTeam"), "Enemy")

    # Preserve ONLY non-identifying ARAM bench & reroll metadata alongside scrubbed teams
    raw_bench = raw_session.get("benchChampions")
    clean_bench: list[int] = []
    if isinstance(raw_bench, list):
        for entry in raw_bench:
            if isinstance(entry, dict):
                cid = entry.get("championId", 0)
            else:
                cid = entry
            if isinstance(cid, bool):
                continue
            try:
                cid_int = int(cid)
                if cid_int > 0:
                    clean_bench.append(cid_int)
            except (TypeError, ValueError):
                continue

    raw_rerolls = raw_session.get("rerollsRemaining", 0)
    try:
        rerolls_int = int(raw_rerolls) if raw_rerolls is not None and not isinstance(raw_rerolls, bool) else 0
    except (TypeError, ValueError):
        rerolls_int = 0

    raw_actions = raw_session.get("actions")
    raw_bans = raw_session.get("bans")
    raw_timer = raw_session.get("timer")

    # Strip any chat details or lobby metadata that could expose hidden Riot IDs
    return {
        "localPlayerCellId": local_cell_id,
        "myTeam": my_team,
        "theirTeam": their_team,
        "actions": raw_actions if isinstance(raw_actions, list) else [],
        "bans": raw_bans if isinstance(raw_bans, dict) else {},
        "timer": raw_timer if isinstance(raw_timer, dict) else {},
        "benchEnabled": bool(raw_session.get("benchEnabled", False)),
        "benchChampions": clean_bench,
        "rerollsRemaining": rerolls_int,
        "queueId": raw_session.get("queueId", 0),
        "gameMode": raw_session.get("gameMode", ""),
        "isCustomGame": bool(raw_session.get("isCustomGame", False)),
        "anonymized": True,
    }


def validate_recommendation_bundle(
    recommendations: list[dict[str, Any]],
    unavailable_champion_names: set[str],
    narrative_text: str = "",
) -> list[str]:
    """Validate that AI recommendations comply with Riot Game Integrity Policies.

    Returns a list of compliance violation messages (empty list == fully compliant).
    """
    violations: list[str] = []

    if len(recommendations) < MIN_RECOMMENDATION_CHOICES:
        violations.append(
            f"Riot Game Integrity requires presenting multiple choices (>= {MIN_RECOMMENDATION_CHOICES}) "
            f"to preserve player agency; received {len(recommendations)}."
        )

    seen_names: set[str] = set()
    unavailable_lower = {c.lower() for c in unavailable_champion_names}

    for rec in recommendations:
        champ = str(rec.get("champion_name", "")).strip()
        if not champ:
            violations.append("Recommendation missing champion_name.")
            continue
        key = champ.lower()
        if key in seen_names:
            violations.append(f"Duplicate recommendation '{champ}' reduces decision diversity.")
        seen_names.add(key)

        if key in unavailable_lower:
            violations.append(
                f"Recommended champion '{champ}' is already banned or picked in this draft."
            )

    text_parts: list[str] = [str(narrative_text or "")]
    for r in recommendations:
        for field in ("rationale", "matchup_note", "tradeoff", "tag"):
            val = r.get(field)
            if val:
                text_parts.append(str(val))
        for list_field in ("synergy_notes", "counter_notes"):
            vals = r.get(list_field)
            if isinstance(vals, (list, tuple)):
                text_parts.extend(str(item) for item in vals if item)
            elif vals:
                text_parts.append(str(vals))
    combined_text = "\n".join(text_parts)
    for rule_id, pattern in _FORBIDDEN_OUTPUT_PATTERNS:
        if pattern.search(combined_text):
            violations.append(f"Output matched prohibited Riot policy pattern: {rule_id}.")

    return violations
