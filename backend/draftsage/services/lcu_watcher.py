"""Read-only League Client (LCU) watcher with Riot Compliance & Anonymity guards.

Reads the local League Client `lockfile` (zero game memory reading, zero file
modification, zero write/auto-pick endpoints) and monitors live Champion Select
state to automatically trigger recommendations the moment it is your turn to
ban or pick.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import itertools
import json
import logging
import os
import platform
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

import httpx
from pydantic import BaseModel, Field

from draftsage.compliance.policy import (
    anonymize_champ_select_session,
    assert_lcu_request_compliant,
    extract_gameflow_queue_metadata,
)
from draftsage.services.ddragon import DataDragonService

logger = logging.getLogger(__name__)

GameModeType = Literal["draft", "aram", "aram_mayhem"]

ARAM_QUEUE_IDS: frozenset[int] = frozenset({450, 930})
ARAM_MAYHEM_QUEUE_IDS: frozenset[int] = frozenset({2400, 3270})


def normalize_game_mode(
    raw_game_mode: str = "",
    queue_id: int = 0,
    bench_enabled: bool = False,
    queue_name: str = "",
) -> GameModeType:
    """Resolve LCU queue/gameMode metadata into 'draft', 'aram', or 'aram_mayhem'."""
    mode_u = (raw_game_mode or "").strip().upper()
    name_l = (queue_name or "").strip().lower()
    if (
        queue_id in ARAM_MAYHEM_QUEUE_IDS
        or mode_u in {"KIWI", "KIWI_JADE", "ARAM_MAYHEM", "ARAM: MAYHEM"}
        or "mayhem" in name_l
    ):
        return "aram_mayhem"
    if (
        queue_id in ARAM_QUEUE_IDS
        or mode_u == "ARAM"
        or "aram" in name_l
        or bench_enabled
    ):
        return "aram"
    return "draft"


class DraftSlot(BaseModel):
    cell_id: int
    display_label: str  # "You", "Ally 1..4", "Enemy 1..5" (strictly anonymized!)
    is_self: bool = False
    assigned_role: str = ""
    inferred_role: str = ""
    inferred_role_reason: str = ""
    champion_id: int = 0
    champion_name: str = ""
    champion_key: str = ""
    icon_url: str = ""
    intent_champion_id: int = 0
    intent_champion_name: str = ""
    banned_champion_id: int = 0
    banned_champion_name: str = ""
    is_acting_now: bool = False
    action_type: str = ""  # "ban" | "pick" | ""
    locked_in: bool = False


class BanEntry(BaseModel):
    champion_id: int = 0
    champion_name: str = ""
    champion_key: str = ""
    icon_url: str = ""
    actor_cell_id: int = -1


class BenchChampion(BaseModel):
    champion_id: int = 0
    champion_name: str = ""
    champion_key: str = ""
    icon_url: str = ""


class TeamCompSummary(BaseModel):
    ad_count: int = 0
    ap_count: int = 0
    pure_ad_count: int = 0
    pure_ap_count: int = 0
    mixed_count: int = 0
    tank_count: int = 0
    engage_count: int = 0
    peel_count: int = 0
    dive_count: int = 0
    assassin_count: int = 0
    poke_count: int = 0
    waveclear_count: int = 0
    enchanter_count: int = 0
    hypercarry_count: int = 0
    hard_cc_count: int = 0
    healing_count: int = 0
    shield_count: int = 0
    splitpush_count: int = 0
    early_count: int = 0
    scaling_count: int = 0
    auto_attacker_count: int = 0
    ap_carry_weight: float = 0.0
    ad_carry_weight: float = 0.0
    melee_count: int = 0
    range_count: int = 0
    comp_archetype: str = ""
    picked_count: int = 0
    needed_damage_type: str = ""
    damage_skew_severity: str = ""  # "" | "moderate" | "critical"
    needs_engage: bool = False
    needs_cc: bool = False
    threat_tags: list[str] = Field(default_factory=list)
    gap_summary: str = "Early draft — balanced composition options open."


class TeamCompScore(BaseModel):
    score: int = 70
    grade: str = "B"
    win_rate_score: int = 70
    matchup_score: int = 70
    synergy_score: int = 70
    structure_score: int = 70
    avg_meta_wr: float = 50.0
    archetype: str = ""
    highlights: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CompScorecard(BaseModel):
    my_team: TeamCompScore
    enemy_team: TeamCompScore
    edge_score: int = 0
    verdict: str = "Even Draft"
    personal_delta: float = 0.0
    personal_champion: str = ""
    personal_note: str = ""
    key_matchup_note: str = ""
    generated_at: float = 0.0


class DraftState(BaseModel):
    source: Literal["lcu", "simulator", "idle"] = "idle"
    lcu_connected: bool = False
    gameflow_phase: str = "None"
    game_mode: GameModeType = "draft"
    queue_id: int = 0
    phase: str = "IDLE"  # IDLE, PLANNING, BAN_PICK, FINALIZATION
    my_side: Literal["blue", "red"] = "blue"
    local_cell_id: int = 0
    local_role: str = "MIDDLE"
    is_my_turn: bool = False
    turn_action_type: Literal["ban", "pick"] | None = None
    turn_action_id: int | None = None
    time_left_ms: int = 0
    my_pick_position: int = 0
    enemies_remaining_to_pick: int = 0
    allies_remaining_to_pick: int = 0
    my_team: list[DraftSlot] = Field(default_factory=list)
    their_team: list[DraftSlot] = Field(default_factory=list)
    my_bans: list[BanEntry] = Field(default_factory=list)
    their_bans: list[BanEntry] = Field(default_factory=list)
    bench_enabled: bool = False
    bench_champions: list[BenchChampion] = Field(default_factory=list)
    rerolls_remaining: int = 0
    team_comp: TeamCompSummary = Field(default_factory=TeamCompSummary)
    enemy_comp: TeamCompSummary = Field(default_factory=TeamCompSummary)
    comp_scorecard: CompScorecard | None = None
    anonymized: bool = True
    draft_fingerprint: str = ""
    scenario_name: str = ""


@dataclass(frozen=True)
class LockfileInfo:
    process_name: str
    pid: int
    port: int
    password: str
    protocol: str = "https"
    lockfile_path: Path | None = None

    @property
    def base_url(self) -> str:
        return f"{self.protocol}://127.0.0.1:{self.port}"

    @property
    def auth_header(self) -> str:
        token = base64.b64encode(f"riot:{self.password}".encode("utf-8")).decode("ascii")
        return f"Basic {token}"


@dataclass(frozen=True)
class LocalSummonerInfo:
    game_name: str
    tag_line: str
    puuid: str = ""
    platform: str = ""
    detected_at: float = 0.0


_REGION_TO_PLATFORM: dict[str, str] = {
    "NA": "na1",
    "NA1": "na1",
    "EUW": "euw1",
    "EUW1": "euw1",
    "EUN": "eun1",
    "EUNE": "eun1",
    "EUN1": "eun1",
    "KR": "kr",
    "KR1": "kr",
    "OC": "oc1",
    "OCE": "oc1",
    "OC1": "oc1",
    "JP": "jp1",
    "JP1": "jp1",
    "BR": "br1",
    "BR1": "br1",
    "LA1": "la1",
    "LAN": "la1",
    "LA2": "la2",
    "LAS": "la2",
    "TR": "tr1",
    "TR1": "tr1",
    "RU": "ru",
    "RU1": "ru",
    "ME": "me1",
    "ME1": "me1",
    "SEA": "sg2",
    "SG": "sg2",
    "SG2": "sg2",
    "PH": "ph2",
    "PH2": "ph2",
    "TH": "th2",
    "TH2": "th2",
    "TW": "tw2",
    "TW2": "tw2",
    "VN": "vn2",
    "VN2": "vn2",
}

_SETTINGS_REGION_RE = re.compile(r'^\s*region\s*:\s*["\']?([A-Za-z0-9_]+)["\']?', re.MULTILINE)


def _infer_platform_from_settings(lockfile_path: str | Path = "", tag_line: str = "") -> str:
    """Infer Riot platform (e.g. 'na1') from LeagueClientSettings.yaml beside the lockfile or tagLine hint."""
    candidates: list[Path] = []
    if lockfile_path:
        candidates.append(Path(lockfile_path).parent / "Config" / "LeagueClientSettings.yaml")
        candidates.append(Path(lockfile_path).parent / "LeagueClientSettings.yaml")
    sys_name = platform.system().lower()
    if sys_name == "windows":
        for drive in ("C", "D", "E", "F", "G"):
            candidates.append(Path(f"{drive}:/Riot Games/League of Legends/Config/LeagueClientSettings.yaml"))
            candidates.append(Path(f"{drive}:/Riot Games/League of Legends/LeagueClientSettings.yaml"))
        if local_app := os.getenv("LOCALAPPDATA"):
            candidates.append(Path(local_app) / "Riot Games/League of Legends/Config/LeagueClientSettings.yaml")
            candidates.append(Path(local_app) / "Riot Games/League of Legends/LeagueClientSettings.yaml")
        installs_meta = Path("C:/ProgramData/Riot Games/RiotClientInstalls.json")
        try:
            if installs_meta.is_file():
                data = json.loads(installs_meta.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(data, dict):
                    for key in ("rc_live", "rc_default", "rc_beta"):
                        val = data.get(key)
                        if isinstance(val, str) and val:
                            lol_dir = Path(val).resolve().parents[1] / "League of Legends"
                            candidates.append(lol_dir / "Config" / "LeagueClientSettings.yaml")
                            candidates.append(lol_dir / "LeagueClientSettings.yaml")
        except Exception:
            pass
    elif sys_name == "darwin":
        for app_root in (
            Path("/Applications/League of Legends.app/Contents/LoL"),
            Path.home() / "Applications/League of Legends.app/Contents/LoL",
        ):
            candidates.append(app_root / "Config" / "LeagueClientSettings.yaml")
            candidates.append(app_root / "LeagueClientSettings.yaml")

    for cfg_path in candidates:
        try:
            if not cfg_path.is_file():
                continue
            text = cfg_path.read_text(encoding="utf-8", errors="ignore")
            for m in _SETTINGS_REGION_RE.finditer(text):
                mapped = _REGION_TO_PLATFORM.get(m.group(1).strip().upper(), "")
                if mapped:
                    return mapped
        except OSError:
            continue

    tag_up = (tag_line or "").strip().upper()
    return _REGION_TO_PLATFORM.get(tag_up, "")


_ROLE_NORMALIZE = {
    "top": "TOP",
    "jungle": "JUNGLE",
    "middle": "MIDDLE",
    "mid": "MIDDLE",
    "bottom": "BOTTOM",
    "adc": "BOTTOM",
    "utility": "UTILITY",
    "support": "UTILITY",
}


def normalize_role(raw: str | None, default: str = "MIDDLE") -> str:
    if not raw:
        return default
    return _ROLE_NORMALIZE.get(raw.strip().lower(), default)


def _parse_lockfile_path(path: Path) -> LockfileInfo | None:
    if not path.is_file():
        return None
    try:
        content = path.read_text(encoding="utf-8", errors="ignore").strip()
        parts = content.split(":")
        if len(parts) >= 5:
            return LockfileInfo(
                process_name=parts[0],
                pid=int(parts[1]),
                port=int(parts[2]),
                password=parts[3],
                protocol=parts[4] or "https",
                lockfile_path=path,
            )
    except (OSError, ValueError):
        return None
    return None


def _discover_from_process_args(sys_name: str) -> LockfileInfo | None:
    """Fallback: read `--app-port` and `--remoting-auth-token` from running LeagueClientUx args.

    Uses standard OS process listing only (zero game memory reading, zero injection).
    """
    try:
        if sys_name == "windows":
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            # Fast native check (~15ms, <2MB RAM) so we NEVER spawn PowerShell when League isn't running!
            check = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq LeagueClientUx.exe", "/NH"],
                capture_output=True,
                text=True,
                timeout=1.5,
                creationflags=creation_flags,
            )
            if "LeagueClientUx.exe" not in (check.stdout or ""):
                return None
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "Get-CimInstance Win32_Process -Filter \"Name='LeagueClientUx.exe'\" "
                    "| Select-Object -First 1 -ExpandProperty CommandLine",
                ],
                capture_output=True,
                text=True,
                timeout=3.5,
                creationflags=creation_flags,
            )
            cmdline = (proc.stdout or "").strip()
        elif sys_name == "darwin":
            proc = subprocess.run(
                ["ps", "-ax", "-o", "args="],
                capture_output=True,
                text=True,
                timeout=2.5,
            )
            cmdline = next(
                (line for line in (proc.stdout or "").splitlines() if "LeagueClientUx" in line and "--app-port=" in line),
                "",
            )
        else:
            return None

        if not cmdline:
            return None

        port_m = re.search(r"--app-port=(\d+)", cmdline)
        token_m = re.search(r"--remoting-auth-token=([^\s\"']+)", cmdline)
        pid_m = re.search(r"--app-pid=(\d+)", cmdline)
        if port_m and token_m:
            return LockfileInfo(
                process_name="LeagueClient",
                pid=int(pid_m.group(1)) if pid_m else 0,
                port=int(port_m.group(1)),
                password=token_m.group(1),
                protocol="https",
            )
    except Exception:
        return None
    return None


_RIOT_INSTALLS_CACHE: tuple[tuple[int, int] | None, tuple[Path, ...]] = (None, ())


def discover_lockfile_candidates(
    custom_path: str = "",
    include_process_fallback: bool = False,
) -> list[LockfileInfo]:
    """Return discovered read-only League Client connection candidates (disk lockfiles; optional process args)."""
    global _RIOT_INSTALLS_CACHE
    candidates: list[Path] = []
    if custom_path:
        candidates.append(Path(custom_path))

    sys_name = platform.system().lower()
    if sys_name == "windows":
        for drive in ("C", "D", "E", "F", "G"):
            candidates.append(Path(f"{drive}:/Riot Games/League of Legends/lockfile"))
        if local_app := os.getenv("LOCALAPPDATA"):
            candidates.append(Path(local_app) / "Riot Games/League of Legends/lockfile")
        installs_meta = Path("C:/ProgramData/Riot Games/RiotClientInstalls.json")
        try:
            st = installs_meta.stat()
            sig = (st.st_mtime_ns, st.st_size)
            if _RIOT_INSTALLS_CACHE[0] == sig:
                candidates.extend(_RIOT_INSTALLS_CACHE[1])
            else:
                data = json.loads(installs_meta.read_text(encoding="utf-8", errors="ignore"))
                extra: list[Path] = []
                for key in ("rc_live", "rc_default", "rc_beta"):
                    val = data.get(key)
                    if isinstance(val, str) and val:
                        extra.append(Path(val).resolve().parents[1] / "League of Legends" / "lockfile")
                _RIOT_INSTALLS_CACHE = (sig, tuple(extra))
                candidates.extend(extra)
        except OSError:
            _RIOT_INSTALLS_CACHE = (None, ())
        except Exception:
            pass
    elif sys_name == "darwin":
        candidates.extend(
            [
                Path("/Applications/League of Legends.app/Contents/LoL/lockfile"),
                Path.home() / "Applications/League of Legends.app/Contents/LoL/lockfile",
            ]
        )
    else:
        candidates.append(Path.home() / "Games/league-of-legends/lockfile")

    found: list[LockfileInfo] = []
    seen_paths: set[str] = set()
    seen_endpoints: set[tuple[int, str]] = set()
    for path in candidates:
        key = str(path).lower()
        if key in seen_paths:
            continue
        seen_paths.add(key)
        parsed = _parse_lockfile_path(path)
        if parsed and (parsed.port, parsed.password) not in seen_endpoints:
            seen_endpoints.add((parsed.port, parsed.password))
            found.append(parsed)

    if include_process_fallback:
        proc_info = _discover_from_process_args(sys_name)
        if proc_info and (proc_info.port, proc_info.password) not in seen_endpoints:
            # Prefer live running process args if a stale lockfile on disk fails to respond
            found.append(proc_info)

    return found


def discover_lockfile(custom_path: str = "") -> LockfileInfo | None:
    """Locate and parse the local League Client `lockfile` on disk (read-only, zero subprocesses)."""
    found = discover_lockfile_candidates(custom_path)
    return found[0] if found else None


_DEFAULT_DISCOVER_LOCKFILE = discover_lockfile
_DEFAULT_DISCOVER_LOCKFILE_CANDIDATES = discover_lockfile_candidates


def _raw_champ_select_signature(
    raw_session: dict[str, Any],
    gf_meta: dict[str, Any],
    manual_role_override: str,
) -> tuple[Any, ...]:
    """Compute a lightweight non-timer signature of a raw LCU ChampSelect session payload."""
    timer = raw_session.get("timer")
    phase = str(timer.get("phase", "") if isinstance(timer, dict) else "")
    bans = raw_session.get("bans")
    bench = raw_session.get("benchChampions")
    my_team = raw_session.get("myTeam")
    their_team = raw_session.get("theirTeam")
    actions = raw_session.get("actions")

    def _slot_sig(team: Any) -> tuple[Any, ...]:
        if not isinstance(team, list):
            return ()
        return tuple(
            (
                int(s.get("cellId", -1) or -1),
                int(s.get("championId", 0) or 0),
                int(s.get("championPickIntent", 0) or 0),
                str(s.get("assignedPosition", "") or ""),
                int(s.get("team", 0) or 0),
            )
            for s in team
            if isinstance(s, dict)
        )

    def _actions_sig(raw_actions: Any) -> tuple[Any, ...]:
        if not isinstance(raw_actions, list):
            return ()
        out: list[Any] = []
        for group in raw_actions:
            if not isinstance(group, list):
                continue
            out.append(
                tuple(
                    (
                        int(a.get("id", -1) or -1),
                        int(a.get("actorCellId", -1) or -1),
                        str(a.get("type", "") or ""),
                        int(a.get("championId", 0) or 0),
                        bool(a.get("completed", False)),
                        bool(a.get("isInProgress", False)),
                    )
                    for a in group
                    if isinstance(a, dict)
                )
            )
        return tuple(out)

    bans_sig = (
        tuple(int(x or 0) for x in (bans.get("myTeamBans") or ())),
        tuple(int(x or 0) for x in (bans.get("theirTeamBans") or ())),
    ) if isinstance(bans, dict) else ((), ())
    bench_sig = tuple(
        int(b.get("championId", 0) or 0) for b in bench if isinstance(b, dict)
    ) if isinstance(bench, list) else ()

    return (
        phase,
        int(raw_session.get("localPlayerCellId", -1) or -1),
        _slot_sig(my_team),
        _slot_sig(their_team),
        _actions_sig(actions),
        bans_sig,
        bench_sig,
        bool(raw_session.get("benchEnabled", False)),
        bool(raw_session.get("hasSimultaneousPicks", False)),
        bool(raw_session.get("hasSimultaneousBans", False)),
        int(gf_meta.get("queue_id", 0) or 0),
        str(gf_meta.get("raw_game_mode", "") or ""),
        str(gf_meta.get("queue_name", "") or ""),
        manual_role_override,
    )


_ORDERED_ROLES = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")


def build_non_draft_state(
    gameflow_phase: str = "Offline",
    lcu_connected: bool = False,
    default_role: str = "MIDDLE",
) -> DraftState:
    """Build an accurate live non-ChampSelect state (Lobby, Matchmaking, InProgress, Offline, etc.)."""
    norm_role = normalize_role(default_role, default="MIDDLE")
    self_idx = _ORDERED_ROLES.index(norm_role) if norm_role in _ORDERED_ROLES else 2

    my_slots: list[DraftSlot] = []
    ally_num = 1
    for i, role in enumerate(_ORDERED_ROLES):
        is_self = i == self_idx
        label = "You" if is_self else f"Ally {ally_num}"
        if not is_self:
            ally_num += 1
        my_slots.append(
            DraftSlot(
                cell_id=i,
                display_label=label,
                is_self=is_self,
                assigned_role=role,
            )
        )

    their_slots = [
        DraftSlot(
            cell_id=5 + i,
            display_label=f"Enemy {i + 1}",
            is_self=False,
            assigned_role=role,
        )
        for i, role in enumerate(_ORDERED_ROLES)
    ]

    fp = hashlib.sha256(
        f"non_draft:{lcu_connected}:{gameflow_phase}:{norm_role}".encode("utf-8")
    ).hexdigest()[:16]

    status_note = (
        f"League Client connected ({gameflow_phase}) — armed and waiting for Champion Select."
        if lcu_connected
        else "Waiting for League of Legends Client to launch."
    )

    return DraftState(
        source="lcu" if lcu_connected else "idle",
        lcu_connected=lcu_connected,
        gameflow_phase=gameflow_phase,
        phase="IDLE",
        my_side="blue",
        local_cell_id=self_idx,
        local_role=norm_role,
        is_my_turn=False,
        turn_action_type=None,
        turn_action_id=None,
        time_left_ms=0,
        my_team=my_slots,
        their_team=their_slots,
        my_bans=[],
        their_bans=[],
        team_comp=TeamCompSummary(gap_summary=status_note),
        enemy_comp=TeamCompSummary(gap_summary="No active draft — opponent picks appear once Champion Select begins."),
        anonymized=True,
        draft_fingerprint=fp,
        scenario_name="",
    )


_RANGED_CHAMPIONS: frozenset[str] = frozenset({
    "ahri", "akshan", "anivia", "annie", "aphelios", "ashe", "aurelion sol", "aurora",
    "azir", "bard", "brand", "caitlyn", "cassiopeia", "corki", "draven", "elise",
    "ezreal", "fiddlesticks", "gnar", "graves", "heimerdinger", "hwei", "ivern", "janna",
    "jayce", "jhin", "jinx", "kai'sa", "kalista", "karma", "karthus", "kayle", "kennen",
    "kindred", "kog'maw", "leblanc", "lillia", "lissandra", "lucian", "lulu", "lux",
    "malzahar", "mel", "milio", "miss fortune", "morgana", "nami", "neeko", "nidalee",
    "orianna", "quinn", "renata glasc", "ryze", "samira", "senna", "seraphine", "sivir",
    "smolder", "sona", "soraka", "swain", "syndra", "taliyah", "teemo", "thresh",
    "tristana", "twitch", "twisted fate", "urgot", "varus", "vayne", "veigar", "vel'koz",
    "vex", "viktor", "vladimir", "xayah", "xerath", "yunara", "yuumi", "zeri", "ziggs",
    "zilean", "zoe", "zyra",
})


def compute_team_comp(
    slots: list[DraftSlot], ddragon: DataDragonService, is_enemy: bool = False
) -> TeamCompSummary:
    ad = ap = pure_ad = pure_ap = mixed = tanks = engage = peel = dive = assassins = poke = 0
    waveclear = enchanters = hypercarries = 0
    hard_cc = healing = shields = splitpush = early = scaling = auto_attackers = 0
    melee_count = range_count = teamfight_count = knockup_count = siege_count = pick_count = global_count = 0
    ap_carry_weight = 0.0
    ad_carry_weight = 0.0
    picked_count = 0
    for slot in slots:
        name = slot.champion_name or slot.intent_champion_name
        if not name:
            continue
        info = ddragon.get_by_name(name)
        if not info:
            continue
        picked_count += 1
        traits = set(info.traits)
        if info.name.lower() in _RANGED_CHAMPIONS:
            range_count += 1
        else:
            melee_count += 1
        if info.damage_type == "AD":
            ad += 1
            pure_ad += 1
            ad_carry_weight += 0.75 if "tank" in traits else 1.0
        elif info.damage_type == "AP":
            ap += 1
            pure_ap += 1
            if "tank" in traits:
                ap_carry_weight += 0.65
            elif "enchanter" in traits and "burst_mage" not in traits:
                ap_carry_weight += 0.45
            else:
                ap_carry_weight += 1.0
        elif info.damage_type == "MIXED":
            # Hybrid/mixed auto-attackers (Jax, Yone, Kai'Sa) provide physical/mixed threat
            ad += 1
            mixed += 1
            ad_carry_weight += 0.55
            ap_carry_weight += 0.55
        if "tank" in traits or "frontline" in traits:
            tanks += 1
        if "engage" in traits:
            engage += 1
        if "peel" in traits or "enchanter" in traits or "anti_dive" in traits:
            peel += 1
        if traits.intersection({"diver", "assassin", "skirmisher"}):
            dive += 1
        if "assassin" in traits:
            assassins += 1
        if "poke" in traits or "siege" in traits or "artillery" in traits:
            poke += 1
        if "waveclear" in traits or "control_mage" in traits or "artillery" in traits:
            waveclear += 1
        if "enchanter" in traits:
            enchanters += 1
        if "hypercarry" in traits or "marksman" in traits:
            hypercarries += 1
        if "hard_cc" in traits:
            hard_cc += 1
        if "healing" in traits:
            healing += 1
        if "shield" in traits:
            shields += 1
        if "splitpush" in traits:
            splitpush += 1
        if "early" in traits or "lane_bully" in traits:
            early += 1
        if "scaling" in traits or "hypercarry" in traits:
            scaling += 1
        if "auto_attacker" in traits:
            auto_attackers += 1
        if "teamfight" in traits:
            teamfight_count += 1
        if "knockup" in traits:
            knockup_count += 1
        if "siege" in traits:
            siege_count += 1
        if "pick" in traits:
            pick_count += 1
        if "global" in traits:
            global_count += 1

    # Display AP count includes pure AP champions (plus 1 if 2+ mixed champions provide meaningful magic damage)
    effective_ap = pure_ap + (1 if mixed >= 2 and pure_ap == 0 else 0)

    threat_tags: list[str] = []
    if picked_count >= 2:
        if pure_ad >= 3 or (ad >= 3 and pure_ap == 0):
            threat_tags.append("Heavy AD")
        elif pure_ap >= 3 or (ap >= 3 and pure_ad == 0):
            threat_tags.append("Heavy AP")
        if tanks >= 2:
            threat_tags.append("Multi-Tank")
        if dive >= 2:
            threat_tags.append("Heavy Dive/Mobility")
        if assassins >= 1 and dive >= 2:
            threat_tags.append("Assassin Threat")
        elif assassins >= 2:
            threat_tags.append("Double Assassin")
        if poke >= 2:
            threat_tags.append("Poke/Siege")
        if healing >= 2:
            threat_tags.append("Heavy Sustain/Healing")
        if shields >= 2:
            threat_tags.append("Heavy Shields")
        if hard_cc >= 3:
            threat_tags.append("Heavy CC/Pick")
        if auto_attackers >= 2:
            threat_tags.append("Heavy AA")
        if splitpush >= 2:
            threat_tags.append("Splitpush Threat")
        if is_enemy and melee_count >= 3:
            threat_tags.append("Heavy Melee")

    comp_archetype = ""
    if picked_count >= 2:
        wombo_sc = (
            engage * 1.4 + teamfight_count * 1.5 + knockup_count * 0.6
            if engage >= 1 and (teamfight_count >= 2 or engage >= 2)
            else 0.0
        )
        # `peel` already includes enchanters (line 583), so avoid adding `enchanters * 1.4` twice.
        protect_sc = (
            hypercarries * 1.5
            + peel * 1.4
            + (0.4 if enchanters >= 1 else 0.0)
            + (1.0 if tanks >= 1 else 0.0)
            if hypercarries >= 1 and (enchanters >= 1 or peel >= 2)
            else 0.0
        )
        poke_sc = poke * 1.8 + siege_count * 1.0 + waveclear * 0.3 if poke >= 2 else 0.0
        # `dive` already includes assassins, so add only a small one-time assassin bonus.
        dive_sc = (
            dive * 1.3 + (0.6 if assassins >= 1 else 0.0) + pick_count * 0.7
            if dive >= 2
            else 0.0
        )
        split_sc = (
            splitpush * 2.0 + global_count * 0.8
            if (splitpush >= 2 or (splitpush >= 1 and global_count >= 1 and picked_count <= 3))
            else 0.0
        )
        best_label, best_score = max(
            (
                ("Teamfight / Wombo", wombo_sc),
                ("Protect Carry", protect_sc),
                ("Poke / Siege", poke_sc),
                ("Pick / Dive", dive_sc),
                ("Splitpush", split_sc),
            ),
            key=lambda kv: kv[1],
        )
        if best_score >= 3.0:
            comp_archetype = best_label
        elif picked_count >= 3:
            comp_archetype = "Balanced"

    needed_dmg = ""
    skew_severity = ""
    gaps: list[str] = []
    if is_enemy:
        if picked_count == 0:
            summary_text = "No enemy picks locked yet — prioritize comfort and high-WR blind picks."
        elif threat_tags:
            summary_text = f"Enemy threats across {picked_count} picks: {', '.join(threat_tags)}."
        else:
            summary_text = f"Enemy showing balanced damage across {picked_count} revealed picks."
    else:
        # Complete 5-champion comp with both AD and AP carries and <=3 of either pure type is already balanced
        complete_balanced = (
            picked_count >= 5
            and ad >= 1
            and effective_ap >= 1
            and pure_ap <= 3
            and pure_ad <= 3
        )
        if picked_count >= 2 and not complete_balanced:
            if pure_ap >= 3:
                if ad == 0 or ap_carry_weight >= 2.5:
                    needed_dmg = "AD"
                    skew_severity = "critical"
                    gaps.append(
                        f"CRITICAL: {pure_ap} AP allies already drafted — MUST add AD physical DPS to stop MR stacking"
                    )
                elif ap_carry_weight >= 2.1:
                    needed_dmg = "AD"
                    skew_severity = "moderate"
                    gaps.append(
                        f"AP-leaning draft ({pure_ap} AP, mixed tank/utility) — favor AD physical DPS"
                    )
            elif pure_ad >= 3:
                if pure_ap == 0 or ad_carry_weight >= 2.5:
                    needed_dmg = "AP"
                    skew_severity = "critical"
                    gaps.append(
                        f"CRITICAL: {pure_ad} AD allies already drafted — MUST add AP magic damage to stop armor stacking"
                    )
                elif ad_carry_weight >= 2.1:
                    needed_dmg = "AP"
                    skew_severity = "moderate"
                    gaps.append(
                        f"AD-leaning draft ({pure_ad} AD) — favor AP magic damage"
                    )
            elif pure_ap >= 2 and ad == 0:
                needed_dmg = "AD"
                skew_severity = "critical" if picked_count >= 3 else "moderate"
                gaps.append("Heavy AP draft (0 AD) — prioritize AD physical damage to prevent enemy MR stacking")
            elif ad >= 2 and pure_ap == 0:
                needed_dmg = "AP"
                skew_severity = "critical" if picked_count >= 3 else "moderate"
                gaps.append("Heavy AD draft (0 AP) — prioritize AP magic damage to prevent enemy armor stacking")
        needs_engage = picked_count >= 2 and engage == 0
        needs_cc = picked_count >= 2 and hard_cc == 0
        if needs_engage:
            gaps.append("No primary engage tool yet")
        if needs_cc:
            gaps.append("No reliable hard CC/lockdown yet")
        if picked_count >= 2 and tanks == 0:
            gaps.append("Squishy frontline — consider tank/bruiser or strong disengage")
        if picked_count >= 3 and waveclear == 0:
            gaps.append("Low waveclear — vulnerable to enemy siege")
        if picked_count >= 3 and scaling >= 3 and early == 0:
            gaps.append("3+ late-scaling allies — vulnerable early; avoid another weak-early pick")
        elif picked_count >= 3 and early >= 3 and scaling == 0:
            gaps.append("All-early snowball comp — consider scaling insurance or teamfight reliability")
        summary_text = "; ".join(gaps) + "." if gaps else "Balanced damage profile and draft flexibility."

    return TeamCompSummary(
        ad_count=ad,
        ap_count=effective_ap,
        pure_ad_count=pure_ad,
        pure_ap_count=pure_ap,
        mixed_count=mixed,
        tank_count=tanks,
        engage_count=engage,
        peel_count=peel,
        dive_count=dive,
        assassin_count=assassins,
        poke_count=poke,
        waveclear_count=waveclear,
        enchanter_count=enchanters,
        hypercarry_count=hypercarries,
        hard_cc_count=hard_cc,
        healing_count=healing,
        shield_count=shields,
        splitpush_count=splitpush,
        early_count=early,
        scaling_count=scaling,
        auto_attacker_count=auto_attackers,
        ap_carry_weight=round(ap_carry_weight, 2),
        ad_carry_weight=round(ad_carry_weight, 2),
        melee_count=melee_count,
        range_count=range_count,
        comp_archetype=comp_archetype,
        picked_count=picked_count,
        needed_damage_type=needed_dmg,
        damage_skew_severity=skew_severity,
        needs_engage=(picked_count >= 2 and engage == 0) if not is_enemy else False,
        needs_cc=(picked_count >= 2 and hard_cc == 0) if not is_enemy else False,
        threat_tags=threat_tags,
        gap_summary=summary_text,
    )


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or isinstance(val, bool):
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def champion_role_affinity(
    champion_name: str,
    target_role: str,
    ddragon: DataDragonService,
    opgg_pr: dict[str, dict[str, float]] | None = None,
) -> tuple[float, float]:
    """Return `(affinity_0_to_1, raw_pick_rate)` for how strongly `champion_name` belongs to `target_role`.

    Blends live OP.GG multi-role pick-rate share (72%) with Riot Data Dragon role metadata (28%),
    falling back cleanly to Data Dragon priors when OP.GG multi-role stats are unavailable.
    """
    if not champion_name:
        return (0.0, 0.0)
    low = champion_name.strip().lower()
    role_u = target_role.upper()

    pr_map = (opgg_pr or {}).get(low, {})
    total_pr = sum(pr_map.values())
    raw_pr = float(pr_map.get(role_u, 0.0))

    info = ddragon.get_by_name(champion_name)
    info_roles = info.roles if info else ()
    dd_score = 0.0
    if role_u in info_roles:
        idx = info_roles.index(role_u)
        dd_score = 1.0 if idx == 0 else (0.62 if idx == 1 else 0.42)

    if total_pr > 0.0:
        opgg_share = raw_pr / total_pr
        if info_roles:
            return (0.72 * opgg_share + 0.28 * dd_score, raw_pr)
        return (opgg_share, raw_pr)
    return (dd_score, 0.0)


def infer_team_role_assignments(
    slots: list[DraftSlot],
    ddragon: DataDragonService,
    all_roles_meta: dict[str, list[Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Solve optimal joint 1-to-1 role assignments across ALL team slots using picks, hovers, AND bans.

    Crucial for live LCU Ranked Champ Select where enemy `assignedPosition` is blank:
    - Each enemy player's ban (`banned_champion_name`) provides a strong prior for their role
      (e.g., an enemy banning Darius is likely TOP; banning Caitlyn is likely BOT).
    - Solving all 5 slots jointly resolves flex picks (Ziggs/Lux/Aurora/Gragas/Pantheon) BOTH from
      that player's own ban AND by elimination against other enemies' bans and locked picks.
    - Pure picked champions never get overridden by an off-role comfort ban (e.g., Jinx banning Darius
      still resolves to BOTTOM).
    """
    if not slots:
        return {}

    active_slots = slots[: len(_ORDERED_ROLES)]
    k = len(active_slots)

    needed_lows: set[str] = set()
    for s in active_slots:
        for nm in (s.champion_name, s.intent_champion_name, s.banned_champion_name):
            if nm:
                needed_lows.add(nm.strip().lower())

    opgg_pr: dict[str, dict[str, float]] = {}
    if all_roles_meta and needed_lows:
        for role_name, stats in all_roles_meta.items():
            r_u = role_name.upper()
            if r_u not in _ORDERED_ROLES:
                continue
            for entry in stats:
                if isinstance(entry, dict):
                    cname = str(entry.get("champion_name", "") or "")
                    pr = float(entry.get("pick_rate", 0.0) or 0.0)
                else:
                    cname = str(getattr(entry, "champion_name", "") or "")
                    pr = float(getattr(entry, "pick_rate", 0.0) or 0.0)
                low = cname.strip().lower()
                if low in needed_lows and pr > 0.0:
                    opgg_pr.setdefault(low, {})[r_u] = pr

    score_matrix: list[list[float]] = []
    meta_matrix: list[list[tuple[float, float, str]]] = []
    for s in active_slots:
        explicit_role = (s.assigned_role or "").upper()
        if explicit_role not in _ORDERED_ROLES:
            explicit_role = ""
        picked_champ = s.champion_name or s.intent_champion_name
        banned_champ = s.banned_champion_name

        row_scores: list[float] = []
        row_meta: list[tuple[float, float, str]] = []
        for target_role in _ORDERED_ROLES:
            sc = 0.0
            if explicit_role:
                sc += 50.0 if explicit_role == target_role else -25.0

            pick_aff = 0.0
            if picked_champ:
                pick_aff, pick_pr = champion_role_affinity(picked_champ, target_role, ddragon, opgg_pr)
                if pick_aff > 0.0:
                    sc += 26.0 * pick_aff + min(pick_pr, 20.0) * 0.15
                else:
                    sc -= 16.0

            ban_aff = 0.0
            if banned_champ:
                ban_aff, ban_pr = champion_role_affinity(banned_champ, target_role, ddragon, opgg_pr)
                if ban_aff > 0.0:
                    sc += 9.5 * ban_aff + min(ban_pr, 15.0) * 0.05
                    if picked_champ and pick_aff >= 0.12 and ban_aff >= 0.55:
                        sc += 3.0

            row_scores.append(sc)
            row_meta.append((pick_aff, ban_aff, explicit_role))
        score_matrix.append(row_scores)
        meta_matrix.append(row_meta)

    best_perm: tuple[int, ...] | None = None
    best_total = float("-inf")
    for perm in itertools.permutations(range(len(_ORDERED_ROLES)), k):
        total = 0.0
        for i in range(k):
            total += score_matrix[i][perm[i]]
        if total > best_total:
            best_total = total
            best_perm = perm

    if not best_perm:
        return {}

    # Identify confident slots first (explicit role, picked/hovered champ, or matching role ban)
    confident_indices: set[int] = set()
    for i in range(k):
        r_idx = best_perm[i]
        s = active_slots[i]
        picked_champ = s.champion_name or s.intent_champion_name
        pick_aff, ban_aff, explicit_role = meta_matrix[i][r_idx]
        if explicit_role or picked_champ or (s.banned_champion_name and ban_aff >= 0.25):
            confident_indices.add(i)

    # Process of elimination: if 4 of 5 slots are already confident, the 5th remaining role is determined!
    can_eliminate_last = k == len(_ORDERED_ROLES) and len(confident_indices) == k - 1

    assignments: dict[str, dict[str, Any]] = {}
    for i in range(k):
        r_idx = best_perm[i]
        role = _ORDERED_ROLES[r_idx]
        s = active_slots[i]
        picked_champ = s.champion_name or s.intent_champion_name
        banned_champ = s.banned_champion_name
        pick_aff, ban_aff, explicit_role = meta_matrix[i][r_idx]

        if i not in confident_indices and not can_eliminate_last:
            continue

        if explicit_role == role:
            source = "assigned"
            reason = f"Assigned {role}"
        elif picked_champ:
            if banned_champ and ban_aff >= 0.35:
                source = "inferred_pick_and_ban"
                reason = f"Inferred {role} from {picked_champ} pick + {banned_champ} ban"
            else:
                source = "inferred_pick"
                reason = f"Inferred {role} from {picked_champ} pick"
        elif banned_champ and ban_aff >= 0.25:
            source = "inferred_from_ban"
            reason = f"Inferred {role} from {banned_champ} ban"
        else:
            source = "inferred_by_elimination"
            reason = f"Inferred {role} by elimination (other 4 roles accounted for)"

        assignments[role] = {
            "cell_id": s.cell_id,
            "display_label": s.display_label,
            "champion": picked_champ,
            "banned_champion": banned_champ,
            "ban_role_affinity": round(ban_aff, 3),
            "role": role,
            "status": "locked" if s.champion_name else ("hovered" if s.intent_champion_name else "unpicked"),
            "source": source,
            "reason": reason,
        }

    return assignments


def parse_champ_select_session(
    raw_session: dict[str, Any],
    ddragon: DataDragonService,
    default_role: str = "MIDDLE",
    source: Literal["lcu", "simulator"] = "lcu",
    scenario_name: str = "",
    queue_id: int = 0,
    raw_game_mode: str = "",
    queue_name: str = "",
) -> DraftState:
    """Anonymize and convert a raw LCU champ-select session into a typed DraftState."""
    clean = anonymize_champ_select_session(raw_session or {})
    local_cell_id = _safe_int(clean.get("localPlayerCellId"), 0)

    eff_queue_id = queue_id or _safe_int(clean.get("queueId"), 0)
    eff_raw_mode = raw_game_mode or str(clean.get("gameMode", "") or "")
    bench_ids: list[int] = [
        _safe_int(x, 0) for x in (clean.get("benchChampions") or []) if _safe_int(x, 0) > 0
    ]
    bench_enabled = bool(clean.get("benchEnabled", False)) or bool(bench_ids)
    rerolls_remaining = _safe_int(clean.get("rerollsRemaining"), 0)
    game_mode = normalize_game_mode(
        raw_game_mode=eff_raw_mode,
        queue_id=eff_queue_id,
        bench_enabled=bench_enabled,
        queue_name=queue_name,
    )
    is_aram_mode = game_mode in {"aram", "aram_mayhem"}

    # Flatten action groups to inspect active turns, bans/picks, per-cell bans, and live pick-order sequence
    active_by_cell: dict[int, tuple[str, int]] = {}
    ban_by_cell: dict[int, int] = {}
    my_ban_actor_by_cid: dict[int, int] = {}
    their_ban_actor_by_cid: dict[int, int] = {}
    pick_order_rank: dict[int, tuple[int, int]] = {}
    pick_order_signature: list[tuple[int, int, str, bool, bool, int]] = []
    my_turn = False
    turn_type: Literal["ban", "pick"] | None = None
    turn_action_id: int | None = None

    completed_my_bans: list[int] = []
    completed_their_bans: list[int] = []
    my_team_raw = [m for m in (clean.get("myTeam") or []) if isinstance(m, dict)]
    their_team_raw = [m for m in (clean.get("theirTeam") or []) if isinstance(m, dict)]
    my_team_cells = {_safe_int(m.get("cellId"), -1) for m in my_team_raw}

    for group_idx, group in enumerate(clean.get("actions") or []):
        if not isinstance(group, list):
            continue
        for action_idx, action in enumerate(group):
            if not isinstance(action, dict):
                continue
            actor = _safe_int(action.get("actorCellId"), -1)
            atype = str(action.get("type", "") or "").lower()
            completed = bool(action.get("completed", False))
            in_progress = bool(action.get("isInProgress", False))
            cid = _safe_int(action.get("championId"), 0)
            aid = _safe_int(action.get("id"), 0)

            if atype == "pick" and actor >= 0 and actor not in pick_order_rank:
                pick_order_rank[actor] = (group_idx, action_idx)

            if atype in {"ban", "pick"}:
                pick_order_signature.append((group_idx, actor, atype, completed, in_progress, cid))

            if in_progress and not completed and atype in {"ban", "pick"}:
                active_by_cell[actor] = (atype, aid)
                if actor == local_cell_id:
                    my_turn = True
                    turn_type = atype  # type: ignore[assignment]
                    turn_action_id = aid

            if completed and atype == "ban" and cid > 0:
                if actor >= 0:
                    ban_by_cell[actor] = cid
                if actor in my_team_cells:
                    completed_my_bans.append(cid)
                    if actor >= 0:
                        my_ban_actor_by_cid.setdefault(cid, actor)
                else:
                    completed_their_bans.append(cid)
                    if actor >= 0:
                        their_ban_actor_by_cid.setdefault(cid, actor)

    # Also read top-level `bans` field if populated
    bans_obj = clean.get("bans") if isinstance(clean.get("bans"), dict) else {}
    my_ban_ids = [
        _safe_int(x, 0) for x in (bans_obj.get("myTeamBans") or []) if _safe_int(x, 0) > 0
    ] or completed_my_bans
    their_ban_ids = [
        _safe_int(x, 0) for x in (bans_obj.get("theirTeamBans") or []) if _safe_int(x, 0) > 0
    ] or completed_their_bans

    def _to_ban(cid: int, actor_lookup: dict[int, int]) -> BanEntry:
        info = ddragon.get_by_id(cid)
        return BanEntry(
            champion_id=cid,
            champion_name=info.name if info else f"Champion {cid}",
            champion_key=info.key if info else str(cid),
            icon_url=info.icon_url if info else "",
            actor_cell_id=actor_lookup.get(cid, -1),
        )

    def _to_bench(cid: int) -> BenchChampion:
        info = ddragon.get_by_id(cid)
        return BenchChampion(
            champion_id=cid,
            champion_name=info.name if info else f"Champion {cid}",
            champion_key=info.key if info else str(cid),
            icon_url=info.icon_url if info else "",
        )

    local_role = "ARAM" if is_aram_mode else default_role

    def _to_slots(members: list[dict[str, Any]]) -> list[DraftSlot]:
        nonlocal local_role
        slots: list[DraftSlot] = []
        for idx_m, m in enumerate(members):
            cid = _safe_int(m.get("championId"), 0)
            intent_id = _safe_int(m.get("championPickIntent"), 0)
            cell_id = _safe_int(m.get("cellId"), 0)
            role = "ARAM" if is_aram_mode else normalize_role(m.get("assignedPosition"), default="")
            is_self = bool(m.get("isSelf", False))
            if is_self and role and not is_aram_mode:
                local_role = role

            champ = ddragon.get_by_id(cid) if cid > 0 else None
            intent = ddragon.get_by_id(intent_id) if intent_id > 0 else None
            ban_cid = ban_by_cell.get(cell_id, 0)
            ban_champ = ddragon.get_by_id(ban_cid) if ban_cid > 0 else None
            acting = active_by_cell.get(cell_id)

            slots.append(
                DraftSlot(
                    cell_id=cell_id,
                    display_label=str(m.get("displayLabel", "Player")),
                    is_self=is_self,
                    assigned_role=role,
                    champion_id=cid,
                    champion_name=champ.name if champ else "",
                    champion_key=champ.key if champ else "",
                    icon_url=champ.icon_url if champ else (intent.icon_url if intent else ""),
                    intent_champion_id=intent_id,
                    intent_champion_name=intent.name if intent else "",
                    banned_champion_id=ban_cid,
                    banned_champion_name=ban_champ.name if ban_champ else "",
                    is_acting_now=(is_self and is_aram_mode) or (acting is not None),
                    action_type="pick" if (is_self and is_aram_mode) else (acting[0] if acting else ""),
                    locked_in=cid > 0 and (acting is None or acting[0] != "pick"),
                )
            )
        # Keep slots aligned with live pick order so pick-order swaps immediately reflect on the board
        if pick_order_rank and any(s.cell_id in pick_order_rank for s in slots):
            slots.sort(key=lambda s: pick_order_rank.get(s.cell_id, (999, s.cell_id)))
        return slots

    my_slots = _to_slots(my_team_raw)
    their_slots = _to_slots(their_team_raw)
    bench_entries = [_to_bench(cid) for cid in dict.fromkeys(bench_ids)]

    # Populate baseline ban+pick inferred roles on enemy slots immediately when Riot hides assignedPosition
    if not is_aram_mode and any(not s.assigned_role for s in their_slots):
        inferred_enemy = infer_team_role_assignments(their_slots, ddragon)
        by_cell_inf = {v["cell_id"]: v for v in inferred_enemy.values()}
        for slot in their_slots:
            if not slot.assigned_role and slot.cell_id in by_cell_inf:
                slot.inferred_role = by_cell_inf[slot.cell_id]["role"]
                slot.inferred_role_reason = by_cell_inf[slot.cell_id]["reason"]

    raw_timer = clean.get("timer")
    timer = raw_timer if isinstance(raw_timer, dict) else {}
    phase = str(timer.get("phase", "FINALIZATION" if is_aram_mode else "BAN_PICK") or "BAN_PICK")
    phase_upper = phase.upper()
    time_left = _safe_int(
        timer.get("adjustedTimeLeftInPhase")
        if timer.get("adjustedTimeLeftInPhase") is not None
        else timer.get("timeLeftInPhase"),
        0,
    )
    my_side: Literal["blue", "red"] = "blue" if local_cell_id < 5 else "red"

    # Strict turn guard:
    # - In Draft Pick, ONLY an active ban or pick action during BAN_PICK is your turn (never PLANNING/FINALIZATION/GAME_STARTING).
    # - In ARAM & ARAM: Mayhem there are no turn-by-turn actions; you can swap freely from the bench until GAME_STARTING.
    if is_aram_mode:
        if phase_upper == "GAME_STARTING":
            my_turn = False
            turn_type = None
            turn_action_id = None
        else:
            my_turn = True
            turn_type = "pick"
    elif phase_upper in {"PLANNING", "FINALIZATION", "GAME_STARTING"}:
        my_turn = False
        turn_type = None
        turn_action_id = None

    comp = compute_team_comp(my_slots, ddragon, is_enemy=False)
    enemy_comp = compute_team_comp(their_slots, ddragon, is_enemy=True)
    if is_aram_mode and enemy_comp.picked_count == 0:
        enemy_comp.gap_summary = (
            "Enemy picks stay hidden until Loading Screen in ARAM — optimize 5v5 Howling Abyss comp & bench swaps."
            if game_mode == "aram"
            else "Enemy picks stay hidden until Loading Screen in ARAM: Mayhem — optimize 5v5 comp + Augment synergy."
        )

    my_pick_position = 0
    if not is_aram_mode and local_cell_id in pick_order_rank:
        ordered_pick_cells = [
            cid for cid, _ in sorted(pick_order_rank.items(), key=lambda kv: kv[1])
        ]
        my_pick_position = ordered_pick_cells.index(local_cell_id) + 1
    enemies_remaining_to_pick = 0 if is_aram_mode else sum(
        1 for s in their_slots if not s.champion_name
    )
    allies_remaining_to_pick = 0 if is_aram_mode else sum(
        1 for s in my_slots if not s.is_self and not s.champion_name
    )

    fingerprint_raw = json.dumps(
        {
            "game_mode": game_mode,
            "queue_id": eff_queue_id,
            "phase": phase,
            "local_cell_id": local_cell_id,
            "local_role": local_role,
            "my_turn": my_turn,
            "turn_type": turn_type,
            "turn_action_id": turn_action_id,
            "my_slots": [
                (
                    s.cell_id,
                    s.is_self,
                    s.assigned_role,
                    s.champion_id,
                    s.intent_champion_name,
                    s.banned_champion_id,
                    s.is_acting_now,
                    s.action_type,
                    s.locked_in,
                )
                for s in my_slots
            ],
            "their_slots": [
                (
                    s.cell_id,
                    s.assigned_role,
                    s.inferred_role,
                    s.champion_id,
                    s.intent_champion_name,
                    s.banned_champion_id,
                    s.is_acting_now,
                    s.action_type,
                    s.locked_in,
                )
                for s in their_slots
            ],
            "my_bans": my_ban_ids,
            "their_bans": their_ban_ids,
            "bench": [b.champion_id for b in bench_entries],
            "pick_order": pick_order_signature,
        },
        sort_keys=True,
    )
    fp = hashlib.sha256(fingerprint_raw.encode("utf-8")).hexdigest()[:16]

    return DraftState(
        source=source,
        lcu_connected=(source == "lcu"),
        gameflow_phase="ChampSelect",
        game_mode=game_mode,
        queue_id=eff_queue_id,
        phase=phase,
        my_side=my_side,
        local_cell_id=local_cell_id,
        local_role=local_role,
        is_my_turn=my_turn,
        turn_action_type=turn_type,
        turn_action_id=turn_action_id,
        time_left_ms=time_left,
        my_pick_position=my_pick_position,
        enemies_remaining_to_pick=enemies_remaining_to_pick,
        allies_remaining_to_pick=allies_remaining_to_pick,
        my_team=my_slots,
        their_team=their_slots,
        my_bans=[_to_ban(cid, my_ban_actor_by_cid) for cid in my_ban_ids],
        their_bans=[_to_ban(cid, their_ban_actor_by_cid) for cid in their_ban_ids],
        bench_enabled=bench_enabled or is_aram_mode,
        bench_champions=bench_entries,
        rerolls_remaining=rerolls_remaining,
        team_comp=comp,
        enemy_comp=enemy_comp,
        anonymized=True,
        draft_fingerprint=fp,
        scenario_name=scenario_name,
    )


def _compute_auto_push_turn_key(
    state: DraftState,
    known_ally_intents: dict[int, int] | None = None,
) -> str:
    """Build a stable auto-push trigger key that fires ONLY when it is actually your turn,
    while avoiding mid-turn LLM cancellations during simultaneous bans or hover-to-lock picks.
    """
    if not state.is_my_turn or state.turn_action_type not in {"ban", "pick"}:
        return ""
    if state.game_mode in {"aram", "aram_mayhem"}:
        payload = {
            "game_mode": state.game_mode,
            "local_cell_id": state.local_cell_id,
            "my_team": sorted((s.cell_id, s.champion_id) for s in state.my_team if s.champion_id > 0),
            "bench": sorted(b.champion_id for b in state.bench_champions if b.champion_id > 0),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    # During simultaneous Ban phase, teammates' bans must NOT repeatedly cancel & restart your in-flight ban LLM!
    # Any newly banned champion is filtered cleanly in 0ms when the AI answer returns.
    if state.turn_action_type == "ban":
        ban_payload = {
            "turn_type": "ban",
            "turn_action_id": state.turn_action_id,
            "local_cell_id": state.local_cell_id,
            "local_role": state.local_role,
        }
        return hashlib.sha256(json.dumps(ban_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    # During Pick phase: if an ally locks the exact champion they were ALREADY hovering when your turn began,
    # our in-flight LLM already saw that ally champion — don't cancel it! Unexpected ally locks & enemy locks still refresh.
    if known_ally_intents is not None:
        my_locked_key = [
            (s.cell_id, s.champion_id)
            for s in state.my_team
            if not s.is_self
            and s.locked_in
            and s.champion_id > 0
            and known_ally_intents.get(s.cell_id) != s.champion_id
        ]
    else:
        my_locked_key = [
            (s.cell_id, s.champion_id)
            for s in state.my_team
            if not s.is_self and s.locked_in and s.champion_id > 0
        ]

    payload = {
        "turn_type": state.turn_action_type,
        "turn_action_id": state.turn_action_id,
        "local_cell_id": state.local_cell_id,
        "local_role": state.local_role,
        "my_locked": my_locked_key,
        "their_locked": [(s.cell_id, s.champion_id) for s in state.their_team if s.locked_in],
        "my_bans": [b.champion_id for b in state.my_bans],
        "their_bans": [b.champion_id for b in state.their_bans],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


class ReadOnlyLcuClient:
    """Read-only HTTP client for local League Client API guarded by Riot compliance checks.

    Reuses a persistent keep-alive HTTP/TLS client so Champ Select polls complete in <10ms.
    """

    def __init__(self, lockfile: LockfileInfo) -> None:
        self.lockfile = lockfile
        # League Client uses a local self-signed TLS certificate on 127.0.0.1
        self._http = httpx.AsyncClient(
            verify=False,
            timeout=2.5,
            headers={"Authorization": self.lockfile.auth_header},
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2, keepalive_expiry=30.0),
        )

    async def get(self, path: str) -> Any:
        assert_lcu_request_compliant("GET", path)
        resp = await self._http.get(f"{self.lockfile.base_url}{path}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()

    async def aclose(self) -> None:
        try:
            await self._http.aclose()
        except Exception:
            pass


DraftUpdateCallback = Callable[[DraftState, bool], Awaitable[None]]


class LcuWatcher:
    """Background task polling the local League Client read-only endpoints with adaptive CPU-friendly speed."""

    CHAMP_SELECT_POLL_SECONDS = 0.35
    READY_CHECK_POLL_SECONDS = 0.85
    LOBBY_POLL_SECONDS = 2.5
    IN_GAME_POLL_SECONDS = 6.0
    OFFLINE_MAX_POLL_SECONDS = 6.0
    PROCESS_SCAN_COOLDOWN_SECONDS = 30.0

    def __init__(
        self,
        ddragon: DataDragonService,
        on_draft_update: DraftUpdateCallback,
        lockfile_path: str = "",
        poll_interval: float = 1.5,
        default_role: str = "MIDDLE",
    ) -> None:
        self.ddragon = ddragon
        self.on_draft_update = on_draft_update
        self.lockfile_path = lockfile_path
        self.poll_interval = poll_interval
        self.default_role = default_role
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._active_client: ReadOnlyLcuClient | None = None
        self._last_fingerprint = ""
        self._last_turn_key = ""
        self._turn_initial_ally_intents: dict[int, int] = {}
        self._gameflow_meta: dict[str, Any] | None = None
        self._last_process_scan_at: float = 0.0
        self._offline_streak: int = 0
        self._manual_role_override: str = ""
        self._override_base_lcu_role: str = ""
        self._last_raw_lcu_role: str = ""
        self._last_raw_cs_sig: tuple[Any, ...] | None = None
        self.connected = False
        self.gameflow_phase: str = "Offline"
        self.local_summoner: LocalSummonerInfo | None = None
        self.latest_live_state: DraftState = build_non_draft_state(
            gameflow_phase="Offline",
            lcu_connected=False,
            default_role=default_role,
        )

    def set_manual_role_override(self, role: str, base_lcu_role: str = "") -> None:
        norm = normalize_role(role, default="")
        if norm in _ORDERED_ROLES:
            if not self._manual_role_override:
                base = self._last_raw_lcu_role or normalize_role(base_lcu_role, default="")
                self._override_base_lcu_role = base
            self._manual_role_override = norm
            self._last_raw_cs_sig = None

    def clear_manual_role_override(self) -> None:
        self._manual_role_override = ""
        self._override_base_lcu_role = ""
        self._last_raw_cs_sig = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="draftsage-lcu-watcher")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        await self._reset_active_client()

    async def _reset_active_client(self) -> None:
        self._gameflow_meta = None
        self._last_raw_cs_sig = None
        self.local_summoner = None
        if self._active_client is not None:
            client = self._active_client
            self._active_client = None
            await client.aclose()

    async def _fetch_local_summoner(self, client: ReadOnlyLcuClient) -> None:
        """One-shot read-only fetch of the local player's Riot ID on initial LCU connect."""
        try:
            data = await client.get("/lol-summoner/v1/current-summoner")
            if not isinstance(data, dict):
                return
            game_name = str(data.get("gameName") or data.get("displayName") or "").strip()
            tag_line = str(data.get("tagLine") or "").strip()
            puuid = str(data.get("puuid") or "").strip()
            if not game_name:
                return
            discovered_path = (
                client.lockfile.lockfile_path
                if client.lockfile.lockfile_path is not None
                else self.lockfile_path
            )
            plat = _infer_platform_from_settings(discovered_path, tag_line=tag_line)
            self.local_summoner = LocalSummonerInfo(
                game_name=game_name,
                tag_line=tag_line,
                puuid=puuid,
                platform=plat,
                detected_at=time.time(),
            )
        except Exception as exc:
            logger.debug("Optional LCU current-summoner lookup skipped: %s", exc)

    def _next_poll_delay(self) -> float:
        """Adaptive polling: ultra-responsive (350ms) in Champ Select, near-0% CPU in-game & idle."""
        if not self.connected:
            # Smooth backoff from 3.0s -> 6.0s when League Client is closed
            return min(
                self.OFFLINE_MAX_POLL_SECONDS,
                max(self.poll_interval, 3.0) + min(self._offline_streak, 4) * 0.75,
            )
        if self.gameflow_phase == "ChampSelect":
            return min(self.poll_interval, self.CHAMP_SELECT_POLL_SECONDS)
        if self.gameflow_phase in {"ReadyCheck", "Matchmaking"}:
            return min(self.poll_interval, self.READY_CHECK_POLL_SECONDS)
        if self.gameflow_phase in {"InProgress", "Reconnect", "PreEndOfGame"}:
            # Player is actively in a League match — back off to 6s for zero FPS/CPU impact
            return max(self.poll_interval, self.IN_GAME_POLL_SECONDS)
        return max(self.poll_interval, self.LOBBY_POLL_SECONDS)

    async def _connect_and_get_phase(self) -> tuple[ReadOnlyLcuClient | None, Any]:
        """Reuse the live LCU keep-alive connection when healthy; rediscover cheaply on failure."""
        if self._active_client is not None:
            try:
                raw_phase = await self._active_client.get("/lol-gameflow/v1/gameflow-phase")
                self._offline_streak = 0
                return self._active_client, raw_phase
            except Exception:
                await self._reset_active_client()

        tried: set[tuple[int, str]] = set()

        # Single disk scan when neither helper is monkeypatched (cuts offline disk stat() calls in half)
        if (
            discover_lockfile is _DEFAULT_DISCOVER_LOCKFILE
            and discover_lockfile_candidates is _DEFAULT_DISCOVER_LOCKFILE_CANDIDATES
        ):
            disk_candidates = await asyncio.to_thread(discover_lockfile_candidates, self.lockfile_path)
            for lockfile in disk_candidates:
                key = (lockfile.port, lockfile.password)
                if key in tried:
                    continue
                tried.add(key)
                trial = ReadOnlyLcuClient(lockfile)
                try:
                    raw_phase = await trial.get("/lol-gameflow/v1/gameflow-phase")
                    self._active_client = trial
                    self._offline_streak = 0
                    await self._fetch_local_summoner(trial)
                    return trial, raw_phase
                except Exception:
                    await trial.aclose()
        else:
            # Preserve test/override compatibility when discover_lockfile is patched
            primary = await asyncio.to_thread(discover_lockfile, self.lockfile_path)
            if primary is not None:
                tried.add((primary.port, primary.password))
                trial = ReadOnlyLcuClient(primary)
                try:
                    raw_phase = await trial.get("/lol-gameflow/v1/gameflow-phase")
                    self._active_client = trial
                    self._offline_streak = 0
                    await self._fetch_local_summoner(trial)
                    return trial, raw_phase
                except Exception:
                    await trial.aclose()

            disk_candidates = await asyncio.to_thread(discover_lockfile_candidates, self.lockfile_path)
            for lockfile in disk_candidates:
                key = (lockfile.port, lockfile.password)
                if key in tried:
                    continue
                tried.add(key)
                trial = ReadOnlyLcuClient(lockfile)
                try:
                    raw_phase = await trial.get("/lol-gameflow/v1/gameflow-phase")
                    self._active_client = trial
                    self._offline_streak = 0
                    await self._fetch_local_summoner(trial)
                    return trial, raw_phase
                except Exception:
                    await trial.aclose()

        # Throttled process-args fallback (max once every 30s) so idle Windows never spawns shells repeatedly
        now = time.monotonic()
        if now - self._last_process_scan_at >= self.PROCESS_SCAN_COOLDOWN_SECONDS:
            self._last_process_scan_at = now
            proc_info = await asyncio.to_thread(
                _discover_from_process_args, platform.system().lower()
            )
            if proc_info is not None and (proc_info.port, proc_info.password) not in tried:
                trial = ReadOnlyLcuClient(proc_info)
                try:
                    raw_phase = await trial.get("/lol-gameflow/v1/gameflow-phase")
                    self._active_client = trial
                    self._offline_streak = 0
                    await self._fetch_local_summoner(trial)
                    return trial, raw_phase
                except Exception:
                    await trial.aclose()

        self._offline_streak = min(self._offline_streak + 1, 10)
        return None, None

    async def poll_once(self, emit: bool = True, force_emit: bool = False) -> DraftState:
        """Perform one read-only poll of the local League Client gameflow & Champ Select."""
        try:
            active_client, raw_phase = await self._connect_and_get_phase()

            if not active_client:
                self.connected = False
                self.gameflow_phase = "Offline"
                self.local_summoner = None
                self._last_turn_key = ""
                self._turn_initial_ally_intents = {}
                self._gameflow_meta = None
                self.clear_manual_role_override()
                self._last_raw_lcu_role = ""
                state = build_non_draft_state(
                    gameflow_phase="Offline",
                    lcu_connected=False,
                    default_role=self.default_role,
                )
                self.latest_live_state = state
                if emit and (force_emit or state.draft_fingerprint != self._last_fingerprint):
                    self._last_fingerprint = state.draft_fingerprint
                    await self.on_draft_update(state, False)
                return state

            phase_str = str(raw_phase or "None").strip().strip('"')
            self.connected = True
            self.gameflow_phase = phase_str

            if phase_str == "ChampSelect":
                if self._gameflow_meta is None:
                    try:
                        raw_gf = await active_client.get("/lol-gameflow/v1/session")
                        self._gameflow_meta = extract_gameflow_queue_metadata(raw_gf)
                    except Exception:
                        self._gameflow_meta = {"queue_id": 0, "raw_game_mode": "", "queue_name": "", "map_id": 0}

                raw_session = await active_client.get("/lol-champ-select/v1/session")
                if isinstance(raw_session, dict):
                    gf_meta = self._gameflow_meta or {}
                    raw_sig = _raw_champ_select_signature(
                        raw_session, gf_meta, self._manual_role_override
                    )
                    if (
                        not force_emit
                        and self._last_raw_cs_sig is not None
                        and raw_sig == self._last_raw_cs_sig
                        and self.latest_live_state.source == "lcu"
                        and (
                            not emit
                            or (
                                self._last_fingerprint == self.latest_live_state.draft_fingerprint
                                and (not self.latest_live_state.is_my_turn or bool(self._last_turn_key))
                            )
                        )
                    ):
                        timer_raw = raw_session.get("timer")
                        timer = timer_raw if isinstance(timer_raw, dict) else {}
                        self.latest_live_state.time_left_ms = _safe_int(
                            timer.get("adjustedTimeLeftInPhase")
                            if timer.get("adjustedTimeLeftInPhase") is not None
                            else timer.get("timeLeftInPhase"),
                            0,
                        )
                        return self.latest_live_state

                    state = parse_champ_select_session(
                        raw_session,
                        ddragon=self.ddragon,
                        default_role=self.default_role,
                        source="lcu",
                        queue_id=int(gf_meta.get("queue_id", 0) or 0),
                        raw_game_mode=str(gf_meta.get("raw_game_mode", "") or ""),
                        queue_name=str(gf_meta.get("queue_name", "") or ""),
                    )
                    raw_lcu_role = state.local_role
                    self._last_raw_lcu_role = raw_lcu_role
                    if state.game_mode == "draft" and self._manual_role_override:
                        if not self._override_base_lcu_role or raw_lcu_role == self._override_base_lcu_role:
                            state.local_role = self._manual_role_override
                            for slot in state.my_team:
                                if slot.is_self:
                                    slot.assigned_role = self._manual_role_override
                            state.draft_fingerprint = hashlib.sha256(
                                f"{state.draft_fingerprint}:role:{self._manual_role_override}".encode("utf-8")
                            ).hexdigest()[:16]
                        else:
                            self.clear_manual_role_override()

                    if emit:
                        self._last_raw_cs_sig = _raw_champ_select_signature(
                            raw_session, gf_meta, self._manual_role_override
                        )
                    else:
                        self._last_raw_cs_sig = None
                    self.latest_live_state = state
                    if not state.is_my_turn:
                        # Reset immediately so swapping away & back (or next turn) pushes instantly
                        self._last_turn_key = ""
                        self._turn_initial_ally_intents = {}
                        turn_key = ""
                    else:
                        active_intents = self._turn_initial_ally_intents if self._last_turn_key else None
                        turn_key = _compute_auto_push_turn_key(state, active_intents)

                    should_push = bool(state.is_my_turn and turn_key and turn_key != self._last_turn_key)
                    if emit and (force_emit or state.draft_fingerprint != self._last_fingerprint or should_push):
                        self._last_fingerprint = state.draft_fingerprint
                        if should_push:
                            self._turn_initial_ally_intents = {
                                s.cell_id: (s.champion_id or s.intent_champion_id)
                                for s in state.my_team
                                if not s.is_self and (s.champion_id > 0 or s.intent_champion_id > 0)
                            }
                            self._last_turn_key = _compute_auto_push_turn_key(
                                state, self._turn_initial_ally_intents
                            )
                        await self.on_draft_update(state, should_push)
                    return state

            # Connected to League Client, but NOT currently in Champion Select (e.g. Lobby, Matchmaking, InProgress)
            self._last_turn_key = ""
            self._turn_initial_ally_intents = {}
            self._gameflow_meta = None
            self.clear_manual_role_override()
            self._last_raw_lcu_role = ""
            state = build_non_draft_state(
                gameflow_phase=phase_str,
                lcu_connected=True,
                default_role=self.default_role,
            )
            self.latest_live_state = state
            if emit and (force_emit or state.draft_fingerprint != self._last_fingerprint):
                self._last_fingerprint = state.draft_fingerprint
                await self.on_draft_update(state, False)
            return state
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._reset_active_client()
            self.connected = False
            self.gameflow_phase = "Offline"
            self._last_turn_key = ""
            self._turn_initial_ally_intents = {}
            self.clear_manual_role_override()
            self._last_raw_lcu_role = ""
            logger.debug("LCU poll waiting for League Client: %s", exc)
            state = build_non_draft_state(
                gameflow_phase="Offline",
                lcu_connected=False,
                default_role=self.default_role,
            )
            self.latest_live_state = state
            if emit and (force_emit or state.draft_fingerprint != self._last_fingerprint):
                self._last_fingerprint = state.draft_fingerprint
                await self.on_draft_update(state, False)
            return state

    async def _loop(self) -> None:
        while self._running:
            await self.poll_once(emit=True, force_emit=False)
            await asyncio.sleep(self._next_poll_delay())
