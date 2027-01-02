"""Official Riot Games REST API client for personal Match History & Champion Mastery.

Riot Compliance Highlights:
- Uses ACCOUNT-V1 (`by-riot-id`) + PUUID-based endpoints exclusively (zero deprecated `by-name`).
- Strictly fetches the authenticated/configured user's own history (never scouts hidden lobby teammates).
- Excludes Custom games (requires RSO), Arena (no augment win rates), and Brawl queues.
- Respects HTTP 429 `Retry-After` and caches results in local SQLite to minimize API load.
- API key is read only from SecretStore / environment variables (never hardcoded).
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections import defaultdict
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field, ValidationError

from draftsage.compliance.policy import (
    EXCLUDED_QUEUE_IDS,
    assert_riot_api_path_compliant,
)
from draftsage.config import PLATFORM_TO_REGION, SecretStore, account_region_for_platform
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.playstyle import (
    ARAM_MAYHEM_QUEUE_IDS,
    PlayerPlaystyleProfile,
    _SR_QUEUES,
    compute_playstyle_profile,
    extract_opgg_match_features,
    extract_riot_match_features,
)

logger = logging.getLogger(__name__)

_SR_ROLES: frozenset[str] = frozenset({"TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"})
_ARAM_LIKE_QUEUES: frozenset[int] = frozenset({450}) | ARAM_MAYHEM_QUEUE_IDS


def normalize_riot_id(game_name: str, tag_line: str = "") -> tuple[str, str]:
    """Normalize Riot ID inputs (NBSP->space, strip, auto-split Name#Tag, strip leading '#')."""
    g = (game_name or "").replace("\u00a0", " ").strip()
    t = (tag_line or "").replace("\u00a0", " ").strip()
    if not t and "#" in g:
        head, tail = g.split("#", 1)
        g = head.strip()
        t = tail.strip()
    t = t.lstrip("#").strip()
    return (g, t)


def _safe_int(val: Any, default: int = 0) -> int:
    """Safely coerce untrusted JSON numbers/strings to int, ignoring bool/None/NaN/inf."""
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    try:
        fval = float(val)
        if not math.isfinite(fval):
            return default
        return int(fval)
    except (TypeError, ValueError, OverflowError):
        return default


def _player_key(platform: str, game_name: str, tag_line: str) -> str:
    return f"{platform.lower()}:{game_name.lower()}#{tag_line.lower()}"


class ChampionMasterySummary(BaseModel):
    champion_id: int
    champion_name: str
    champion_key: str
    icon_url: str
    mastery_level: int
    mastery_points: int
    last_play_time: int = 0


class RecentChampionPerf(BaseModel):
    champion_id: int
    champion_name: str
    champion_key: str
    icon_url: str
    games: int
    wins: int
    losses: int
    win_rate: float
    avg_kills: float
    avg_deaths: float
    avg_assists: float
    kda: float
    avg_cs_per_min: float
    primary_role: str
    recent_streak: str = ""  # e.g. "W3" or "L2"
    recent_games: int = 0
    recent_win_rate: float | None = None
    last_played_ms: int = 0
    trend_delta: float = 0.0


class PlayerProfile(BaseModel):
    riot_id: str
    game_name: str
    tag_line: str
    platform: str
    region: str
    puuid: str
    primary_role: str = "MIDDLE"
    total_recent_games: int = 0
    recent_win_rate: float = 0.0
    account_streak: str = ""
    recent_10_win_rate: float | None = None
    momentum_delta: float = 0.0
    masteries: list[ChampionMasterySummary] = Field(default_factory=list)
    recent_champions: list[RecentChampionPerf] = Field(default_factory=list)
    comfort_pool: list[str] = Field(default_factory=list)
    playstyle: PlayerPlaystyleProfile | None = None
    auto_detected: bool = False
    data_source: str = "riot_api"  # "riot_api" | "riot_api_cached" | "opgg_profile" | "opgg_profile_cached" | "demo_profile"
    synced_at: float = 0.0


def _compute_sr_account_momentum(matches: list[dict[str, Any]]) -> tuple[str, float | None, float]:
    """Compute SR-only (account_streak, recent_10_win_rate, momentum_delta) from stored matches."""
    sr_rows = [
        m
        for m in (matches or [])
        if isinstance(m, dict)
        and _safe_int(m.get("queue_id"), -1) not in EXCLUDED_QUEUE_IDS
        and _safe_int(m.get("queue_id"), -1) in _SR_QUEUES
        and _safe_int(m.get("game_duration_s"), 0) >= 300
    ]
    if not sr_rows:
        return ("", None, 0.0)
    sr_rows.sort(key=lambda x: _safe_int(x.get("game_creation_ms"), 0), reverse=True)

    first_res = bool(sr_rows[0].get("win", False))
    streak_len = 0
    for m in sr_rows:
        if bool(m.get("win", False)) == first_res:
            streak_len += 1
        else:
            break
    account_streak = f"{'W' if first_res else 'L'}{streak_len}" if streak_len >= 2 else ""

    recent_10_wr: float | None = None
    momentum_delta = 0.0
    if len(sr_rows) >= 5:
        last10 = sr_rows[:10]
        last10_wr = (sum(1 for m in last10 if bool(m.get("win", False))) / len(last10)) * 100.0
        recent_10_wr = round(last10_wr, 1)
        if len(sr_rows) >= 12:
            older = sr_rows[10:40]
            if len(older) >= 4:
                older_wr = (sum(1 for m in older if bool(m.get("win", False))) / len(older)) * 100.0
                momentum_delta = round(max(-30.0, min(30.0, last10_wr - older_wr)), 1)

    return (account_streak, recent_10_wr, momentum_delta)


class RiotApiError(RuntimeError):
    """Raised when a Riot API request fails."""


class RiotApiClient:
    """Async Riot Games API client with compliance guards, rate-limit backoff, OP.GG zero-key fallback, and caching."""

    def __init__(
        self,
        secrets: SecretStore,
        ddragon: DataDragonService,
        cache: SqliteCache | None = None,
        opgg: Any | None = None,
    ) -> None:
        self.secrets = secrets
        self.ddragon = ddragon
        self.cache = cache
        self.opgg = opgg
        self._http: httpx.AsyncClient | None = None

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                timeout=12.0,
                limits=httpx.Limits(max_connections=6, max_keepalive_connections=3, keepalive_expiry=30.0),
            )
        return self._http

    async def aclose(self) -> None:
        if self._http is not None and not self._http.is_closed:
            try:
                await self._http.aclose()
            except Exception:
                pass
        self._http = None

    async def _get(self, host: str, path: str, params: dict[str, Any] | None = None) -> Any:
        assert_riot_api_path_compliant(path)
        api_key = self.secrets.get("RIOT_API_KEY")
        if not api_key:
            raise RiotApiError("RIOT_API_KEY is not configured.")

        url = f"https://{host}{path}"
        headers = {"X-Riot-Token": api_key}

        client = self._get_http()
        for attempt in range(3):
            try:
                resp = await client.get(url, headers=headers, params=params)
            except httpx.HTTPError as exc:
                raise RiotApiError(f"Riot API network error: {exc}") from exc
            if resp.status_code == 429:
                try:
                    retry_after = float(resp.headers.get("Retry-After", "2"))
                except (TypeError, ValueError):
                    retry_after = 2.0
                wait = min(max(retry_after, 0.5), 10.0) * (attempt + 1)
                logger.warning("Riot API rate-limited (429); backing off %.1fs.", wait)
                await asyncio.sleep(wait)
                continue
            if resp.status_code == 401 or resp.status_code == 403:
                raise RiotApiError(
                    f"Riot API authentication failed (HTTP {resp.status_code}). "
                    "Verify your RIOT_API_KEY on https://developer.riotgames.com/."
                )
            if resp.status_code == 404:
                raise RiotApiError(f"Riot API resource not found: {path}")
            if resp.status_code >= 400:
                raise RiotApiError(
                    f"Riot API error (HTTP {resp.status_code}) on {path}."
                )
            try:
                return resp.json()
            except ValueError as exc:
                raise RiotApiError(f"Riot API returned invalid JSON on {path}.") from exc
        raise RiotApiError("Riot API rate limit persisted after retries.")

    def _merge_and_persist_playstyle(
        self,
        player_key: str,
        playstyle: PlayerPlaystyleProfile,
        newest_match_id: str,
        stored_matches: list[dict[str, Any]] | None = None,
    ) -> PlayerPlaystyleProfile:
        """Merge cached AI playstyle summary when fingerprint matches or <5 new SR games elapsed."""
        if not self.cache or not hasattr(self.cache, "get_playstyle_cache"):
            return playstyle

        merged = playstyle
        preserve_ai: dict[str, Any] | None = None
        preserve_model = ""
        cached_ps = self.cache.get_playstyle_cache(player_key)
        if isinstance(cached_ps, dict) and isinstance(cached_ps.get("ai_summary"), dict):
            ai_sum = cached_ps["ai_summary"]
            ai_fp = str(ai_sum.get("ai_fingerprint") or cached_ps.get("data_fingerprint") or "")
            ai_mid = str(ai_sum.get("ai_newest_match_id") or cached_ps.get("newest_match_id") or "")
            ai_count = _safe_int(
                ai_sum.get("ai_match_count") if "ai_match_count" in ai_sum else cached_ps.get("match_count"),
                0,
            )
            fp_match = bool(ai_fp) and ai_fp == playstyle.data_fingerprint
            new_matches_since_ai = abs(int(playstyle.sample_games) - ai_count)
            if not fp_match and ai_mid and stored_matches:
                sr_sorted = sorted(
                    (
                        m
                        for m in stored_matches
                        if isinstance(m, dict)
                        and _safe_int(m.get("queue_id"), -1) in _SR_QUEUES
                        and _safe_int(m.get("game_duration_s"), 0) >= 300
                        and str(m.get("role") or "").strip().upper() in _SR_ROLES
                    ),
                    key=lambda x: _safe_int(x.get("game_creation_ms"), 0),
                    reverse=True,
                )
                sr_ids = [str(m.get("match_id") or "") for m in sr_sorted]
                if ai_mid in sr_ids:
                    new_matches_since_ai = sr_ids.index(ai_mid)
            if fp_match or new_matches_since_ai < 5:
                preserve_ai = ai_sum
                preserve_model = str(cached_ps.get("ai_model") or "")
                updates: dict[str, Any] = {
                    "ai_refined": True,
                    "ai_model": preserve_model,
                }
                if isinstance(ai_sum.get("archetype"), str) and ai_sum["archetype"].strip():
                    updates["archetype"] = ai_sum["archetype"].strip()
                if isinstance(ai_sum.get("summary"), str) and ai_sum["summary"].strip():
                    updates["summary"] = ai_sum["summary"].strip()
                if isinstance(ai_sum.get("highlights"), list) and ai_sum["highlights"]:
                    updates["highlights"] = [str(h).strip() for h in ai_sum["highlights"][:3] if str(h).strip()]
                merged = playstyle.model_copy(update=updates)

        if hasattr(self.cache, "set_playstyle_cache"):
            self.cache.set_playstyle_cache(
                player_key,
                match_count=int(playstyle.sample_games),
                newest_match_id=newest_match_id,
                data_fingerprint=playstyle.data_fingerprint,
                stats_vector=playstyle.model_dump(mode="json"),
                ai_summary=preserve_ai,
                ai_model=preserve_model,
            )
        return merged

    def _build_recent_from_matches(
        self,
        matches: list[dict[str, Any]],
        preferred_role: str,
        window: int = 30,
    ) -> tuple[list[RecentChampionPerf], str, int, float]:
        """Aggregate RecentChampionPerf, inferred primary SR role, total games, and WR from stored matches."""
        champ_sr_buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
        champ_sr_full_buckets: dict[int, list[tuple[int, bool]]] = defaultdict(list)
        champ_all_buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
        role_counts: dict[str, int] = defaultdict(int)
        total_games = 0
        total_wins = 0

        # Gather full stored SR history per champion for trajectory (trend_delta)
        for m in matches:
            if not isinstance(m, dict):
                continue
            cid_f = _safe_int(m.get("champion_id"), 0)
            qid_f = _safe_int(m.get("queue_id"), 0)
            if cid_f <= 0 or qid_f in EXCLUDED_QUEUE_IDS or qid_f not in _SR_QUEUES:
                continue
            if _safe_int(m.get("game_duration_s"), 0) < 300:
                continue
            champ_sr_full_buckets[cid_f].append(
                (_safe_int(m.get("game_creation_ms"), 0), bool(m.get("win", False)))
            )

        for m in matches[:window]:
            if not isinstance(m, dict):
                continue
            cid = _safe_int(m.get("champion_id"), 0)
            if cid <= 0:
                continue
            queue_id = _safe_int(m.get("queue_id"), 0)
            if queue_id in EXCLUDED_QUEUE_IDS:
                continue
            won = bool(m.get("win", False))
            raw_role = str(m.get("role") or "").strip().upper()
            is_sr_queue = queue_id in _SR_QUEUES
            is_aram_queue = queue_id in _ARAM_LIKE_QUEUES or raw_role == "ARAM"
            if not is_sr_queue and not is_aram_queue:
                continue
            if is_aram_queue:
                role = "ARAM"
            elif raw_role in _SR_ROLES:
                role = raw_role
                role_counts[role] += 1
            else:
                role = preferred_role
                role_counts[role] += 1

            total_games += 1
            if won:
                total_wins += 1
            stats = m.get("stats") if isinstance(m.get("stats"), dict) else {}
            cs_pm = stats.get("cs_per_min")
            if cs_pm is None:
                dur_min = max(float(m.get("game_duration_s") or 1800) / 60.0, 1.0)
                cs_pm = float(stats.get("cs") or 0.0) / dur_min
            entry = {
                "win": won,
                "kills": _safe_int(stats.get("kills"), 0),
                "deaths": _safe_int(stats.get("deaths"), 0),
                "assists": _safe_int(stats.get("assists"), 0),
                "cs_per_min": float(cs_pm or 0.0),
                "role": role,
                "game_creation_ms": _safe_int(m.get("game_creation_ms"), 0),
            }
            champ_all_buckets[cid].append(entry)
            if not is_aram_queue:
                champ_sr_buckets[cid].append(entry)

        recent_champions: list[RecentChampionPerf] = []
        for cid, all_games in champ_all_buckets.items():
            sr_games = champ_sr_buckets.get(cid) or []
            # If the champion has ANY SR match, preserve SR role and SR stats so
            # 1 ARAM/Mayhem game never poisons primary_role or SR KDA/CS/WR.
            # Only champions played exclusively in ARAM/Mayhem get primary_role="ARAM".
            games = sr_games if sr_games else all_games
            info = self.ddragon.get_by_id(cid)
            n = len(games)
            wins = sum(1 for g in games if g["win"])
            wr_pct = round((wins / n) * 100.0, 1)
            avg_k = sum(g["kills"] for g in games) / n
            avg_d = sum(g["deaths"] for g in games) / n
            avg_a = sum(g["assists"] for g in games) / n
            kda = (avg_k + avg_a) / max(avg_d, 1.0)
            avg_cs = sum(g["cs_per_min"] for g in games) / n
            first_res = games[0]["win"]
            streak_len = 0
            for g in games:
                if g["win"] == first_res:
                    streak_len += 1
                else:
                    break
            streak_label = f"{'W' if first_res else 'L'}{streak_len}"
            last_ms = max((g["game_creation_ms"] for g in games), default=0)

            trend_delta = 0.0
            full_sr = champ_sr_full_buckets.get(cid) or []
            if sr_games and len(full_sr) >= 8:
                full_sr_sorted = sorted(full_sr, key=lambda x: x[0], reverse=True)
                k = min(5, len(full_sr_sorted) // 2)
                new_slice = full_sr_sorted[:k]
                old_slice = full_sr_sorted[k:]
                if new_slice and old_slice:
                    new_wr = (sum(1 for _, w in new_slice if w) / len(new_slice)) * 100.0
                    old_wr = (sum(1 for _, w in old_slice if w) / len(old_slice)) * 100.0
                    trend_delta = round(max(-35.0, min(35.0, new_wr - old_wr)), 1)

            if sr_games:
                top_role = max(
                    {g["role"] for g in sr_games},
                    key=lambda r: sum(1 for g in sr_games if g["role"] == r),
                )
            else:
                top_role = "ARAM"
            recent_champions.append(
                RecentChampionPerf(
                    champion_id=cid,
                    champion_name=info.name if info else f"Champion {cid}",
                    champion_key=info.key if info else str(cid),
                    icon_url=info.icon_url if info else "",
                    games=n,
                    wins=wins,
                    losses=n - wins,
                    win_rate=wr_pct,
                    avg_kills=round(avg_k, 1),
                    avg_deaths=round(avg_d, 1),
                    avg_assists=round(avg_a, 1),
                    kda=round(kda, 2),
                    avg_cs_per_min=round(avg_cs, 1),
                    primary_role=top_role,
                    recent_streak=streak_label,
                    recent_games=n,
                    recent_win_rate=wr_pct,
                    last_played_ms=last_ms,
                    trend_delta=trend_delta,
                )
            )

        recent_champions.sort(
            key=lambda c: (c.recent_games > 0, c.recent_games, c.games, c.win_rate),
            reverse=True,
        )
        inferred_role = (
            max(role_counts.items(), key=lambda kv: kv[1])[0]
            if role_counts
            else preferred_role
        )
        recent_wr = round((total_wins / total_games) * 100.0, 1) if total_games else 0.0
        return recent_champions, inferred_role, total_games, recent_wr

    def _parse_opgg_champ_stat_row(
        self,
        row: dict[str, Any],
        preferred_role: str,
        *,
        force_aram: bool = False,
    ) -> tuple[RecentChampionPerf, bool] | None:
        """Parse one OP.GG champion stat row into `(RecentChampionPerf, has_explicit_sr_role)`."""
        if not isinstance(row, dict):
            return None
        raw_cid = row.get("id") if row.get("id") is not None else row.get("champion_id")
        cid = _safe_int(raw_cid, 0)
        info = self.ddragon.get_by_id(cid) if cid > 0 else None
        raw_name = row.get("champion_name") or row.get("name")
        if not info and raw_name:
            info = self.ddragon.get_by_name(str(raw_name))
        if not info:
            return None
        raw_play = row.get("play") if row.get("play") is not None else row.get("games")
        play = max(0, _safe_int(raw_play, 0))
        if play <= 0:
            return None
        raw_wins = row.get("win") if row.get("win") is not None else row.get("wins")
        wins = max(0, _safe_int(raw_wins, 0))
        raw_losses = row.get("lose") if row.get("lose") is not None else row.get("losses")
        losses = max(0, _safe_int(raw_losses, play - wins))
        basic = row.get("basic") if isinstance(row.get("basic"), dict) else row
        kills = float(basic.get("kill") or basic.get("kills") or 0.0)
        deaths = float(basic.get("death") or basic.get("deaths") or 0.0)
        assists = float(basic.get("assist") or basic.get("assists") or 0.0)
        cs_total = float(
            basic.get("cs")
            or (float(basic.get("minion_kill") or 0.0) + float(basic.get("neutral_minion_kill") or 0.0))
        )
        raw_game_sec = row.get("game_second") or row.get("game_length_second") or 0.0
        try:
            game_sec = float(raw_game_sec)
            if not math.isfinite(game_sec):
                game_sec = 0.0
        except (TypeError, ValueError):
            game_sec = 0.0
        if game_sec <= 0.0:
            game_sec = float(play) * 1800.0
        elif play >= 2 and game_sec < float(play) * 300.0:
            game_sec = game_sec * float(play)
        dur_min = max(game_sec / 60.0, float(play))
        avg_k = kills / play
        avg_d = deaths / play
        avg_a = assists / play

        has_explicit_sr_role = False
        if force_aram:
            role = "ARAM"
        else:
            raw_role = str(row.get("position") or row.get("role") or "").strip().upper()
            role_alias = {
                "MID": "MIDDLE",
                "BOT": "BOTTOM",
                "ADC": "BOTTOM",
                "SUP": "UTILITY",
                "SUPPORT": "UTILITY",
                "JG": "JUNGLE",
                "JGL": "JUNGLE",
            }
            norm_role = role_alias.get(raw_role, raw_role)
            if norm_role == "ARAM":
                role = "ARAM"
            elif norm_role in _SR_ROLES:
                role = norm_role
                has_explicit_sr_role = True
            elif info.roles and info.roles[0] in _SR_ROLES:
                role = info.roles[0]
            else:
                role = preferred_role

        perf = RecentChampionPerf(
            champion_id=info.champion_id,
            champion_name=info.name,
            champion_key=info.key,
            icon_url=info.icon_url,
            games=play,
            wins=wins,
            losses=losses,
            win_rate=round((wins / play) * 100.0, 1),
            avg_kills=round(avg_k, 1),
            avg_deaths=round(avg_d, 1),
            avg_assists=round(avg_a, 1),
            kda=round((avg_k + avg_a) / max(avg_d, 1.0), 2),
            avg_cs_per_min=round(cs_total / dur_min, 1),
            primary_role=role,
        )
        return perf, has_explicit_sr_role

    def _build_recent_from_season_stats(
        self,
        season_stats: list[dict[str, Any]],
        preferred_role: str,
    ) -> tuple[list[RecentChampionPerf], str, int, float]:
        """Fallback recent champion summary built from OP.GG season stats when no recent matches exist."""
        recent_champions: list[RecentChampionPerf] = []
        total_games = 0
        total_wins = 0
        for row in season_stats[:10]:
            parsed = self._parse_opgg_champ_stat_row(row, preferred_role, force_aram=False)
            if parsed is None:
                continue
            perf, _ = parsed
            total_games += perf.games
            total_wins += perf.wins
            recent_champions.append(perf)
        recent_champions.sort(key=lambda c: (c.games, c.win_rate), reverse=True)
        inferred_role = recent_champions[0].primary_role if recent_champions else preferred_role
        recent_wr = round((total_wins / total_games) * 100.0, 1) if total_games else 0.0
        return recent_champions, inferred_role, total_games, recent_wr

    async def get_player_profile(
        self,
        game_name: str,
        tag_line: str,
        platform: str = "na1",
        preferred_role: str = "MIDDLE",
        match_count: int = 20,
        force_refresh: bool = False,
        auto_detected: bool = False,
    ) -> PlayerProfile:
        """Fetch the user's own Riot or zero-key OP.GG profile, mastery, recent matches, and Playstyle DNA."""
        import time

        game_name, tag_line = normalize_riot_id(game_name, tag_line)
        plat = platform.lower()
        region = PLATFORM_TO_REGION.get(plat, "americas")
        account_region = account_region_for_platform(plat)
        riot_id = f"{game_name}#{tag_line}"
        pkey = _player_key(plat, game_name, tag_line)
        has_riot_key = self.secrets.has_key("RIOT_API_KEY")
        cache_key = (
            f"riot:profile:{plat}:{riot_id.lower()}"
            if has_riot_key
            else f"opgg:profile:{plat}:{riot_id.lower()}"
        )

        if not force_refresh and self.cache and game_name and tag_line:
            cached = self.cache.get(cache_key)
            if cached:
                try:
                    profile = PlayerProfile.model_validate(cached)
                    profile.data_source = "riot_api_cached" if has_riot_key else "opgg_profile_cached"
                    profile.auto_detected = auto_detected
                    return profile
                except (ValidationError, TypeError, ValueError) as exc:
                    logger.warning("Evicting corrupt cached profile for %s: %s", cache_key, exc)
                    try:
                        # Exact-key eviction so sibling keys sharing a prefix are untouched
                        self.cache.set(cache_key, None, ttl_seconds=-1)
                    except Exception:
                        pass

        if not game_name or not tag_line:
            return build_demo_player_profile(
                ddragon=self.ddragon,
                game_name=game_name or "DraftTester",
                tag_line=tag_line or "NA1",
                platform=plat,
                preferred_role=preferred_role,
            )

        def _newest_sr_match_id(rows: list[dict[str, Any]]) -> str:
            sr_rows = [
                m
                for m in rows
                if isinstance(m, dict)
                and _safe_int(m.get("queue_id"), -1) in _SR_QUEUES
                and _safe_int(m.get("game_duration_s"), 0) >= 300
                and str(m.get("role") or "").strip().upper() in _SR_ROLES
            ]
            if not sr_rows:
                return ""
            sr_rows.sort(key=lambda x: _safe_int(x.get("game_creation_ms"), 0), reverse=True)
            return str(sr_rows[0].get("match_id") or "")

        # Zero-key OP.GG MCP path when RIOT_API_KEY is not configured.
        if not has_riot_key:
            if self.opgg is not None and hasattr(self.opgg, "get_summoner_profile_and_matches"):
                try:
                    opgg_data = await self.opgg.get_summoner_profile_and_matches(
                        game_name=game_name,
                        tag_line=tag_line,
                        platform=plat,
                        limit=min(max(match_count, 5), 20),
                    )
                except Exception as exc:
                    logger.debug("OP.GG zero-key profile sync failed for %s: %s", riot_id, exc)
                    opgg_data = None
                if isinstance(opgg_data, dict) and (
                    opgg_data.get("matches")
                    or opgg_data.get("season_stats")
                    or opgg_data.get("recent_champion_stats")
                    or opgg_data.get("all_mode_stats")
                ):
                    season_stats = opgg_data.get("season_stats") or []
                    season_stats_ranked = bool(opgg_data.get("season_stats_ranked", True))
                    recent_champ_stats = opgg_data.get("recent_champion_stats") or []
                    all_mode_stats = opgg_data.get("all_mode_stats") or []
                    raw_matches = opgg_data.get("matches") or []
                    extracted: list[dict[str, Any]] = []
                    for row in raw_matches:
                        if not isinstance(row, dict):
                            continue
                        feat = extract_opgg_match_features(row, self.ddragon)
                        if feat is not None:
                            extracted.append(feat)
                    if self.cache and extracted and hasattr(self.cache, "upsert_player_matches"):
                        self.cache.upsert_player_matches(pkey, extracted)
                    stored_matches = (
                        self.cache.get_player_matches(pkey, limit=150)
                        if (self.cache and hasattr(self.cache, "get_player_matches"))
                        else extracted
                    )
                    if stored_matches:
                        recent_champions, inferred_role, total_games, recent_wr = (
                            self._build_recent_from_matches(stored_matches, preferred_role, window=30)
                        )
                        had_sr_matches = any(rc.primary_role in _SR_ROLES for rc in recent_champions)
                    else:
                        recent_champions, inferred_role, total_games, recent_wr = (
                            self._build_recent_from_season_stats(
                                season_stats if season_stats_ranked else [],
                                preferred_role,
                            )
                        )
                        had_sr_matches = any(rc.primary_role in _SR_ROLES for rc in recent_champions)

                    by_cid: dict[int, RecentChampionPerf] = {
                        rc.champion_id: rc for rc in recent_champions
                    }
                    # 1. Merge ranked season_stats (higher sample count wins; preserve recent-window stats & trend!)
                    if season_stats_ranked:
                        for row in season_stats:
                            parsed = self._parse_opgg_champ_stat_row(row, preferred_role, force_aram=False)
                            if parsed is None:
                                continue
                            sr_entry, has_explicit_sr_role = parsed
                            cid = sr_entry.champion_id
                            existing = by_cid.get(cid)
                            if existing is None:
                                by_cid[cid] = sr_entry
                            elif existing.primary_role == "ARAM":
                                by_cid[cid] = sr_entry
                            elif sr_entry.games > existing.games:
                                kept_role = (
                                    sr_entry.primary_role
                                    if has_explicit_sr_role
                                    else existing.primary_role
                                )
                                trend_d = existing.trend_delta
                                if (
                                    trend_d == 0.0
                                    and existing.recent_games >= 3
                                    and existing.recent_win_rate is not None
                                    and sr_entry.games >= existing.recent_games + 4
                                ):
                                    older_games = sr_entry.games - existing.games
                                    older_wins = sr_entry.wins - existing.wins
                                    if older_games >= 4 and 0 <= older_wins <= older_games:
                                        baseline_wr = (older_wins / older_games) * 100.0
                                    else:
                                        baseline_wr = sr_entry.win_rate
                                    trend_d = round(
                                        max(-35.0, min(35.0, existing.recent_win_rate - baseline_wr)),
                                        1,
                                    )
                                by_cid[cid] = sr_entry.model_copy(
                                    update={
                                        "primary_role": kept_role,
                                        "recent_streak": existing.recent_streak or sr_entry.recent_streak,
                                        "recent_games": existing.recent_games,
                                        "recent_win_rate": existing.recent_win_rate,
                                        "last_played_ms": existing.last_played_ms,
                                        "trend_delta": trend_d,
                                    }
                                )

                    # 2. Merge recent_champion_stats (preserving SR role, recent-window fields & higher sample count)
                    for row in recent_champ_stats:
                        parsed = self._parse_opgg_champ_stat_row(row, preferred_role, force_aram=False)
                        if parsed is None:
                            continue
                        rec_entry, has_explicit_sr_role = parsed
                        cid = rec_entry.champion_id
                        existing = by_cid.get(cid)
                        if existing is None:
                            by_cid[cid] = rec_entry
                        elif existing.primary_role in _SR_ROLES:
                            if rec_entry.primary_role in _SR_ROLES and rec_entry.games > existing.games:
                                kept_role = (
                                    rec_entry.primary_role
                                    if has_explicit_sr_role
                                    else existing.primary_role
                                )
                                trend_d = existing.trend_delta
                                if (
                                    trend_d == 0.0
                                    and existing.recent_games >= 3
                                    and existing.recent_win_rate is not None
                                    and rec_entry.games >= existing.recent_games + 4
                                ):
                                    older_games = rec_entry.games - existing.games
                                    older_wins = rec_entry.wins - existing.wins
                                    if older_games >= 4 and 0 <= older_wins <= older_games:
                                        baseline_wr = (older_wins / older_games) * 100.0
                                    else:
                                        baseline_wr = rec_entry.win_rate
                                    trend_d = round(
                                        max(-35.0, min(35.0, existing.recent_win_rate - baseline_wr)),
                                        1,
                                    )
                                by_cid[cid] = rec_entry.model_copy(
                                    update={
                                        "primary_role": kept_role,
                                        "recent_streak": existing.recent_streak or rec_entry.recent_streak,
                                        "recent_games": existing.recent_games,
                                        "recent_win_rate": existing.recent_win_rate,
                                        "last_played_ms": existing.last_played_ms,
                                        "trend_delta": trend_d,
                                    }
                                )
                        elif rec_entry.primary_role in _SR_ROLES or rec_entry.games > existing.games:
                            by_cid[cid] = rec_entry

                    if not had_sr_matches and season_stats_ranked:
                        sr_only = sorted(
                            (rc for rc in by_cid.values() if rc.primary_role in _SR_ROLES),
                            key=lambda c: (c.games, c.win_rate),
                            reverse=True,
                        )
                        if sr_only:
                            inferred_role = sr_only[0].primary_role

                    # 3. Merge unranked/all-mode stats strictly as supplemental ARAM/Mayhem experience
                    #    (primary_role="ARAM" — never enters SR comfort_pool, role_counts, or playstyle).
                    all_mode_source = all_mode_stats or (season_stats if not season_stats_ranked else [])
                    for row in all_mode_source:
                        parsed = self._parse_opgg_champ_stat_row(row, preferred_role, force_aram=True)
                        if parsed is None:
                            continue
                        aram_entry, _ = parsed
                        cid = aram_entry.champion_id
                        existing = by_cid.get(cid)
                        if existing is None:
                            by_cid[cid] = aram_entry
                        elif existing.primary_role == "ARAM" and aram_entry.games > existing.games:
                            by_cid[cid] = aram_entry.model_copy(
                                update={
                                    "recent_streak": existing.recent_streak or aram_entry.recent_streak,
                                    "recent_games": existing.recent_games,
                                    "recent_win_rate": existing.recent_win_rate,
                                    "last_played_ms": existing.last_played_ms,
                                }
                            )

                    recent_champions = sorted(
                        by_cid.values(),
                        key=lambda c: (c.recent_games > 0, c.recent_games, c.games, c.win_rate),
                        reverse=True,
                    )

                    comfort_pool: list[str] = []
                    for rc in recent_champions:
                        if rc.primary_role == "ARAM":
                            continue
                        if rc.champion_name not in comfort_pool:
                            comfort_pool.append(rc.champion_name)
                        if len(comfort_pool) >= 8:
                            break
                    if season_stats_ranked:
                        for row in season_stats[:10]:
                            if not isinstance(row, dict):
                                continue
                            cid = _safe_int(row.get("id"), 0)
                            info = self.ddragon.get_by_id(cid) if cid > 0 else None
                            cname = info.name if info else str(row.get("champion_name") or "").strip()
                            if cname and cname not in comfort_pool:
                                comfort_pool.append(cname)

                    account_streak, recent_10_wr, momentum_delta = _compute_sr_account_momentum(
                        stored_matches
                    )
                    playstyle = compute_playstyle_profile(
                        stored_matches=stored_matches,
                        season_stats=season_stats if season_stats_ranked else None,
                        recent_champions=recent_champions,
                        masteries=[],
                        ddragon=self.ddragon,
                        is_demo=False,
                    )
                    newest_mid = _newest_sr_match_id(stored_matches)
                    playstyle = self._merge_and_persist_playstyle(
                        pkey, playstyle, newest_mid, stored_matches=stored_matches
                    )

                    profile = PlayerProfile(
                        riot_id=riot_id,
                        game_name=game_name,
                        tag_line=tag_line,
                        platform=plat,
                        region=region,
                        puuid=str(opgg_data.get("puuid") or ""),
                        primary_role=inferred_role,
                        total_recent_games=total_games,
                        recent_win_rate=recent_wr,
                        account_streak=account_streak,
                        recent_10_win_rate=recent_10_wr,
                        momentum_delta=momentum_delta,
                        masteries=[],
                        recent_champions=recent_champions,
                        comfort_pool=comfort_pool[:12],
                        playstyle=playstyle,
                        auto_detected=auto_detected,
                        data_source="opgg_profile",
                        synced_at=time.time(),
                    )
                    if self.cache:
                        self.cache.set(cache_key, profile.model_dump(mode="json"), ttl_seconds=900)
                    return profile

            return build_demo_player_profile(
                ddragon=self.ddragon,
                game_name=game_name,
                tag_line=tag_line,
                platform=plat,
                preferred_role=preferred_role,
            )

        account_host = f"{account_region}.api.riotgames.com"
        match_host = f"{region}.api.riotgames.com"
        platform_host = f"{plat}.api.riotgames.com"

        # 1. ACCOUNT-V1: Resolve Riot ID -> PUUID (uses americas/asia/europe only)
        account = await self._get(
            account_host,
            f"/riot/account/v1/accounts/by-riot-id/{quote(game_name, safe='')}/{quote(tag_line, safe='')}",
        )
        if not isinstance(account, dict) or not account.get("puuid"):
            raise RiotApiError(f"Riot account lookup returned unexpected payload for {riot_id}.")
        puuid = str(account["puuid"])
        canon_game_name = str(account.get("gameName") or game_name).strip() or game_name
        canon_tag_line = str(account.get("tagLine") or tag_line).strip() or tag_line
        canon_riot_id = f"{canon_game_name}#{canon_tag_line}"

        # 2. CHAMPION-MASTERY-V4: Full mastery list by PUUID (single call, covers all ~170 champions for ARAM/Mayhem)
        raw_masteries: Any = []
        try:
            raw_masteries = await self._get(
                platform_host,
                f"/lol/champion-mastery/v4/champion-masteries/by-puuid/{puuid}",
            )
        except Exception as exc:
            logger.warning(
                "Champion mastery fetch failed for %s; continuing with empty masteries: %s",
                canon_riot_id,
                exc,
            )
            raw_masteries = []
        masteries: list[ChampionMasterySummary] = []
        for entry in (raw_masteries if isinstance(raw_masteries, list) else []):
            if not isinstance(entry, dict):
                continue
            cid = _safe_int(entry.get("championId"), 0)
            if cid <= 0:
                continue
            info = self.ddragon.get_by_id(cid)
            masteries.append(
                ChampionMasterySummary(
                    champion_id=cid,
                    champion_name=info.name if info else f"Champion {cid}",
                    champion_key=info.key if info else str(cid),
                    icon_url=info.icon_url if info else "",
                    mastery_level=_safe_int(entry.get("championLevel"), 0),
                    mastery_points=_safe_int(entry.get("championPoints"), 0),
                    last_play_time=_safe_int(entry.get("lastPlayTime"), 0),
                )
            )

        # 3. MATCH-V5: Incremental fetch of unseen match IDs (up to 20 per sync)
        raw_match_ids = await self._get(
            match_host,
            f"/lol/match/v5/matches/by-puuid/{puuid}/ids",
            params={"start": 0, "count": min(max(match_count, 25), 40)},
        )
        match_ids = raw_match_ids if isinstance(raw_match_ids, list) else []
        target_match_ids = [
            mid.strip()
            for mid in match_ids
            if isinstance(mid, str) and mid.strip()
        ]
        existing_ids = (
            self.cache.get_player_match_ids(pkey)
            if (self.cache and hasattr(self.cache, "get_player_match_ids"))
            else set()
        )
        missing_match_ids = [mid for mid in target_match_ids if mid not in existing_ids][:20]

        fresh_extracted: list[dict[str, Any]] = []
        if missing_match_ids:
            sem = asyncio.Semaphore(4)

            async def _fetch_match(mid: str) -> tuple[str, dict[str, Any] | None]:
                async with sem:
                    try:
                        raw_match = await self._get(
                            match_host, f"/lol/match/v5/matches/{mid}"
                        )
                        return mid, raw_match if isinstance(raw_match, dict) else None
                    except Exception as exc:
                        logger.debug("Skipping match %s due to fetch error: %s", mid, exc)
                        return mid, None

            fetched_results = await asyncio.gather(*(_fetch_match(mid) for mid in missing_match_ids))
            cache_batch: list[tuple[str, Any, int]] = []
            for mid, match_data in fetched_results:
                if not isinstance(match_data, dict):
                    continue
                info_raw = match_data.get("info")
                # Keep slim riot:match:{mid} entry in cache_entries for storage hygiene & backwards compat
                if self.cache and isinstance(info_raw, dict):
                    raw_parts = info_raw.get("participants")
                    slim_parts = [
                        {
                            "puuid": p.get("puuid"),
                            "championId": p.get("championId"),
                            "win": p.get("win"),
                            "teamPosition": p.get("teamPosition"),
                            "individualPosition": p.get("individualPosition"),
                            "totalMinionsKilled": p.get("totalMinionsKilled", 0),
                            "neutralMinionsKilled": p.get("neutralMinionsKilled", 0),
                            "kills": p.get("kills", 0),
                            "deaths": p.get("deaths", 0),
                            "assists": p.get("assists", 0),
                        }
                        for p in (raw_parts if isinstance(raw_parts, list) else [])
                        if isinstance(p, dict)
                    ]
                    slim_match = {
                        "info": {
                            "queueId": info_raw.get("queueId", 0),
                            "gameDuration": info_raw.get("gameDuration"),
                            "participants": slim_parts,
                        }
                    }
                    cache_batch.append((f"riot:match:{mid}", slim_match, 86400 * 7))

                # Ensure match_data has metadata.matchId and safe gameDuration if None/invalid
                match_for_extract = match_data
                if isinstance(info_raw, dict):
                    raw_dur = info_raw.get("gameDuration")
                    bad_dur = raw_dur is None or isinstance(raw_dur, bool)
                    if not bad_dur:
                        try:
                            fdur = float(raw_dur)
                            bad_dur = not math.isfinite(fdur) or fdur <= 0
                        except (TypeError, ValueError, OverflowError):
                            bad_dur = True
                    if bad_dur:
                        patched_info = {**info_raw, "gameDuration": 1800}
                        match_for_extract = {**match_data, "info": patched_info}
                if "metadata" not in match_for_extract or not isinstance(match_for_extract.get("metadata"), dict):
                    match_for_extract = {**match_for_extract, "metadata": {"matchId": mid}}
                elif not match_for_extract["metadata"].get("matchId"):
                    match_for_extract = {
                        **match_for_extract,
                        "metadata": {**match_for_extract["metadata"], "matchId": mid},
                    }
                feat = extract_riot_match_features(match_for_extract, puuid, self.ddragon)
                if feat is not None:
                    fresh_extracted.append(feat)

            if self.cache and cache_batch:
                self.cache.set_many(cache_batch)
            if self.cache and fresh_extracted and hasattr(self.cache, "upsert_player_matches"):
                self.cache.upsert_player_matches(pkey, fresh_extracted)

        stored_matches = (
            self.cache.get_player_matches(pkey, limit=150)
            if (self.cache and hasattr(self.cache, "get_player_matches"))
            else fresh_extracted
        )
        recent_champions, inferred_role, total_games, recent_wr = (
            self._build_recent_from_matches(stored_matches, preferred_role, window=30)
        )

        # Build comfort pool from intersection/union of top mastery + recent SR played
        comfort_pool: list[str] = []
        for rc in recent_champions:
            if rc.primary_role == "ARAM":
                continue
            if rc.champion_name not in comfort_pool:
                comfort_pool.append(rc.champion_name)
            if len(comfort_pool) >= 8:
                break
        for m in masteries[:8]:
            if m.champion_name not in comfort_pool:
                comfort_pool.append(m.champion_name)

        season_stats: list[dict[str, Any]] | None = None
        if (
            len(stored_matches) < 6
            and self.opgg is not None
            and hasattr(self.opgg, "get_summoner_profile_and_matches")
        ):
            try:
                opgg_supp = await self.opgg.get_summoner_profile_and_matches(
                    game_name=canon_game_name,
                    tag_line=canon_tag_line,
                    platform=plat,
                    limit=10,
                )
                if isinstance(opgg_supp, dict) and opgg_supp.get("season_stats_ranked", True):
                    season_stats = opgg_supp.get("season_stats") or None
            except Exception:
                season_stats = None

        account_streak, recent_10_wr, momentum_delta = _compute_sr_account_momentum(stored_matches)
        playstyle = compute_playstyle_profile(
            stored_matches=stored_matches,
            season_stats=season_stats,
            recent_champions=recent_champions,
            masteries=masteries,
            ddragon=self.ddragon,
            is_demo=False,
        )
        newest_mid = _newest_sr_match_id(stored_matches)
        playstyle = self._merge_and_persist_playstyle(
            pkey, playstyle, newest_mid, stored_matches=stored_matches
        )

        profile = PlayerProfile(
            riot_id=canon_riot_id,
            game_name=canon_game_name,
            tag_line=canon_tag_line,
            platform=plat,
            region=region,
            puuid=puuid,
            primary_role=inferred_role,
            total_recent_games=total_games,
            recent_win_rate=recent_wr,
            account_streak=account_streak,
            recent_10_win_rate=recent_10_wr,
            momentum_delta=momentum_delta,
            masteries=masteries,
            recent_champions=recent_champions,
            comfort_pool=comfort_pool[:12],
            playstyle=playstyle,
            auto_detected=auto_detected,
            data_source="riot_api",
            synced_at=time.time(),
        )

        if self.cache:
            self.cache.set(cache_key, profile.model_dump(mode="json"), ttl_seconds=900)
        return profile


def build_demo_player_profile(
    ddragon: DataDragonService,
    game_name: str = "TacticalMid",
    tag_line: str = "NA1",
    platform: str = "na1",
    preferred_role: str = "MIDDLE",
) -> PlayerProfile:
    """Build a realistic sample PlayerProfile for simulator/demo testing without a Riot key."""
    import time

    role_pools: dict[str, list[tuple[str, int, int, int, int, float, float, float, float, str]]] = {
        "MIDDLE": [
            ("Ahri", 18, 284500, 14, 9, 7.8, 3.6, 8.2, 7.4, "W3"),
            ("Orianna", 14, 196200, 11, 7, 5.4, 3.2, 9.1, 8.2, "W2"),
            ("Syndra", 12, 162400, 9, 5, 8.1, 4.4, 6.0, 7.9, "W1"),
            ("Galio", 9, 98700, 6, 4, 4.2, 3.8, 11.4, 6.8, "W2"),
            ("Vex", 8, 84100, 5, 3, 6.9, 4.1, 7.3, 7.1, "L1"),
            ("Viktor", 10, 118500, 4, 2, 6.2, 3.9, 6.8, 8.5, "W1"),
        ],
        "TOP": [
            ("Aatrox", 16, 241000, 12, 8, 6.8, 4.2, 5.4, 7.6, "W2"),
            ("Ornn", 13, 175000, 10, 6, 3.1, 3.4, 10.2, 6.7, "W3"),
            ("Camille", 11, 149200, 8, 5, 7.2, 4.8, 5.9, 7.8, "L1"),
            ("Gnar", 9, 105400, 6, 4, 5.0, 3.9, 7.1, 7.5, "W1"),
            ("Malphite", 8, 88200, 5, 3, 3.4, 4.1, 9.8, 6.2, "W2"),
        ],
        "JUNGLE": [
            ("Lee Sin", 19, 312000, 13, 8, 7.4, 4.1, 8.8, 6.5, "W2"),
            ("Vi", 13, 168400, 10, 6, 5.9, 4.3, 9.6, 6.2, "W1"),
            ("Jarvan IV", 11, 142000, 9, 6, 4.8, 4.0, 11.2, 6.0, "W3"),
            ("Lillia", 10, 124500, 7, 4, 6.4, 3.7, 8.1, 7.4, "L1"),
            ("Sejuani", 8, 92300, 5, 3, 3.2, 3.5, 11.9, 5.8, "W1"),
        ],
        "BOTTOM": [
            ("Kai'Sa", 17, 265000, 14, 9, 9.4, 4.1, 6.2, 8.3, "W3"),
            ("Jinx", 15, 212000, 11, 7, 8.2, 3.9, 7.5, 8.6, "W2"),
            ("Jhin", 12, 164000, 9, 5, 7.5, 3.3, 8.8, 7.8, "W1"),
            ("Ezreal", 10, 132000, 6, 3, 6.9, 3.8, 6.7, 8.0, "L1"),
            ("Xayah", 9, 112000, 5, 3, 7.8, 3.6, 6.9, 8.1, "W1"),
        ],
        "UTILITY": [
            ("Thresh", 18, 294000, 13, 8, 2.1, 4.2, 14.8, 1.4, "W2"),
            ("Nautilus", 14, 189000, 11, 7, 1.9, 5.1, 15.2, 1.3, "W3"),
            ("Lulu", 12, 158000, 9, 6, 1.4, 3.3, 16.4, 1.1, "W1"),
            ("Rakan", 10, 126000, 7, 4, 1.8, 3.8, 15.6, 1.2, "L1"),
            ("Braum", 9, 102000, 6, 4, 1.2, 3.6, 14.9, 1.2, "W2"),
        ],
    }

    entries = role_pools.get(preferred_role.upper(), role_pools["MIDDLE"])
    masteries: list[ChampionMasterySummary] = []
    recent: list[RecentChampionPerf] = []
    total_games = 0
    total_wins = 0

    for name, lvl, pts, games, wins, k, d, a, cs, streak in entries:
        info = ddragon.get_by_name(name)
        if not info:
            continue
        total_games += games
        total_wins += wins
        masteries.append(
            ChampionMasterySummary(
                champion_id=info.champion_id,
                champion_name=info.name,
                champion_key=info.key,
                icon_url=info.icon_url,
                mastery_level=lvl,
                mastery_points=pts,
            )
        )
        recent.append(
            RecentChampionPerf(
                champion_id=info.champion_id,
                champion_name=info.name,
                champion_key=info.key,
                icon_url=info.icon_url,
                games=games,
                wins=wins,
                losses=games - wins,
                win_rate=round((wins / games) * 100.0, 1),
                avg_kills=k,
                avg_deaths=d,
                avg_assists=a,
                kda=round((k + a) / max(d, 1.0), 2),
                avg_cs_per_min=cs,
                primary_role=preferred_role.upper(),
                recent_streak=streak,
            )
        )

    return PlayerProfile(
        riot_id=f"{game_name}#{tag_line}",
        game_name=game_name,
        tag_line=tag_line,
        platform=platform.lower(),
        region=PLATFORM_TO_REGION.get(platform.lower(), "americas"),
        puuid="demo-local-puuid",
        primary_role=preferred_role.upper(),
        total_recent_games=total_games,
        recent_win_rate=round((total_wins / max(total_games, 1)) * 100.0, 1),
        masteries=masteries,
        recent_champions=recent,
        comfort_pool=[c.champion_name for c in recent],
        data_source="demo_profile",
        synced_at=time.time(),
    )
