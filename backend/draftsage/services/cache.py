"""Lightweight local SQLite TTL cache for Riot API, Data Dragon, and OP.GG MCP data."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    from zoneinfo import ZoneInfo

    _PT_TZ = ZoneInfo("America/Los_Angeles")
except Exception:
    _PT_TZ = timezone.utc


def pt_now(ts: float | None = None) -> datetime:
    """Return current (or given epoch) timestamp in America/Los_Angeles (UTC fallback)."""
    if ts is None:
        return datetime.now(tz=_PT_TZ)
    return datetime.fromtimestamp(ts, tz=_PT_TZ)


def pt_day_month_keys(ts: float | None = None) -> tuple[str, str]:
    """Return (YYYY-MM-DD, YYYY-MM) keys in America/Los_Angeles (UTC fallback)."""
    dt = pt_now(ts)
    return dt.strftime("%Y-%m-%d"), dt.strftime("%Y-%m")


def seconds_until_pt_midnight(ts: float | None = None) -> int:
    """Return seconds remaining until the next America/Los_Angeles midnight."""
    now_dt = pt_now(ts)
    next_day = (now_dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((next_day - now_dt).total_seconds()))


class SqliteCache:
    """Thread-safe key/value JSON cache with persistent connection and per-entry expiration."""

    def __init__(self, db_path: Path | str = "data/cache.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._write_count: int = 0
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=10.0,
                check_same_thread=False,
            )
            # Keep memory footprint tiny (1MB max page cache, no mmap) while staying fast
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
            conn.execute("PRAGMA cache_size = -1024")
            conn.execute("PRAGMA mmap_size = 0")
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.execute("PRAGMA synchronous = NORMAL")
            self._conn = conn
        return self._conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    cache_key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            # Persistent longitudinal player tables (intentionally exempt from prune_expired()).
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS player_matches (
                    player_key TEXT NOT NULL,
                    match_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    queue_id INTEGER NOT NULL,
                    game_creation_ms INTEGER NOT NULL,
                    game_duration_s INTEGER NOT NULL,
                    champion_id INTEGER NOT NULL,
                    champion_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    win INTEGER NOT NULL,
                    stats_json TEXT NOT NULL,
                    fetched_at REAL NOT NULL,
                    PRIMARY KEY (player_key, match_id)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_player_matches_recent
                ON player_matches(player_key, game_creation_ms DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS player_playstyle_cache (
                    player_key TEXT PRIMARY KEY,
                    match_count INTEGER NOT NULL,
                    newest_match_id TEXT NOT NULL,
                    data_fingerprint TEXT NOT NULL,
                    stats_vector_json TEXT NOT NULL,
                    ai_summary_json TEXT,
                    ai_model TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL
                )
                """
            )
            # Persistent LLM usage ledger (intentionally exempt from prune_expired()).
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_usage_daily (
                    day_key TEXT NOT NULL,
                    provider_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    requests INTEGER NOT NULL DEFAULT 0,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    thinking_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_usd REAL NOT NULL DEFAULT 0.0,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (day_key, provider_id, model)
                )
                """
            )
            cutoff_day = (pt_now() - timedelta(days=400)).strftime("%Y-%m-%d")
            conn.execute("DELETE FROM llm_usage_daily WHERE day_key < ?", (cutoff_day,))
            conn.commit()
            self.prune_expired()

    def prune_expired(self) -> int:
        """Delete expired cache rows and incrementally reclaim free database pages."""
        now = time.time()
        with self._lock:
            try:
                conn = self._get_conn()
                cur = conn.execute("DELETE FROM cache_entries WHERE expires_at < ?", (now,))
                deleted = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
                if deleted > 0:
                    conn.execute("PRAGMA incremental_vacuum(32)")
                conn.commit()
                return deleted
            except sqlite3.Error:
                return 0

    def get(self, key: str) -> Any | None:
        now = time.time()
        with self._lock:
            try:
                conn = self._get_conn()
                row = conn.execute(
                    "SELECT value_json, expires_at FROM cache_entries WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if not row:
                    return None
                value_json, expires_at = row
                if expires_at < now:
                    conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (key,))
                    conn.commit()
                    return None
                try:
                    return json.loads(value_json)
                except json.JSONDecodeError:
                    conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (key,))
                    conn.commit()
                    return None
            except sqlite3.Error:
                return None

    def set(self, key: str, value: Any, ttl_seconds: int = 3600) -> None:
        now = time.time()
        expires_at = now + ttl_seconds
        payload = json.dumps(value, separators=(",", ":"))
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO cache_entries (cache_key, value_json, expires_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    value_json = excluded.value_json,
                    expires_at = excluded.expires_at,
                    updated_at = excluded.updated_at
                """,
                (key, payload, expires_at, now),
            )
            conn.commit()
            self._write_count += 1
            if self._write_count % 100 == 0:
                self.prune_expired()

    def set_many(self, entries: list[tuple[str, Any, int]]) -> None:
        """Write multiple (key, value, ttl_seconds) entries in one SQLite transaction."""
        if not entries:
            return
        now = time.time()
        rows = [
            (key, json.dumps(value, separators=(",", ":")), now + ttl_seconds, now)
            for key, value, ttl_seconds in entries
        ]
        with self._lock:
            conn = self._get_conn()
            conn.executemany(
                """
                INSERT INTO cache_entries (cache_key, value_json, expires_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    value_json = excluded.value_json,
                    expires_at = excluded.expires_at,
                    updated_at = excluded.updated_at
                """,
                rows,
            )
            conn.commit()
            prev = self._write_count
            self._write_count += len(rows)
            if (prev // 100) != (self._write_count // 100):
                self.prune_expired()

    def delete_prefix(self, prefix: str) -> int:
        with self._lock:
            conn = self._get_conn()
            cur = conn.execute(
                "DELETE FROM cache_entries WHERE cache_key LIKE ?",
                (f"{prefix}%",),
            )
            conn.commit()
            return cur.rowcount

    def upsert_player_matches(
        self,
        player_key: str,
        matches: list[dict[str, Any]],
        max_per_player: int = 200,
    ) -> int:
        """Persist compact extracted match feature rows and retain only the newest max_per_player."""
        if not player_key or not matches:
            return 0
        now = time.time()
        parsed_rows: list[tuple[Any, ...]] = []
        for item in matches:
            if not isinstance(item, dict):
                continue
            match_id = str(item.get("match_id") or "").strip()
            if not match_id:
                continue
            raw_stats = item.get("stats")
            stats_dict = raw_stats if isinstance(raw_stats, dict) else {}
            try:
                stats_json = json.dumps(stats_dict, separators=(",", ":"))
            except (TypeError, ValueError):
                stats_json = "{}"
            parsed_rows.append(
                (
                    player_key,
                    match_id,
                    str(item.get("source") or "riot_api"),
                    int(item.get("queue_id") or 0),
                    int(item.get("game_creation_ms") or 0),
                    int(item.get("game_duration_s") or 0),
                    int(item.get("champion_id") or 0),
                    str(item.get("champion_name") or ""),
                    str(item.get("role") or ""),
                    1 if item.get("win") else 0,
                    stats_json,
                    float(item.get("fetched_at") or now),
                )
            )
        if not parsed_rows:
            return 0

        # Deduplicate within the incoming batch, always preferring riot_api over opgg_mcp.
        # Row tuple layout: (pk, match_id, source, qid, creation_ms, dur_s, champ_id, ...)
        def _same_match(a_ts: int, a_dur: int, b_ts: int, b_dur: int) -> bool:
            return (
                a_ts > 0
                and b_ts > 0
                and a_dur > 0
                and b_dur > 0
                and abs(a_ts - b_ts) <= 120_000
                and abs(a_dur - b_dur) <= 10
            )

        batch_riot_fp: dict[int, list[tuple[int, int]]] = {}
        batch_riot_ids: set[str] = set()
        rows_by_id: dict[str, tuple[Any, ...]] = {}
        for row in parsed_rows:
            mid, src, gc_ms, dur_s, cid = row[1], row[2], row[4], row[5], row[6]
            if src == "riot_api":
                batch_riot_ids.add(mid)
                if cid > 0 and gc_ms > 0 and dur_s > 0:
                    batch_riot_fp.setdefault(cid, []).append((gc_ms, dur_s))
                rows_by_id[mid] = row
        for row in parsed_rows:
            mid, src, gc_ms, dur_s, cid = row[1], row[2], row[4], row[5], row[6]
            if src == "riot_api":
                continue
            if src == "opgg_mcp":
                if mid in batch_riot_ids:
                    continue
                if cid > 0 and any(
                    _same_match(gc_ms, dur_s, r_ts, r_dur)
                    for r_ts, r_dur in batch_riot_fp.get(cid, ())
                ):
                    continue
            elif mid in batch_riot_ids:
                continue
            rows_by_id[mid] = row

        rows = list(rows_by_id.values())
        if not rows:
            return 0
        cap = max(1, int(max_per_player))
        with self._lock:
            try:
                conn = self._get_conn()
                champ_ids = sorted(
                    {
                        r[6]
                        for r in rows
                        if r[2] in {"riot_api", "opgg_mcp"} and r[6] > 0
                    }
                )
                shadowed_opgg_ids: list[str] = []
                existing_riot_ids: set[str] = set()
                existing_riot_fp: dict[int, list[tuple[int, int]]] = {}
                existing_opgg_by_champ: dict[int, list[tuple[str, int, int]]] = {}
                if champ_ids:
                    placeholders = ",".join("?" for _ in champ_ids)
                    ex_rows = conn.execute(
                        f"""
                        SELECT match_id, source, champion_id, game_creation_ms, game_duration_s
                        FROM player_matches
                        WHERE player_key = ?
                          AND source IN ('riot_api', 'opgg_mcp')
                          AND champion_id IN ({placeholders})
                        """,
                        (player_key, *champ_ids),
                    ).fetchall()
                    for ex_mid, ex_src, ex_cid, ex_ts, ex_dur in ex_rows:
                        ex_mid_s = str(ex_mid)
                        ex_cid_i = int(ex_cid or 0)
                        ex_ts_i = int(ex_ts or 0)
                        ex_dur_i = int(ex_dur or 0)
                        if ex_src == "riot_api":
                            existing_riot_ids.add(ex_mid_s)
                            if ex_cid_i > 0 and ex_ts_i > 0 and ex_dur_i > 0:
                                existing_riot_fp.setdefault(ex_cid_i, []).append((ex_ts_i, ex_dur_i))
                        elif ex_src == "opgg_mcp":
                            existing_opgg_by_champ.setdefault(ex_cid_i, []).append(
                                (ex_mid_s, ex_ts_i, ex_dur_i)
                            )

                final_rows: list[tuple[Any, ...]] = []
                for row in rows:
                    mid, src, gc_ms, dur_s, cid = row[1], row[2], row[4], row[5], row[6]
                    if src == "riot_api":
                        if cid > 0 and gc_ms > 0 and dur_s > 0:
                            for ex_mid_s, ex_ts_i, ex_dur_i in existing_opgg_by_champ.get(cid, ()):
                                if ex_mid_s != mid and _same_match(gc_ms, dur_s, ex_ts_i, ex_dur_i):
                                    shadowed_opgg_ids.append(ex_mid_s)
                        final_rows.append(row)
                    elif src == "opgg_mcp":
                        if mid in existing_riot_ids:
                            continue
                        if cid > 0 and any(
                            _same_match(gc_ms, dur_s, r_ts, r_dur)
                            for r_ts, r_dur in existing_riot_fp.get(cid, ())
                        ):
                            continue
                        final_rows.append(row)
                    else:
                        final_rows.append(row)

                if shadowed_opgg_ids:
                    unique_del = list(dict.fromkeys(shadowed_opgg_ids))
                    del_placeholders = ",".join("?" for _ in unique_del)
                    conn.execute(
                        f"DELETE FROM player_matches WHERE player_key = ? AND source = 'opgg_mcp' AND match_id IN ({del_placeholders})",
                        (player_key, *unique_del),
                    )

                upserted = 0
                if final_rows:
                    before = conn.total_changes
                    conn.executemany(
                        """
                        INSERT INTO player_matches (
                            player_key, match_id, source, queue_id, game_creation_ms,
                            game_duration_s, champion_id, champion_name, role, win,
                            stats_json, fetched_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(player_key, match_id) DO UPDATE SET
                            source = excluded.source,
                            queue_id = excluded.queue_id,
                            game_creation_ms = excluded.game_creation_ms,
                            game_duration_s = excluded.game_duration_s,
                            champion_id = excluded.champion_id,
                            champion_name = excluded.champion_name,
                            role = excluded.role,
                            win = excluded.win,
                            stats_json = excluded.stats_json,
                            fetched_at = excluded.fetched_at
                        """,
                        final_rows,
                    )
                    upserted = max(0, conn.total_changes - before)
                conn.execute(
                    """
                    DELETE FROM player_matches
                    WHERE player_key = ?
                      AND match_id NOT IN (
                          SELECT match_id FROM player_matches
                          WHERE player_key = ?
                          ORDER BY game_creation_ms DESC, fetched_at DESC, match_id DESC
                          LIMIT ?
                      )
                    """,
                    (player_key, player_key, cap),
                )
                conn.commit()
                return upserted
            except sqlite3.Error:
                return 0

    def count_player_matches(self, player_key: str) -> int:
        """Return the total number of persisted matches stored for a player."""
        if not player_key:
            return 0
        with self._lock:
            try:
                conn = self._get_conn()
                row = conn.execute(
                    "SELECT COUNT(*) FROM player_matches WHERE player_key = ?",
                    (player_key,),
                ).fetchone()
                return int(row[0]) if row and row[0] is not None else 0
            except sqlite3.Error:
                return 0

    def get_player_match_ids(self, player_key: str) -> set[str]:
        """Return all persisted match IDs stored for a player."""
        if not player_key:
            return set()
        with self._lock:
            try:
                conn = self._get_conn()
                rows = conn.execute(
                    "SELECT match_id FROM player_matches WHERE player_key = ?",
                    (player_key,),
                ).fetchall()
                return {str(r[0]) for r in rows if r and r[0]}
            except sqlite3.Error:
                return set()

    def get_player_matches(self, player_key: str, limit: int = 150) -> list[dict[str, Any]]:
        """Return stored player matches ordered newest-first with decoded stats dicts."""
        if not player_key or limit <= 0:
            return []
        with self._lock:
            try:
                conn = self._get_conn()
                rows = conn.execute(
                    """
                    SELECT match_id, source, queue_id, game_creation_ms, game_duration_s,
                           champion_id, champion_name, role, win, stats_json, fetched_at
                    FROM player_matches
                    WHERE player_key = ?
                    ORDER BY game_creation_ms DESC, fetched_at DESC, match_id DESC
                    LIMIT ?
                    """,
                    (player_key, int(limit)),
                ).fetchall()
            except sqlite3.Error:
                return []
        out: list[dict[str, Any]] = []
        for (
            match_id,
            source,
            queue_id,
            game_creation_ms,
            game_duration_s,
            champion_id,
            champion_name,
            role,
            win,
            stats_json,
            fetched_at,
        ) in rows:
            try:
                parsed_stats = json.loads(stats_json) if stats_json else {}
                if not isinstance(parsed_stats, dict):
                    parsed_stats = {}
            except (TypeError, ValueError, json.JSONDecodeError):
                parsed_stats = {}
            out.append(
                {
                    "match_id": str(match_id),
                    "source": str(source),
                    "queue_id": int(queue_id),
                    "game_creation_ms": int(game_creation_ms),
                    "game_duration_s": int(game_duration_s),
                    "champion_id": int(champion_id),
                    "champion_name": str(champion_name),
                    "role": str(role),
                    "win": bool(win),
                    "stats": parsed_stats,
                    "fetched_at": float(fetched_at),
                }
            )
        return out

    def get_playstyle_cache(self, player_key: str) -> dict[str, Any] | None:
        """Load the persisted playstyle vector and optional AI summary for a player."""
        if not player_key:
            return None
        with self._lock:
            try:
                conn = self._get_conn()
                row = conn.execute(
                    """
                    SELECT player_key, match_count, newest_match_id, data_fingerprint,
                           stats_vector_json, ai_summary_json, ai_model, updated_at
                    FROM player_playstyle_cache
                    WHERE player_key = ?
                    """,
                    (player_key,),
                ).fetchone()
            except sqlite3.Error:
                return None
        if not row:
            return None
        (
            pk,
            match_count,
            newest_match_id,
            data_fingerprint,
            stats_vector_json,
            ai_summary_json,
            ai_model,
            updated_at,
        ) = row
        try:
            stats_vector = json.loads(stats_vector_json) if stats_vector_json else {}
            if not isinstance(stats_vector, dict):
                stats_vector = {}
        except (TypeError, ValueError, json.JSONDecodeError):
            stats_vector = {}
        ai_summary: dict[str, Any] | None = None
        if ai_summary_json:
            try:
                decoded = json.loads(ai_summary_json)
                if isinstance(decoded, dict):
                    ai_summary = decoded
            except (TypeError, ValueError, json.JSONDecodeError):
                ai_summary = None
        return {
            "player_key": str(pk),
            "match_count": int(match_count),
            "newest_match_id": str(newest_match_id),
            "data_fingerprint": str(data_fingerprint),
            "stats_vector": stats_vector,
            "ai_summary": ai_summary,
            "ai_model": str(ai_model or ""),
            "updated_at": float(updated_at),
        }

    def set_playstyle_cache(
        self,
        player_key: str,
        *,
        match_count: int,
        newest_match_id: str,
        data_fingerprint: str,
        stats_vector: dict[str, Any],
        ai_summary: dict[str, Any] | None = None,
        ai_model: str = "",
    ) -> None:
        """Persist the deterministic playstyle vector and explicit AI summary (`None` clears it)."""
        if not player_key:
            return
        now = time.time()
        stats_json = json.dumps(stats_vector if isinstance(stats_vector, dict) else {}, separators=(",", ":"))
        ai_json = (
            json.dumps(ai_summary, separators=(",", ":"))
            if isinstance(ai_summary, dict)
            else None
        )
        with self._lock:
            try:
                conn = self._get_conn()
                conn.execute(
                    """
                    INSERT INTO player_playstyle_cache (
                        player_key, match_count, newest_match_id, data_fingerprint,
                        stats_vector_json, ai_summary_json, ai_model, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(player_key) DO UPDATE SET
                        match_count = excluded.match_count,
                        newest_match_id = excluded.newest_match_id,
                        data_fingerprint = excluded.data_fingerprint,
                        stats_vector_json = excluded.stats_vector_json,
                        ai_summary_json = excluded.ai_summary_json,
                        ai_model = excluded.ai_model,
                        updated_at = excluded.updated_at
                    """,
                    (
                        player_key,
                        int(match_count),
                        str(newest_match_id or ""),
                        str(data_fingerprint or ""),
                        stats_json,
                        ai_json,
                        str(ai_model or ""),
                        now,
                    ),
                )
                conn.commit()
            except sqlite3.Error:
                pass

    def record_llm_usage(
        self,
        provider_id: str,
        model: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thinking_tokens: int = 0,
        total_tokens: int = 0,
        estimated_usd: float = 0.0,
    ) -> None:
        """Upsert persistent daily LLM usage counters keyed by PT day, provider, and model."""
        pid = (provider_id or "").strip()
        if not pid:
            return
        model_key = (model or "").strip() or "unknown"
        day_key, _ = pt_day_month_keys()
        now = time.time()
        in_tok = max(0, int(input_tokens or 0))
        out_tok = max(0, int(output_tokens or 0))
        think_tok = max(0, int(thinking_tokens or 0))
        tot_tok = max(0, int(total_tokens or 0))
        if tot_tok == 0:
            tot_tok = in_tok + out_tok + think_tok
        usd = max(0.0, float(estimated_usd or 0.0))
        with self._lock:
            try:
                conn = self._get_conn()
                conn.execute(
                    """
                    INSERT INTO llm_usage_daily (
                        day_key, provider_id, model, requests, input_tokens,
                        output_tokens, thinking_tokens, total_tokens, estimated_usd, updated_at
                    )
                    VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(day_key, provider_id, model) DO UPDATE SET
                        requests = requests + 1,
                        input_tokens = input_tokens + excluded.input_tokens,
                        output_tokens = output_tokens + excluded.output_tokens,
                        thinking_tokens = thinking_tokens + excluded.thinking_tokens,
                        total_tokens = total_tokens + excluded.total_tokens,
                        estimated_usd = estimated_usd + excluded.estimated_usd,
                        updated_at = excluded.updated_at
                    """,
                    (day_key, pid, model_key, in_tok, out_tok, think_tok, tot_tok, usd, now),
                )
                conn.commit()
            except sqlite3.Error:
                pass

    def get_llm_usage_summary(self, provider_id: str) -> dict[str, Any]:
        """Return persistent daily (PT) and monthly LLM usage totals for a provider."""
        day_key, month_key = pt_day_month_keys()
        empty = {
            "day_key": day_key,
            "month_key": month_key,
            "daily_requests": 0,
            "daily_tokens": 0,
            "daily_usd": 0.0,
            "monthly_requests": 0,
            "monthly_tokens": 0,
            "monthly_usd": 0.0,
        }
        pid = (provider_id or "").strip()
        if not pid:
            return empty
        with self._lock:
            try:
                conn = self._get_conn()
                daily_row = conn.execute(
                    """
                    SELECT COALESCE(SUM(requests), 0),
                           COALESCE(SUM(total_tokens), 0),
                           COALESCE(SUM(estimated_usd), 0.0)
                    FROM llm_usage_daily
                    WHERE provider_id = ? AND day_key = ?
                    """,
                    (pid, day_key),
                ).fetchone()
                monthly_row = conn.execute(
                    """
                    SELECT COALESCE(SUM(requests), 0),
                           COALESCE(SUM(total_tokens), 0),
                           COALESCE(SUM(estimated_usd), 0.0)
                    FROM llm_usage_daily
                    WHERE provider_id = ? AND day_key LIKE ?
                    """,
                    (pid, f"{month_key}-%"),
                ).fetchone()
            except sqlite3.Error:
                return empty
        return {
            "day_key": day_key,
            "month_key": month_key,
            "daily_requests": int(daily_row[0] or 0) if daily_row else 0,
            "daily_tokens": int(daily_row[1] or 0) if daily_row else 0,
            "daily_usd": round(float(daily_row[2] or 0.0), 6) if daily_row else 0.0,
            "monthly_requests": int(monthly_row[0] or 0) if monthly_row else 0,
            "monthly_tokens": int(monthly_row[1] or 0) if monthly_row else 0,
            "monthly_usd": round(float(monthly_row[2] or 0.0), 6) if monthly_row else 0.0,
        }

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except sqlite3.Error:
                    pass
                try:
                    self._conn.execute("PRAGMA optimize")
                except sqlite3.Error:
                    pass
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._conn = None
