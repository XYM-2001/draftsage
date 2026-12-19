"""Lightweight local SQLite TTL cache for Riot API, Data Dragon, and OP.GG MCP data."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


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
