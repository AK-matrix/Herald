"""Tiered caching backends.

Different data has different cache semantics (see ADR/README): immutable XBRL
values, embeddings, and section parses belong in a persistent store, while LLM
syntheses are session-scoped and verification is never cached. This module
provides the backends; callers choose which to use per tier.

* :class:`InMemoryCache`  — process-local, TTL-aware (tests, session scope).
* :class:`SQLiteCache`    — persistent key-value for immutable data.

Blocking SQLite I/O is offloaded to a worker thread so the event loop is never
blocked.
"""

from __future__ import annotations

import asyncio
import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path
from time import monotonic


class CacheBackend(ABC):
    """An async string key-value cache."""

    @abstractmethod
    async def get(self, key: str) -> str | None:
        """Return the cached value for ``key``, or ``None`` if absent/expired."""
        raise NotImplementedError

    @abstractmethod
    async def set(self, key: str, value: str, *, ttl_seconds: float | None = None) -> None:
        """Store ``value`` under ``key`` with an optional time-to-live."""
        raise NotImplementedError


class InMemoryCache(CacheBackend):
    """A process-local TTL cache."""

    def __init__(self) -> None:
        self._store: dict[str, tuple[str, float | None]] = {}

    async def get(self, key: str) -> str | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if expires_at is not None and monotonic() >= expires_at:
            del self._store[key]
            return None
        return value

    async def set(self, key: str, value: str, *, ttl_seconds: float | None = None) -> None:
        expires_at = monotonic() + ttl_seconds if ttl_seconds is not None else None
        self._store[key] = (value, expires_at)


class SQLiteCache(CacheBackend):
    """A persistent SQLite-backed key-value cache for immutable data."""

    def __init__(self, db_path: str | Path) -> None:
        """Initialise the cache, creating the table if needed."""
        self._path = str(db_path)
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS cache "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL, expires_at REAL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    async def get(self, key: str) -> str | None:
        return await asyncio.to_thread(self._get_sync, key)

    async def set(self, key: str, value: str, *, ttl_seconds: float | None = None) -> None:
        expires_at = monotonic() + ttl_seconds if ttl_seconds is not None else None
        await asyncio.to_thread(self._set_sync, key, value, expires_at)

    def _get_sync(self, key: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value, expires_at FROM cache WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        value, expires_at = row
        if expires_at is not None and monotonic() >= expires_at:
            return None
        return str(value)

    def _set_sync(self, key: str, value: str, expires_at: float | None) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO cache (key, value, expires_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "expires_at = excluded.expires_at",
                (key, value, expires_at),
            )
            connection.commit()
