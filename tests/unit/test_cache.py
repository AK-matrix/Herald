"""Unit tests for the cache backends."""

from __future__ import annotations

import asyncio
from pathlib import Path

from herald.production.cache import InMemoryCache, SQLiteCache


async def test_in_memory_set_and_get() -> None:
    cache = InMemoryCache()
    await cache.set("k", "v")
    assert await cache.get("k") == "v"
    assert await cache.get("missing") is None


async def test_in_memory_ttl_expiry() -> None:
    cache = InMemoryCache()
    await cache.set("k", "v", ttl_seconds=0.02)
    assert await cache.get("k") == "v"
    await asyncio.sleep(0.03)
    assert await cache.get("k") is None


async def test_sqlite_persists_across_instances(tmp_path: Path) -> None:
    db = tmp_path / "cache.db"
    await SQLiteCache(db).set("aapl:revenue:2023", "383285000000")
    reopened = SQLiteCache(db)
    assert await reopened.get("aapl:revenue:2023") == "383285000000"


async def test_sqlite_upsert_overwrites(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "cache.db")
    await cache.set("k", "old")
    await cache.set("k", "new")
    assert await cache.get("k") == "new"


async def test_sqlite_ttl_expiry(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "cache.db")
    await cache.set("k", "v", ttl_seconds=0.02)
    await asyncio.sleep(0.03)
    assert await cache.get("k") is None
