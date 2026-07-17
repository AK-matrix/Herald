"""Unit tests for the async token-bucket rate limiter."""

from __future__ import annotations

import asyncio
from time import monotonic

import pytest

from herald.production.rate_limiter import AsyncTokenBucket


async def test_acquire_within_capacity_is_immediate() -> None:
    bucket = AsyncTokenBucket(rate_per_sec=10.0, capacity=5.0)
    start = monotonic()
    for _ in range(5):
        await bucket.acquire()
    assert monotonic() - start < 0.05


async def test_acquire_beyond_capacity_blocks_for_refill() -> None:
    # Capacity 2, rate 20/s => the 3rd token must wait ~1/20s = 0.05s.
    bucket = AsyncTokenBucket(rate_per_sec=20.0, capacity=2.0)
    await bucket.acquire()
    await bucket.acquire()
    start = monotonic()
    await bucket.acquire()
    assert monotonic() - start >= 0.03


async def test_concurrent_callers_are_serialised_to_rate() -> None:
    bucket = AsyncTokenBucket(rate_per_sec=50.0, capacity=1.0)
    start = monotonic()
    await asyncio.gather(*(bucket.acquire() for _ in range(5)))
    # 5 tokens at 50/s with capacity 1 => at least 4 refills ~= 0.08s.
    assert monotonic() - start >= 0.05


def test_invalid_rate_rejected() -> None:
    with pytest.raises(ValueError, match="rate_per_sec must be positive"):
        AsyncTokenBucket(rate_per_sec=0.0)


async def test_requesting_more_than_capacity_rejected() -> None:
    bucket = AsyncTokenBucket(rate_per_sec=10.0, capacity=2.0)
    with pytest.raises(ValueError, match="exceed bucket capacity"):
        await bucket.acquire(tokens=3.0)
