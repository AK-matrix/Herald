"""Async token-bucket rate limiter.

Used by the EDGAR client and filing fetcher to stay within SEC's published
10 requests/second limit. A token bucket (rather than a fixed sleep) allows
short bursts up to the bucket capacity while enforcing the average rate.
"""

from __future__ import annotations

import asyncio
from time import monotonic


class AsyncTokenBucket:
    """A coroutine-safe token bucket.

    Tokens refill continuously at ``rate_per_sec``. :meth:`acquire` blocks the
    caller until the requested number of tokens is available, so N concurrent
    callers are serialised to the configured rate without busy-waiting.
    """

    def __init__(self, rate_per_sec: float, capacity: float | None = None) -> None:
        """Initialise the bucket.

        Args:
            rate_per_sec: Sustained token refill rate.
            capacity: Maximum burst size. Defaults to ``rate_per_sec`` (one
                second of burst).

        Raises:
            ValueError: If ``rate_per_sec`` is not positive.
        """
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be positive")
        self._rate = rate_per_sec
        self._capacity = capacity if capacity is not None else rate_per_sec
        self._tokens = self._capacity
        self._updated = monotonic()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        """Add tokens accrued since the last update (caller holds the lock)."""
        now = monotonic()
        elapsed = now - self._updated
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._updated = now

    async def acquire(self, tokens: float = 1.0) -> None:
        """Block until ``tokens`` are available, then consume them.

        Args:
            tokens: Number of tokens to consume (default one request).

        Raises:
            ValueError: If ``tokens`` exceeds the bucket capacity, which could
                never be satisfied.
        """
        if tokens > self._capacity:
            raise ValueError("requested tokens exceed bucket capacity")
        while True:
            async with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                wait_seconds = (tokens - self._tokens) / self._rate
            await asyncio.sleep(wait_seconds)
