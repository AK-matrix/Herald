"""Unit tests for the async circuit breaker."""

from __future__ import annotations

import asyncio

import pytest

from herald.exceptions import CircuitBreakerOpenError
from herald.production.circuit_breaker import (
    CircuitBreaker,
    CircuitState,
    circuit_breaker,
)


async def test_trips_open_after_threshold() -> None:
    @circuit_breaker("edgar", failure_threshold=3, reset_timeout=60.0)
    async def boom() -> None:
        raise ValueError("upstream error")

    for _ in range(3):
        with pytest.raises(ValueError, match="upstream error"):
            await boom()
    assert boom.breaker.state is CircuitState.OPEN  # type: ignore[attr-defined]
    with pytest.raises(CircuitBreakerOpenError, match="edgar"):
        await boom()


async def test_half_open_success_closes_breaker() -> None:
    calls = {"n": 0}

    async def flaky() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("first call fails")
        return "ok"

    breaker = CircuitBreaker("llm", failure_threshold=1, reset_timeout=0.05)
    with pytest.raises(ValueError):
        await breaker.call(flaky)
    assert breaker.state is CircuitState.OPEN

    await asyncio.sleep(0.06)
    assert breaker.state is CircuitState.HALF_OPEN

    assert await breaker.call(flaky) == "ok"
    assert breaker.state is CircuitState.CLOSED


async def test_half_open_failure_reopens() -> None:
    async def boom() -> None:
        raise ValueError("still failing")

    breaker = CircuitBreaker("edgar", failure_threshold=1, reset_timeout=0.05)
    with pytest.raises(ValueError):
        await breaker.call(boom)
    await asyncio.sleep(0.06)
    assert breaker.state is CircuitState.HALF_OPEN
    with pytest.raises(ValueError):
        await breaker.call(boom)
    assert breaker.state is CircuitState.OPEN


async def test_slow_call_counts_as_failure() -> None:
    async def slow() -> str:
        await asyncio.sleep(0.03)
        return "ok"

    breaker = CircuitBreaker(
        "edgar", failure_threshold=1, reset_timeout=60.0, slow_call_timeout=0.01
    )
    assert await breaker.call(slow) == "ok"  # value still returned
    assert breaker.state is CircuitState.OPEN  # but the slow call tripped it


async def test_success_resets_failure_count() -> None:
    calls = {"n": 0}

    async def sometimes() -> str:
        calls["n"] += 1
        if calls["n"] in (1, 2):
            raise ValueError("early failures")
        return "ok"

    breaker = CircuitBreaker("edgar", failure_threshold=3, reset_timeout=60.0)
    for _ in range(2):
        with pytest.raises(ValueError):
            await breaker.call(sometimes)
    assert await breaker.call(sometimes) == "ok"
    assert breaker.state is CircuitState.CLOSED
