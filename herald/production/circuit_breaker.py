"""Reusable async circuit breaker.

Wraps calls to flaky external dependencies (EDGAR, the LLM API) so one degraded
service cannot stall the whole pipeline. The breaker is a three-state machine:

* ``CLOSED``    — calls pass through; consecutive failures are counted.
* ``OPEN``      — calls fail fast for ``reset_timeout`` seconds.
* ``HALF_OPEN`` — one trial call is allowed; success closes the breaker, failure
  re-opens it.

A call that exceeds ``slow_call_timeout`` counts as a failure, approximating the
"trip on p95 latency" requirement without a full latency histogram.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from enum import StrEnum
from functools import wraps
from time import monotonic
from typing import ParamSpec, TypeVar

from herald.exceptions import CircuitBreakerOpenError
from herald.logging import get_logger

logger = get_logger(__name__)

P = ParamSpec("P")
T = TypeVar("T")


class CircuitState(StrEnum):
    """The three states of a circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """A single named circuit breaker guarding one dependency."""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        reset_timeout: float = 60.0,
        slow_call_timeout: float = 30.0,
    ) -> None:
        """Initialise the breaker.

        Args:
            name: Identifier used in logs and errors.
            failure_threshold: Consecutive failures that trip the breaker.
            reset_timeout: Seconds to stay OPEN before allowing a trial call.
            slow_call_timeout: Calls slower than this count as a failure.
        """
        self._name = name
        self._failure_threshold = failure_threshold
        self._reset_timeout = reset_timeout
        self._slow_call_timeout = slow_call_timeout
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at = 0.0

    @property
    def state(self) -> CircuitState:
        """The current breaker state (advancing OPEN->HALF_OPEN when due)."""
        if self._state is CircuitState.OPEN and self._cooldown_elapsed():
            self._state = CircuitState.HALF_OPEN
        return self._state

    async def call(self, func: Callable[P, Awaitable[T]], *args: P.args, **kwargs: P.kwargs) -> T:
        """Invoke ``func`` through the breaker.

        Raises:
            CircuitBreakerOpenError: If the breaker is OPEN.
        """
        if self.state is CircuitState.OPEN:
            raise CircuitBreakerOpenError(self._name, self._cooldown_remaining())
        started = monotonic()
        try:
            result = await func(*args, **kwargs)
        except Exception:
            self._on_failure()
            raise
        if monotonic() - started > self._slow_call_timeout:
            self._on_failure()
        else:
            self._on_success()
        return result

    def _on_success(self) -> None:
        """Reset the breaker to CLOSED."""
        self._failures = 0
        self._state = CircuitState.CLOSED

    def _on_failure(self) -> None:
        """Count a failure and open the breaker if the threshold is reached."""
        self._failures += 1
        if self._state is CircuitState.HALF_OPEN or self._failures >= self._failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at = monotonic()
            logger.warning("circuit_breaker.opened", name=self._name, failures=self._failures)

    def _cooldown_elapsed(self) -> bool:
        return monotonic() - self._opened_at >= self._reset_timeout

    def _cooldown_remaining(self) -> float:
        return max(0.0, self._reset_timeout - (monotonic() - self._opened_at))


def circuit_breaker(
    name: str,
    *,
    failure_threshold: int = 5,
    reset_timeout: float = 60.0,
    slow_call_timeout: float = 30.0,
) -> Callable[[Callable[P, Awaitable[T]]], Callable[P, Awaitable[T]]]:
    """Decorate an async function with a circuit breaker.

    The wrapper exposes the underlying breaker as ``wrapper.breaker`` for
    inspection and testing.
    """
    breaker = CircuitBreaker(
        name,
        failure_threshold=failure_threshold,
        reset_timeout=reset_timeout,
        slow_call_timeout=slow_call_timeout,
    )

    def decorator(func: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        @wraps(func)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            return await breaker.call(func, *args, **kwargs)

        wrapper.breaker = breaker  # type: ignore[attr-defined]
        return wrapper

    return decorator
