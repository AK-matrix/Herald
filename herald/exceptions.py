"""Custom exception hierarchy for HERALD.

All errors raised by HERALD subsystems inherit from :class:`HeraldError`, so
callers can catch the whole family with a single ``except HeraldError`` while
still being able to discriminate specific failure modes.
"""

from __future__ import annotations


class HeraldError(Exception):
    """Base class for every error raised inside HERALD."""


class ConfigurationError(HeraldError):
    """Raised when required configuration is missing or invalid."""


class IngestionError(HeraldError):
    """Raised when a filing cannot be fetched, parsed, or chunked."""


class EdgarError(IngestionError):
    """Raised when an EDGAR API request fails after all retries."""


class SectionParseError(IngestionError):
    """Raised when a 10-K cannot be split into its canonical sections."""


class XBRLError(HeraldError):
    """Raised when structured XBRL data cannot be retrieved or resolved."""


class RetrievalError(HeraldError):
    """Raised when a retrieval stage (BM25, dense, rerank) fails."""


class RoutingError(HeraldError):
    """Raised when the query router cannot classify a query."""


class AgentError(HeraldError):
    """Base class for agent-level failures inside the LangGraph DAG."""


class PlanningError(AgentError):
    """Raised when the Planner cannot produce a valid execution plan."""


class SynthesisError(AgentError):
    """Raised when the Synthesizer cannot produce a structured answer."""


class VerificationError(AgentError):
    """Raised when the Verifier's claim-extraction pipeline fails.

    Note: a *failed verification* (a MISMATCH) is a normal result, not an
    error. This exception is reserved for the pipeline itself breaking.
    """


class CalibrationError(HeraldError):
    """Raised when the confidence calibrator is used before it is fitted."""


class CircuitBreakerOpenError(HeraldError):
    """Raised when a call is attempted through an open circuit breaker."""

    def __init__(self, name: str, cooldown_remaining: float) -> None:
        self.name = name
        self.cooldown_remaining = cooldown_remaining
        super().__init__(
            f"Circuit breaker {name!r} is OPEN; retry in "
            f"{cooldown_remaining:.1f}s"
        )
