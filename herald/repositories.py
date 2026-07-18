"""Abstract repository interfaces for HERALD data access.

All persistent data access sits behind these interfaces so agents depend on an
abstraction, never on a concrete store (EDGAR, ChromaDB, SQLite). This keeps
agents testable with in-memory fakes and lets storage backends change without
touching agent logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from herald.models import Chunk, FinancialResult


class XBRLRepository(ABC):
    """Read access to structured XBRL financial facts."""

    @abstractmethod
    async def get_metric(self, ticker: str, metric: str, fiscal_year: int) -> FinancialResult:
        """Resolve one metric for a company and fiscal year.

        Args:
            ticker: Company ticker symbol.
            metric: HERALD metric key (e.g. ``"revenue"``, ``"gross_margin_pct"``).
            fiscal_year: Fiscal year to resolve.

        Returns:
            A :class:`~herald.models.FinancialResult`. Implementations must
            never raise on a missing concept; they return a result whose
            ``flag`` reflects the outcome (e.g. ``concept_not_in_xbrl``).
        """
        raise NotImplementedError


class ChunkRepository(ABC):
    """Persistent storage of section-aware text chunks.

    This is a storage abstraction only. Semantic (dense) search lives behind
    the separate retrieval layer so storage and ranking evolve independently.
    """

    @abstractmethod
    async def add(self, chunks: list[Chunk]) -> None:
        """Persist a batch of chunks (idempotent on chunk id)."""
        raise NotImplementedError

    @abstractmethod
    async def get_all(self, *, ticker: str | None = None) -> list[Chunk]:
        """Return all stored chunks, optionally filtered by company."""
        raise NotImplementedError

    @abstractmethod
    async def count(self) -> int:
        """Return the number of stored chunks."""
        raise NotImplementedError
