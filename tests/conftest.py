"""Shared pytest fixtures for the HERALD test suite."""

from __future__ import annotations

import os
from collections.abc import Callable

# Disable ChromaDB outbound telemetry for the whole test session before any test
# module imports chromadb, so tests never block on a telemetry network call.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import pytest

from herald.config import Environment, Settings
from herald.models import Chunk, SectionId


@pytest.fixture
def settings() -> Settings:
    """Return deterministic settings for tests.

    A high EDGAR rate limit keeps rate-limited code paths fast, and explicit
    dummy keys avoid any dependence on a developer's local ``.env``.
    """
    return Settings(
        env=Environment.DEVELOPMENT,
        edgar_rate_limit_per_sec=1000.0,
        _env_file=None,  # type: ignore[call-arg]
    )


ChunkFactory = Callable[..., Chunk]


@pytest.fixture
def make_chunk() -> ChunkFactory:
    """Return a factory that builds :class:`Chunk` objects for tests."""

    def _make(
        text: str,
        *,
        chunk_id: str = "chunk-0",
        ticker: str = "AAPL",
        fiscal_year: int = 2023,
        section: SectionId = SectionId.ITEM_7,
    ) -> Chunk:
        return Chunk(
            id=chunk_id,
            filing_accession="0000320193-23-000106",
            ticker=ticker,
            fiscal_year=fiscal_year,
            section=section,
            text=text,
            char_start=0,
            char_end=len(text),
            token_count=len(text.split()),
        )

    return _make
