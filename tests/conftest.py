"""Shared pytest fixtures for the HERALD test suite."""

from __future__ import annotations

import pytest

from herald.config import Environment, Settings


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
