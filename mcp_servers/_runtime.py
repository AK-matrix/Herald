"""Shared bootstrap helpers for the MCP servers."""

from __future__ import annotations

from herald.config import Settings, get_settings
from herald.logging import configure_logging


def bootstrap() -> Settings:
    """Load settings and configure logging for an MCP server process."""
    settings = get_settings()
    configure_logging(settings)
    return settings
