"""Structured logging configuration built on ``structlog``.

Development renders human-friendly coloured output; production emits JSON lines
suitable for ingestion by a log aggregator. Call :func:`configure_logging`
once at process start, then obtain loggers via :func:`get_logger`.
"""

from __future__ import annotations

import logging
import sys

import structlog

from herald.config import Settings

_SHARED_PROCESSORS: list[structlog.typing.Processor] = [
    structlog.contextvars.merge_contextvars,
    structlog.processors.add_log_level,
    structlog.processors.StackInfoRenderer(),
    structlog.processors.TimeStamper(fmt="iso", utc=True),
]


def configure_logging(settings: Settings) -> None:
    """Configure ``structlog`` and the stdlib root logger.

    Args:
        settings: Application settings; ``env`` selects the renderer and
            ``log_level`` sets the threshold.
    """
    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer()
        if settings.is_production
        else structlog.dev.ConsoleRenderer(colors=True)
    )

    structlog.configure(
        processors=[*_SHARED_PROCESSORS, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelName(settings.log_level)
        ),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound structured logger.

    Args:
        name: Logger name, conventionally the module ``__name__``.

    Returns:
        A structlog bound logger.
    """
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
