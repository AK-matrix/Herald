"""FastAPI application factory for the HERALD API.

Exposes the agent graph over HTTP with a synchronous ``/query`` endpoint and an
SSE ``/query/stream`` endpoint, plus Prometheus metrics at ``/metrics``. The
compiled graph can be injected (for tests) or is built lazily from settings on
first request.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from herald import __version__
from herald.api.routes import router
from herald.config import Settings, get_settings
from herald.logging import configure_logging


def create_app(settings: Settings | None = None, graph: Any | None = None) -> FastAPI:
    """Create the HERALD FastAPI application.

    Args:
        settings: Application settings; loaded from the environment if omitted.
        graph: Optional pre-compiled graph (injected in tests). When omitted the
            graph is built lazily on the first request.

    Returns:
        The configured FastAPI application.
    """
    resolved = settings or get_settings()
    configure_logging(resolved)
    app = FastAPI(title="HERALD", version=__version__)
    app.state.settings = resolved
    app.state.graph = graph
    Instrumentator().instrument(app).expose(app)
    app.include_router(router)
    return app
