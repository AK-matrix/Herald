"""Server-Sent Events streaming of per-agent partial results.

Streaming is not cosmetic: for a multi-second Tier 2 query the analyst sees the
financial numbers arrive within a few seconds — while the text analysis is still
running — and can catch a bad plan decomposition early and cancel. Each agent
node emits an SSE event as it completes, using LangGraph's ``astream`` update
stream.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel

from herald.logging import get_logger

logger = get_logger(__name__)


def _jsonable(value: Any) -> Any:
    """Recursively convert Pydantic models and containers to JSON-ready data."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


async def stream_query_events(
    graph: Any, query: str, query_id: str
) -> AsyncIterator[dict[str, str]]:
    """Yield SSE events (``event``/``data`` dicts) as each agent completes.

    Args:
        graph: The compiled LangGraph.
        query: The user's query.
        query_id: Correlation id for the run.

    Yields:
        Dicts shaped for :class:`sse_starlette.EventSourceResponse`.
    """
    yield {"event": "start", "data": json.dumps({"query_id": query_id, "query": query})}
    try:
        async for chunk in graph.astream(
            {"query": query, "query_id": query_id}, stream_mode="updates"
        ):
            for node, update in chunk.items():
                yield {
                    "event": node,
                    "data": json.dumps({"node": node, "update": _jsonable(update)}),
                }
    except Exception as exc:  # surface failures to the client as an event
        logger.error("stream.failed", query_id=query_id, error=str(exc))
        yield {"event": "error", "data": json.dumps({"error": str(exc)})}
        return
    yield {"event": "done", "data": json.dumps({"query_id": query_id})}
