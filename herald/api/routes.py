"""HTTP routes for the HERALD API."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from herald.api.streaming import stream_query_events
from herald.graph import build_graph
from herald.models import KeyFigure, SourceRef, VerificationStatus
from herald.state import HeraldState

router = APIRouter()


class QueryRequest(BaseModel):
    """A question to answer over the filing corpus."""

    query: str = Field(min_length=1)


class VerificationSummary(BaseModel):
    """Counts of verification outcomes for the answer's numerical claims."""

    total: int = 0
    passed: int = 0
    approx: int = 0
    mismatch: int = 0
    not_verifiable: int = 0


class QueryResponse(BaseModel):
    """A structured, verified, confidence-scored answer."""

    query_id: str
    answer: str
    confidence: float | None = None
    key_figures: list[KeyFigure] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    verification: VerificationSummary = Field(default_factory=VerificationSummary)
    retries: int = 0


async def get_graph(request: Request) -> Any:
    """Return the compiled graph, building it lazily on first use."""
    if request.app.state.graph is None:
        request.app.state.graph = build_graph(request.app.state.settings)
    return request.app.state.graph


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, graph: Any = Depends(get_graph)) -> QueryResponse:
    """Answer a query and return the full structured result."""
    query_id = str(uuid.uuid4())
    state: HeraldState = await graph.ainvoke({"query": request.query, "query_id": query_id})
    return _build_response(query_id, state)


@router.post("/query/stream")
async def query_stream(
    request: QueryRequest, graph: Any = Depends(get_graph)
) -> EventSourceResponse:
    """Answer a query, streaming each agent's result as a Server-Sent Event."""
    query_id = str(uuid.uuid4())
    return EventSourceResponse(stream_query_events(graph, request.query, query_id))


def _build_response(query_id: str, state: HeraldState) -> QueryResponse:
    """Assemble the API response from the final graph state."""
    draft = state.get("draft")
    confidence = state.get("confidence")
    verification = state.get("verification")
    summary = VerificationSummary()
    if verification is not None:
        summary = VerificationSummary(
            total=len(verification.results),
            passed=_count(verification, VerificationStatus.PASS),
            approx=_count(verification, VerificationStatus.APPROX),
            mismatch=_count(verification, VerificationStatus.MISMATCH),
            not_verifiable=_count(verification, VerificationStatus.NOT_VERIFIABLE),
        )
    return QueryResponse(
        query_id=query_id,
        answer=draft.answer if draft is not None else "",
        confidence=confidence.calibrated_score if confidence is not None else None,
        key_figures=draft.key_figures if draft is not None else [],
        sources=draft.sources_used if draft is not None else [],
        gaps=draft.gaps if draft is not None else [],
        verification=summary,
        retries=state.get("retry_count", 0),
    )


def _count(verification: Any, status: VerificationStatus) -> int:
    return sum(result.status is status for result in verification.results)
