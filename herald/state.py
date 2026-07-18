"""The shared LangGraph state passed between agent nodes.

``HeraldState`` is a ``TypedDict`` because that is LangGraph's native state
container and the shape LangGraph merges partial node updates into. It is an
internal orchestration channel, not a public data contract — every *payload* it
carries (plan, results, answer, verification, confidence) is a Pydantic model
defined in :mod:`herald.models`.

Keys are written by at most one node per super-step, so no custom reducers are
required: the Planner writes ``plan``; the Financial and Text Analyst branches
write ``financial_results`` and ``retrieved_chunks`` respectively; the
Synthesizer writes ``draft``; and so on.
"""

from __future__ import annotations

from typing import TypedDict

from herald.models import (
    AgentTiming,
    ComparisonTable,
    ConfidenceBreakdown,
    ExecutionPlan,
    FinancialResult,
    ScoredChunk,
    SynthesizedAnswer,
    VerificationReport,
)


class HeraldState(TypedDict, total=False):
    """Mutable state threaded through the agent DAG.

    ``total=False`` so nodes contribute only the keys they own.
    """

    query: str
    query_id: str
    plan: ExecutionPlan
    financial_results: list[FinancialResult]
    retrieved_chunks: list[ScoredChunk]
    comparison: ComparisonTable | None
    draft: SynthesizedAnswer
    verification: VerificationReport
    corrections: list[str]
    retry_count: int
    confidence: ConfidenceBreakdown
    final_answer: SynthesizedAnswer
    timings: list[AgentTiming]
    error: str | None
