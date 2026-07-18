"""Confidence Scorer — calibrated P(answer correct) from structural signals.

The score is computed from four measurable signals, never from an LLM's
self-assessment:

* ``verification_rate``          (0.40) — share of claims that passed XBRL checks
* ``source_coverage``            (0.30) — share of answer sentences with a citation
* ``retrieval_signal_strength``  (0.20) — mean reranker score of the top chunks
* ``decomposition_completeness`` (0.10) — share of sub-questions with evidence

The weighted raw score is passed through an optional :class:`Calibrator`
(fitted with isotonic regression in the evaluation harness) so the reported
number is an empirically calibrated probability, not just a heuristic.
"""

from __future__ import annotations

import math
import re
from typing import Any, Protocol

from herald.agents.base import Agent, AgentType
from herald.logging import get_logger
from herald.models import (
    ConfidenceBreakdown,
    ExecutionPlan,
    FinancialResult,
    ScoredChunk,
    SynthesizedAnswer,
    VerificationReport,
)
from herald.state import HeraldState

logger = get_logger(__name__)

_WEIGHTS = {
    "verification_rate": 0.40,
    "source_coverage": 0.30,
    "retrieval_signal_strength": 0.20,
    "decomposition_completeness": 0.10,
}
_TOP_CHUNKS = 8
_SENTENCE_SPLIT = re.compile(r"[.!?]+")


class Calibrator(Protocol):
    """Maps a raw confidence score to a calibrated probability."""

    def calibrate(self, raw_score: float) -> float:
        """Return the calibrated probability for a raw score."""
        ...


def _clamp(value: float) -> float:
    """Clamp a value to the unit interval."""
    return max(0.0, min(1.0, value))


def verification_rate(report: VerificationReport | None) -> float:
    """Share of checkable claims that passed at PASS or APPROX tolerance."""
    if report is None or report.checkable_count == 0:
        return 1.0  # no numbers to get wrong
    return report.verified_count / report.checkable_count


def source_coverage(draft: SynthesizedAnswer | None) -> float:
    """Fraction of answer sentences with at least one supporting citation."""
    if draft is None or not draft.answer.strip():
        return 0.0
    sentences = [s for s in _SENTENCE_SPLIT.split(draft.answer) if s.strip()]
    if not sentences:
        return 0.0
    return _clamp(len(draft.sources_used) / len(sentences))


def retrieval_signal_strength(chunks: list[ScoredChunk]) -> float:
    """Mean logistic-squashed reranker score of the top chunks."""
    if not chunks:
        return 0.0
    top = chunks[:_TOP_CHUNKS]
    return sum(1.0 / (1.0 + math.exp(-c.score)) for c in top) / len(top)


def decomposition_completeness(
    plan: ExecutionPlan | None,
    financial: list[FinancialResult],
    chunks: list[ScoredChunk],
) -> float:
    """Fraction of sub-questions that produced supporting evidence."""
    if plan is None or plan.sub_question_count == 0:
        return 1.0 if (financial or chunks) else 0.0
    numerical = [s for s in plan.sub_questions if s.is_numerical]
    text = [s for s in plan.sub_questions if not s.is_numerical]
    answered_numerical = min(len(numerical), sum(r.found for r in financial))
    answered_text = len(text) if chunks else 0
    return _clamp((answered_numerical + answered_text) / plan.sub_question_count)


class ConfidenceScorer(Agent):
    """Computes a calibrated confidence score for the final answer."""

    name = AgentType.CONFIDENCE.value

    def __init__(self, calibrator: Calibrator | None = None) -> None:
        """Initialise the scorer.

        Args:
            calibrator: Optional fitted calibrator; when omitted the raw score
                is reported unchanged.
        """
        self._calibrator = calibrator

    async def run(self, state: HeraldState) -> dict[str, Any]:
        """Compute the confidence breakdown from the accumulated state."""
        signals = {
            "verification_rate": verification_rate(state.get("verification")),
            "source_coverage": source_coverage(state.get("draft")),
            "retrieval_signal_strength": retrieval_signal_strength(
                state.get("retrieved_chunks", [])
            ),
            "decomposition_completeness": decomposition_completeness(
                state.get("plan"),
                state.get("financial_results", []),
                state.get("retrieved_chunks", []),
            ),
        }
        raw = _clamp(sum(_WEIGHTS[name] * value for name, value in signals.items()))
        calibrated = self._calibrator.calibrate(raw) if self._calibrator else raw
        breakdown = ConfidenceBreakdown(
            **signals, raw_score=raw, calibrated_score=_clamp(calibrated)
        )
        logger.info("confidence.completed", raw=round(raw, 3), calibrated=round(calibrated, 3))
        return {"confidence": breakdown}
