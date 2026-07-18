"""Unit tests for the Confidence Scorer and its structural signals."""

from __future__ import annotations

import pytest

from herald.agents.confidence import (
    ConfidenceScorer,
    decomposition_completeness,
    source_coverage,
    verification_rate,
)
from herald.models import (
    Claim,
    ClaimUnit,
    Complexity,
    ExecutionPlan,
    RetrievalSource,
    RetrievalStrategy,
    RetrievalType,
    ScoredChunk,
    SectionId,
    SourceRef,
    SubQuestion,
    SynthesizedAnswer,
    VerificationReport,
    VerificationResult,
    VerificationStatus,
)
from tests.conftest import ChunkFactory


def _report(*statuses: VerificationStatus) -> VerificationReport:
    results = [
        VerificationResult(
            claim=Claim(ticker="AAPL", metric="revenue", value=1.0, unit=ClaimUnit.USD, year=2023),
            status=status,
        )
        for status in statuses
    ]
    return VerificationReport(results=results)


def test_verification_rate_counts_pass_and_approx() -> None:
    report = _report(
        VerificationStatus.PASS, VerificationStatus.APPROX, VerificationStatus.MISMATCH
    )
    assert verification_rate(report) == pytest.approx(2 / 3)


def test_verification_rate_ignores_not_verifiable() -> None:
    report = _report(VerificationStatus.PASS, VerificationStatus.NOT_VERIFIABLE)
    assert verification_rate(report) == 1.0  # 1 verified / 1 checkable


def test_verification_rate_defaults_to_one_without_claims() -> None:
    assert verification_rate(None) == 1.0
    assert verification_rate(VerificationReport()) == 1.0


def test_source_coverage_ratio() -> None:
    draft = SynthesizedAnswer(
        answer="First sentence. Second sentence.",
        sources_used=[
            SourceRef(
                chunk_id="c1",
                ticker="AAPL",
                fiscal_year=2023,
                section=SectionId.ITEM_7,
                snippet="x",
            )
        ],
    )
    assert source_coverage(draft) == pytest.approx(0.5)  # 1 source / 2 sentences


def test_decomposition_completeness_full() -> None:
    plan = ExecutionPlan(
        sub_questions=[
            SubQuestion(
                id="q1",
                question="rev",
                retrieval_type=RetrievalType.XBRL_STRUCTURED,
                is_numerical=True,
            ),
            SubQuestion(
                id="q2", question="risks", retrieval_type=RetrievalType.HYBRID, is_numerical=False
            ),
        ],
        dependency_graph={},
        retrieval_strategy=RetrievalStrategy.FINANCIAL_PRIMARY,
        estimated_complexity=Complexity.MULTI_HOP,
    )
    # Numerical answered handled by the run() path; here just check the shape.
    assert decomposition_completeness(plan, [], []) == pytest.approx(0.0)


async def test_run_produces_weighted_and_uncalibrated_score(
    make_chunk: ChunkFactory,
) -> None:
    chunk = ScoredChunk(
        chunk=make_chunk("evidence", chunk_id="c1"), score=2.0, source=RetrievalSource.RERANK
    )
    state = {
        "verification": _report(VerificationStatus.PASS),
        "draft": SynthesizedAnswer(answer="One sentence."),
        "retrieved_chunks": [chunk],
        "plan": None,
        "financial_results": [],
    }
    update = await ConfidenceScorer().run(state)
    breakdown = update["confidence"]
    assert 0.0 <= breakdown.raw_score <= 1.0
    assert breakdown.calibrated_score == breakdown.raw_score  # no calibrator


async def test_run_applies_calibrator() -> None:
    class _FixedCalibrator:
        def calibrate(self, raw_score: float) -> float:
            return 0.9

    state = {
        "verification": _report(VerificationStatus.PASS),
        "draft": SynthesizedAnswer(answer="One sentence."),
        "retrieved_chunks": [],
        "plan": None,
        "financial_results": [],
    }
    update = await ConfidenceScorer(_FixedCalibrator()).run(state)
    assert update["confidence"].calibrated_score == pytest.approx(0.9)
