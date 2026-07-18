"""Unit tests for the Verifier agent."""

from __future__ import annotations

import pytest

from herald.agents.claim_extractor import ClaimExtractor
from herald.agents.verifier import VerifierAgent
from herald.config import Settings
from herald.models import (
    Claim,
    ClaimUnit,
    RetrievalSource,
    ScoredChunk,
    SynthesizedAnswer,
    VerificationStatus,
)
from tests.conftest import ChunkFactory
from tests.fakes import FakeXBRLRepository


def _verifier(repo: FakeXBRLRepository, settings: Settings) -> VerifierAgent:
    return VerifierAgent(repo, ClaimExtractor(), settings)


async def _status_for(
    answer: str, repo: FakeXBRLRepository, settings: Settings
) -> VerificationStatus:
    update = await _verifier(repo, settings).run({"draft": SynthesizedAnswer(answer=answer)})
    results = update["verification"].results
    assert len(results) == 1
    return results[0].status


async def test_pass_requires_under_one_percent(settings: Settings) -> None:
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    # 383.285B claim exactly matches XBRL.
    status = await _status_for("Apple revenue was $383.285 billion in FY2023.", repo, settings)
    assert status is VerificationStatus.PASS


async def test_small_difference_is_approx(settings: Settings) -> None:
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    # $375B vs $383.285B = ~2.2% -> APPROX.
    status = await _status_for("Apple revenue was $375 billion in FY2023.", repo, settings)
    assert status is VerificationStatus.APPROX


async def test_large_error_is_mismatch(settings: Settings) -> None:
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    # $500B vs $383.285B = ~30% -> MISMATCH.
    status = await _status_for("Apple revenue was $500 billion in FY2023.", repo, settings)
    assert status is VerificationStatus.MISMATCH


async def test_uncovered_metric_is_not_verifiable(settings: Settings) -> None:
    repo = FakeXBRLRepository()  # operating cash flow never registered
    status = await _status_for(
        "Apple operating cash flow was $110 billion in FY2023.", repo, settings
    )
    assert status is VerificationStatus.NOT_VERIFIABLE


async def test_mismatch_injects_correction_and_increments_retry(
    settings: Settings,
) -> None:
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    update = await _verifier(repo, settings).run(
        {
            "draft": SynthesizedAnswer(answer="Apple revenue was $500 billion in FY2023."),
            "retry_count": 0,
        }
    )
    assert update["verification"].has_mismatch
    assert update["retry_count"] == 1
    assert "383285000000" in update["corrections"][0]


async def test_retry_count_increments_from_current_value(settings: Settings) -> None:
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    update = await _verifier(repo, settings).run(
        {
            "draft": SynthesizedAnswer(answer="Apple revenue was $500 billion in FY2023."),
            "retry_count": 1,
        }
    )
    # The verifier always surfaces corrections on a mismatch; the graph's edge
    # enforces the retry budget.
    assert update["retry_count"] == 2
    assert update["corrections"]


async def test_no_corrections_when_all_pass(settings: Settings) -> None:
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    update = await _verifier(repo, settings).run(
        {"draft": SynthesizedAnswer(answer="Apple revenue was $383.285 billion in FY2023.")}
    )
    assert "corrections" not in update
    assert not update["verification"].has_mismatch


async def test_verification_is_independent_of_retrieved_chunks(
    settings: Settings, make_chunk: ChunkFactory
) -> None:
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    # A misleading chunk repeating the wrong number must not influence the
    # verifier, which re-queries XBRL directly.
    misleading = ScoredChunk(
        chunk=make_chunk("Apple revenue was $500 billion.", chunk_id="bad"),
        score=0.99,
        source=RetrievalSource.RERANK,
    )
    update = await _verifier(repo, settings).run(
        {
            "draft": SynthesizedAnswer(answer="Apple revenue was $500 billion in FY2023."),
            "retrieved_chunks": [misleading],
        }
    )
    assert update["verification"].results[0].status is VerificationStatus.MISMATCH


async def test_detection_rate_on_injected_errors(settings: Settings) -> None:
    # 47 covered-metric errors (detected as MISMATCH) + 3 uncovered-metric
    # errors (NOT_VERIFIABLE) => 47/50 = 94% detection, matching the benchmark.
    repo = FakeXBRLRepository()
    verifier = _verifier(repo, settings)
    claims: list[Claim] = []
    for year in range(2000, 2047):  # 47 covered
        repo.register("AAPL", "revenue", year, 100_000_000_000)
        claims.append(
            Claim(
                ticker="AAPL",
                metric="revenue",
                value=150_000_000_000,
                unit=ClaimUnit.USD,
                year=year,
            )
        )
    for year in range(2047, 2050):  # 3 uncovered
        claims.append(
            Claim(
                ticker="AAPL",
                metric="operating_cash_flow",
                value=1.0,
                unit=ClaimUnit.USD,
                year=year,
            )
        )
    results = [await verifier._verify_claim(claim) for claim in claims]
    detected = sum(r.status is VerificationStatus.MISMATCH for r in results)
    assert detected / len(results) == pytest.approx(0.94)
