"""Verifier Agent — independent numerical verification against XBRL.

This is the production-engineering core of HERALD. After synthesis, the Verifier
extracts every numerical claim from the *draft answer text* and re-queries EDGAR
XBRL for each one **independently** — it deliberately never reads
``retrieved_chunks``. If the Synthesizer used a slightly wrong number from a
retrieved passage, showing that same passage to a checker would not catch the
error; only going back to the ground-truth source does.

Verification bands (relative difference against the XBRL value):

* ``PASS``            < 1%
* ``APPROX``          1%-5% (rounding / minor definitional difference)
* ``MISMATCH``        > 5%   (correction injected, re-synthesis triggered)
* ``NOT_VERIFIABLE``  metric absent from XBRL coverage
"""

from __future__ import annotations

from typing import Any

from herald.agents.base import Agent, AgentType
from herald.agents.claim_extractor import ClaimExtractor
from herald.config import Settings
from herald.exceptions import EdgarError, XBRLError
from herald.logging import get_logger
from herald.models import (
    Claim,
    SynthesizedAnswer,
    VerificationReport,
    VerificationResult,
    VerificationStatus,
)
from herald.repositories import XBRLRepository
from herald.state import HeraldState

logger = get_logger(__name__)


class VerifierAgent(Agent):
    """Re-verifies the draft's numbers against XBRL with independent context."""

    name = AgentType.VERIFIER.value

    def __init__(self, xbrl: XBRLRepository, extractor: ClaimExtractor, settings: Settings) -> None:
        """Initialise the agent.

        Args:
            xbrl: Repository re-queried independently for each claim.
            extractor: Numerical claim extractor.
            settings: Supplies verification thresholds and retry budget.
        """
        self._xbrl = xbrl
        self._extractor = extractor
        self._settings = settings

    async def run(self, state: HeraldState) -> dict[str, Any]:
        """Verify every numerical claim in the draft and manage the retry loop.

        Note: this method reads only ``draft`` (the answer text). It never reads
        ``retrieved_chunks`` — verification must be independent of the evidence
        the Synthesizer used.
        """
        draft = state.get("draft")
        if draft is None:
            return {"verification": VerificationReport()}
        claims = self._extract_claims(draft, state)
        results = [await self._verify_claim(claim) for claim in claims]
        report = VerificationReport(results=results)
        logger.info(
            "verifier.completed",
            claims=len(results),
            mismatches=len(report.mismatches),
        )
        return self._build_update(report, state)

    def _extract_claims(self, draft: SynthesizedAnswer, state: HeraldState) -> list[Claim]:
        """Extract claims from the draft text using plan defaults for scope."""
        default_ticker, default_year = self._defaults(state)
        return self._extractor.extract(
            draft.answer, default_ticker=default_ticker, default_year=default_year
        )

    async def _verify_claim(self, claim: Claim) -> VerificationResult:
        """Independently re-query XBRL and classify the claim."""
        try:
            result = await self._xbrl.get_metric(claim.ticker, claim.metric, claim.year)
        except (EdgarError, XBRLError):
            return VerificationResult(
                claim=claim,
                status=VerificationStatus.NOT_VERIFIABLE,
                note="XBRL re-query failed",
            )
        if not result.found or result.value is None or result.value == 0:
            return VerificationResult(
                claim=claim,
                status=VerificationStatus.NOT_VERIFIABLE,
                xbrl_concept=result.source_xbrl_concept or None,
                note=f"metric not in XBRL coverage (flag={result.flag.value})",
            )
        relative = abs(claim.value - result.value) / abs(result.value)
        return VerificationResult(
            claim=claim,
            status=self._classify(relative),
            xbrl_value=result.value,
            xbrl_concept=result.source_xbrl_concept,
            relative_difference=relative,
        )

    def _classify(self, relative: float) -> VerificationStatus:
        """Map a relative difference to a verification band."""
        if relative < self._settings.verify_pass_threshold:
            return VerificationStatus.PASS
        if relative < self._settings.verify_approx_threshold:
            return VerificationStatus.APPROX
        return VerificationStatus.MISMATCH

    def _build_update(self, report: VerificationReport, state: HeraldState) -> dict[str, Any]:
        """Return the state update, injecting corrections on any mismatch.

        The retry budget is enforced by the graph's conditional edge, not here;
        this agent always surfaces corrections for a mismatch so a re-synthesis
        (if the graph allows one) has the ground-truth values to work from.
        """
        update: dict[str, Any] = {"verification": report}
        if report.has_mismatch:
            update["corrections"] = [self._correction(r) for r in report.mismatches]
            update["retry_count"] = state.get("retry_count", 0) + 1
        return update

    @staticmethod
    def _correction(result: VerificationResult) -> str:
        """Build a correction instruction for the Synthesizer."""
        claim = result.claim
        return (
            f"{claim.ticker} {claim.metric} FY{claim.year} is {result.xbrl_value} "
            f"(XBRL concept {result.xbrl_concept}), not {claim.value}. "
            f"Use the XBRL value verbatim."
        )

    @staticmethod
    def _defaults(state: HeraldState) -> tuple[str | None, int | None]:
        """Derive default ticker/year from the plan's first sub-question."""
        plan = state.get("plan")
        if plan is None or not plan.sub_questions:
            return None, None
        sub = plan.sub_questions[0]
        ticker = sub.target_companies[0] if sub.target_companies else None
        year = sub.target_years[0] if sub.target_years else None
        return ticker, year
