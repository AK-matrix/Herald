"""EDGAR-backed implementation of :class:`~herald.repositories.XBRLRepository`.

Resolves a HERALD metric key to an exact value by:

1. Fetching the company's XBRL ``companyfacts`` document (memoised per instance).
2. Trying each candidate us-gaap concept in alias order until one is reported.
3. Selecting the annual fact whose period matches the requested fiscal year,
   preferring the most recently filed value and flagging restatements.

Derived ratios (gross margin, R&D intensity, …) are computed from their
component direct metrics, with a subtraction fallback when a component such as
gross profit is not tagged directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from herald.config import Settings
from herald.ingestion.edgar_client import EdgarClient
from herald.logging import get_logger
from herald.models import FinancialFlag, FinancialResult, PeriodType
from herald.repositories import XBRLRepository
from herald.retrieval.xbrl_concepts import (
    DERIVED_METRICS,
    INSTANT_METRICS,
    get_aliases,
    is_derived,
    metric_unit,
)

logger = get_logger(__name__)

_MIN_ANNUAL_DAYS = 300
_MAX_ANNUAL_DAYS = 400
_XBRL_CONFIDENCE = 0.99


def _parse_date(value: Any) -> date | None:
    """Parse an ISO ``YYYY-MM-DD`` string into a date, or ``None``."""
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class _FactPick:
    """An annual fact selected for a concept and fiscal year."""

    value: float
    period_end: date
    accession: str
    unit_key: str
    filed: str


@dataclass(frozen=True, slots=True)
class _DirectResolution:
    """A resolved direct metric with its provenance."""

    value: float
    concept: str
    period_end: date
    accession: str
    unit_key: str
    restated: bool


def _fact_matches_year(fact: dict[str, Any], fiscal_year: int, instant: bool) -> bool:
    """Return whether an XBRL fact represents the requested annual period."""
    if not str(fact.get("form", "")).startswith("10-K"):
        return False
    if fact.get("fp") != "FY":
        return False
    end = _parse_date(fact.get("end"))
    if end is None or end.year != fiscal_year:
        return False
    if instant:
        return True
    start = _parse_date(fact.get("start"))
    if start is None:
        return False
    return _MIN_ANNUAL_DAYS <= (end - start).days <= _MAX_ANNUAL_DAYS


def _select_annual_fact(
    units: dict[str, list[dict[str, Any]]], fiscal_year: int, instant: bool
) -> tuple[_FactPick | None, bool]:
    """Pick the best annual fact for a concept.

    Returns:
        A tuple of the chosen fact (or ``None``) and a restatement flag that is
        set when the same period was reported with differing values across
        filings.
    """
    best: _FactPick | None = None
    distinct_values: set[float] = set()
    for unit_key, facts in units.items():
        for fact in facts:
            if not _fact_matches_year(fact, fiscal_year, instant):
                continue
            end = _parse_date(fact.get("end"))
            if end is None:
                continue
            value = float(fact["val"])
            distinct_values.add(round(value, 4))
            filed = str(fact.get("filed", ""))
            if best is None or filed > best.filed:
                best = _FactPick(
                    value=value,
                    period_end=end,
                    accession=str(fact.get("accn", "")),
                    unit_key=unit_key,
                    filed=filed,
                )
    return best, len(distinct_values) > 1


class EdgarXBRLRepository(XBRLRepository):
    """XBRL repository backed by the live EDGAR company-facts API."""

    def __init__(self, edgar: EdgarClient, settings: Settings) -> None:
        """Initialise the repository.

        Args:
            edgar: Async EDGAR client used for all network access.
            settings: Application settings.
        """
        self._edgar = edgar
        self._settings = settings
        self._facts_memo: dict[str, tuple[str, dict[str, Any]]] = {}

    async def get_metric(self, ticker: str, metric: str, fiscal_year: int) -> FinancialResult:
        """Resolve a direct or derived metric to an exact XBRL value."""
        if is_derived(metric):
            return await self._compute_derived(ticker, metric, fiscal_year)
        resolution = await self._resolve_direct(ticker, metric, fiscal_year)
        if resolution is None:
            return self._not_found(ticker, metric, fiscal_year)
        flag = FinancialFlag.RESTATEMENT_FOUND if resolution.restated else FinancialFlag.FOUND
        return FinancialResult(
            ticker=ticker.upper(),
            metric=metric,
            value=resolution.value,
            unit=resolution.unit_key,
            period_type=PeriodType.ANNUAL,
            period_end_date=resolution.period_end,
            fiscal_year=fiscal_year,
            source_filing_accession=resolution.accession,
            source_xbrl_concept=resolution.concept,
            confidence=_XBRL_CONFIDENCE,
            flag=flag,
        )

    async def _resolve_direct(
        self, ticker: str, metric: str, fiscal_year: int
    ) -> _DirectResolution | None:
        """Try each alias concept and return the first annual match."""
        _cik, us_gaap = await self._get_facts(ticker)
        instant = metric in INSTANT_METRICS
        for concept in get_aliases(metric):
            node = us_gaap.get(concept)
            if not node:
                continue
            pick, restated = _select_annual_fact(node.get("units", {}), fiscal_year, instant)
            if pick is None:
                continue
            return _DirectResolution(
                value=pick.value,
                concept=concept,
                period_end=pick.period_end,
                accession=pick.accession,
                unit_key=pick.unit_key,
                restated=restated,
            )
        return None

    async def _compute_derived(self, ticker: str, metric: str, fiscal_year: int) -> FinancialResult:
        """Compute a ratio metric from its component direct metrics."""
        spec = DERIVED_METRICS[metric]
        numerator = await self._resolve_numerator(ticker, spec, fiscal_year)
        denominator = await self._resolve_direct(ticker, spec.denominator, fiscal_year)
        if numerator is None or denominator is None or denominator.value == 0:
            return self._not_found(ticker, metric, fiscal_year)
        value = numerator.value / denominator.value * spec.scale
        return FinancialResult(
            ticker=ticker.upper(),
            metric=metric,
            value=value,
            unit=metric_unit(metric).value,
            period_type=PeriodType.ANNUAL,
            period_end_date=denominator.period_end,
            fiscal_year=fiscal_year,
            source_filing_accession=denominator.accession,
            source_xbrl_concept=f"{numerator.concept}/{denominator.concept}",
            confidence=_XBRL_CONFIDENCE,
            flag=FinancialFlag.FOUND,
        )

    async def _resolve_numerator(
        self, ticker: str, spec: Any, fiscal_year: int
    ) -> _DirectResolution | None:
        """Resolve a derived metric's numerator, applying a subtraction fallback."""
        direct = await self._resolve_direct(ticker, spec.numerator, fiscal_year)
        if direct is not None or spec.fallback_numerator is None:
            return direct
        minuend_key, subtrahend_key = spec.fallback_numerator
        minuend = await self._resolve_direct(ticker, minuend_key, fiscal_year)
        subtrahend = await self._resolve_direct(ticker, subtrahend_key, fiscal_year)
        if minuend is None or subtrahend is None:
            return None
        return _DirectResolution(
            value=minuend.value - subtrahend.value,
            concept=f"({minuend.concept}-{subtrahend.concept})",
            period_end=minuend.period_end,
            accession=minuend.accession,
            unit_key=minuend.unit_key,
            restated=minuend.restated or subtrahend.restated,
        )

    async def _get_facts(self, ticker: str) -> tuple[str, dict[str, Any]]:
        """Fetch and memoise the us-gaap facts block for a company."""
        key = ticker.upper()
        if key not in self._facts_memo:
            cik = await self._edgar.get_cik_for_ticker(key)
            document = await self._edgar.get_company_facts(cik)
            us_gaap = document.get("facts", {}).get("us-gaap", {})
            self._facts_memo[key] = (cik, us_gaap)
        return self._facts_memo[key]

    def _not_found(self, ticker: str, metric: str, fiscal_year: int) -> FinancialResult:
        """Build a result signalling the metric is absent from XBRL coverage."""
        logger.info(
            "xbrl.concept_not_found",
            ticker=ticker.upper(),
            metric=metric,
            fiscal_year=fiscal_year,
        )
        return FinancialResult(
            ticker=ticker.upper(),
            metric=metric,
            value=None,
            unit=metric_unit(metric).value,
            period_type=PeriodType.ANNUAL,
            period_end_date=None,
            fiscal_year=fiscal_year,
            source_filing_accession="",
            source_xbrl_concept="",
            confidence=0.0,
            flag=FinancialFlag.CONCEPT_NOT_IN_XBRL,
        )
