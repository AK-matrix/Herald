"""Unit tests for the Comparison agent."""

from __future__ import annotations

from datetime import date

from herald.agents.comparison import ComparisonAgent
from herald.models import FinancialFlag, FinancialResult, PeriodType
from herald.retrieval.entity_resolver import EntityResolver


def _result(
    ticker: str, metric: str, value: float | None, *, year: int = 2023, found: bool = True
) -> FinancialResult:
    return FinancialResult(
        ticker=ticker,
        metric=metric,
        value=value,
        unit="USD",
        period_type=PeriodType.ANNUAL,
        period_end_date=date(year, 12, 31) if found else None,
        fiscal_year=year,
        source_filing_accession="acc" if found else "",
        source_xbrl_concept="us-gaap:Revenues" if found else "",
        confidence=0.99 if found else 0.0,
        flag=FinancialFlag.FOUND if found else FinancialFlag.CONCEPT_NOT_IN_XBRL,
    )


def _agent() -> ComparisonAgent:
    return ComparisonAgent(EntityResolver())


async def test_builds_table_for_two_companies() -> None:
    state = {
        "financial_results": [
            _result("MSFT", "revenue", 211_915_000_000),
            _result("GOOGL", "revenue", 307_394_000_000),
        ]
    }
    update = await _agent().run(state)
    table = update["comparison"]
    assert table is not None
    assert table.metric == "revenue"
    assert {row.ticker for row in table.rows} == {"MSFT", "GOOGL"}


async def test_single_company_yields_no_table() -> None:
    state = {"financial_results": [_result("AAPL", "revenue", 383_285_000_000)]}
    update = await _agent().run(state)
    assert update["comparison"] is None


async def test_misaligned_calendars_are_flagged() -> None:
    state = {
        "financial_results": [
            _result("AAPL", "revenue", 383_285_000_000),  # FYE September
            _result("MSFT", "revenue", 211_915_000_000),  # FYE June
        ]
    }
    update = await _agent().run(state)
    assert update["comparison"].alignment_flags


async def test_ignores_not_found_and_unknown_tickers() -> None:
    state = {
        "financial_results": [
            _result("AAPL", "revenue", 383_285_000_000),
            _result("MSFT", "revenue", None, found=False),
        ]
    }
    # Only one usable company -> no comparison.
    update = await _agent().run(state)
    assert update["comparison"] is None
