"""Unit tests for fiscal-calendar entity resolution."""

from __future__ import annotations

from datetime import date

import pytest

from herald.retrieval.entity_resolver import ComparisonInput, EntityResolver


@pytest.fixture
def resolver() -> EntityResolver:
    return EntityResolver()


def test_apple_fy2023_aligns_to_september(resolver: EntityResolver) -> None:
    aligned = resolver.align("AAPL", 2023)
    assert aligned.fiscal_year_end_month == 9
    assert aligned.period_end_date == date(2023, 9, 30)
    assert aligned.calendar_year == 2023


def test_microsoft_fy2023_aligns_to_june(resolver: EntityResolver) -> None:
    aligned = resolver.align("MSFT", 2023)
    assert aligned.fiscal_year_end_month == 6
    assert aligned.period_end_date == date(2023, 6, 30)
    assert aligned.calendar_year == 2023


def test_comparison_table_has_correct_periods_and_flag(
    resolver: EntityResolver,
) -> None:
    table = resolver.build_comparison(
        "revenue",
        [
            ComparisonInput("AAPL", 2023, 383_285_000_000, "USD"),
            ComparisonInput("MSFT", 2023, 211_915_000_000, "USD"),
            ComparisonInput("GOOGL", 2023, 307_394_000_000, "USD"),
        ],
    )
    periods = {row.ticker: row.period_end_date for row in table.rows}
    assert periods["AAPL"] == date(2023, 9, 30)
    assert periods["MSFT"] == date(2023, 6, 30)
    assert periods["GOOGL"] == date(2023, 12, 31)
    # Sep/Jun/Dec ends span 6 months -> misalignment flagged.
    assert table.alignment_flags
    assert "misleading" in table.alignment_flags[0]


def test_values_normalised_to_millions(resolver: EntityResolver) -> None:
    table = resolver.build_comparison(
        "revenue", [ComparisonInput("AAPL", 2023, 383_285_000_000, "USD")]
    )
    row = table.rows[0]
    assert row.value == pytest.approx(383_285.0)
    assert row.unit == "USD_millions"


def test_aligned_companies_have_no_flag(resolver: EntityResolver) -> None:
    # JPM and GS both end in December -> aligned, no flag.
    table = resolver.build_comparison(
        "revenue",
        [
            ComparisonInput("JPM", 2023, 100.0, "USD_millions"),
            ComparisonInput("GS", 2023, 90.0, "USD_millions"),
        ],
    )
    assert table.alignment_flags == []
