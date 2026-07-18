"""Cross-company entity resolution and fiscal-calendar normalisation.

Comparing "FY2023" across companies is a trap: Apple's FY2023 ends in September,
Microsoft's in June, Google's in December. Naively lining up the ``2023`` label
compares periods offset by months. This module normalises units to millions of
USD, aligns each company's fiscal year to its true period end, and flags
comparisons whose periods are far enough apart to be misleading.

The fiscal-year-end table is approximate (used only for the misalignment flag);
the authoritative period-end date always comes from XBRL.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date

from herald.models import ComparisonRow, ComparisonTable

# Company reference data for the 25-company corpus: fiscal-year-end month.
FISCAL_YEAR_END_MONTH: dict[str, int] = {
    # Tech
    "AAPL": 9,
    "MSFT": 6,
    "GOOGL": 12,
    "META": 12,
    "AMZN": 12,
    "NVDA": 1,
    "CRM": 1,
    "ADBE": 11,
    "INTC": 12,
    "CSCO": 7,
    # Finance
    "JPM": 12,
    "GS": 12,
    "BAC": 12,
    "WFC": 12,
    "MS": 12,
    # Industrial
    "BA": 12,
    "GE": 12,
    "CAT": 12,
    "HON": 12,
    "MMM": 12,
    # Healthcare
    "JNJ": 12,
    "UNH": 12,
    "PFE": 12,
    "MRK": 12,
    "LLY": 12,
}

# Common-name to ticker map used by the query router for entity detection.
COMPANY_NAMES: dict[str, str] = {
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "meta": "META",
    "facebook": "META",
    "amazon": "AMZN",
    "nvidia": "NVDA",
    "salesforce": "CRM",
    "adobe": "ADBE",
    "intel": "INTC",
    "cisco": "CSCO",
    "jpmorgan": "JPM",
    "goldman sachs": "GS",
    "bank of america": "BAC",
    "wells fargo": "WFC",
    "morgan stanley": "MS",
    "boeing": "BA",
    "general electric": "GE",
    "caterpillar": "CAT",
    "honeywell": "HON",
    "johnson & johnson": "JNJ",
    "unitedhealth": "UNH",
    "pfizer": "PFE",
    "merck": "MRK",
    "eli lilly": "LLY",
}

KNOWN_TICKERS: frozenset[str] = frozenset(FISCAL_YEAR_END_MONTH)

_DEFAULT_MISALIGNMENT_MONTHS = 3
_USD_TO_MILLIONS = 1_000_000.0


@dataclass(frozen=True, slots=True)
class AlignedPeriod:
    """A company's fiscal year aligned to its true period end."""

    ticker: str
    fiscal_year: int
    fiscal_year_end_month: int
    period_end_date: date
    calendar_year: int


@dataclass(frozen=True, slots=True)
class ComparisonInput:
    """One (company, period, value) cell to place in a comparison table."""

    ticker: str
    fiscal_year: int
    value: float | None
    unit: str
    period_end_date: date | None = None
    definition_flags: list[str] = field(default_factory=list)


def _month_gap(a: int, b: int) -> int:
    """Circular distance between two calendar months (0-6)."""
    diff = abs(a - b)
    return min(diff, 12 - diff)


class EntityResolver:
    """Aligns fiscal calendars and builds flagged comparison tables."""

    def __init__(self, misalignment_threshold_months: int = _DEFAULT_MISALIGNMENT_MONTHS) -> None:
        """Initialise the resolver.

        Args:
            misalignment_threshold_months: Minimum period-end gap (in months)
                between companies that triggers a misleading-comparison flag.
        """
        self._threshold = misalignment_threshold_months

    def fiscal_year_end_month(self, ticker: str) -> int:
        """Return a company's fiscal-year-end month.

        Raises:
            KeyError: If the ticker is not in the reference corpus.
        """
        return FISCAL_YEAR_END_MONTH[ticker.upper()]

    def align(self, ticker: str, fiscal_year: int) -> AlignedPeriod:
        """Align a fiscal year to the company's true period-end date."""
        symbol = ticker.upper()
        month = self.fiscal_year_end_month(symbol)
        last_day = calendar.monthrange(fiscal_year, month)[1]
        period_end = date(fiscal_year, month, last_day)
        return AlignedPeriod(
            ticker=symbol,
            fiscal_year=fiscal_year,
            fiscal_year_end_month=month,
            period_end_date=period_end,
            calendar_year=period_end.year,
        )

    def build_comparison(self, metric: str, inputs: list[ComparisonInput]) -> ComparisonTable:
        """Assemble a normalised, flagged comparison table.

        Args:
            metric: The metric being compared.
            inputs: One entry per (company, period) cell.

        Returns:
            A :class:`~herald.models.ComparisonTable` with values normalised to
            millions of USD and alignment flags where fiscal periods diverge.
        """
        rows: list[ComparisonRow] = []
        months: dict[str, int] = {}
        for item in inputs:
            aligned = self.align(item.ticker, item.fiscal_year)
            months[aligned.ticker] = aligned.fiscal_year_end_month
            value, unit = self._normalise(item.value, item.unit)
            rows.append(
                ComparisonRow(
                    ticker=aligned.ticker,
                    metric=metric,
                    fiscal_year=item.fiscal_year,
                    period_end_date=item.period_end_date or aligned.period_end_date,
                    value=value,
                    unit=unit,
                    flags=list(item.definition_flags),
                )
            )
        return ComparisonTable(
            metric=metric, rows=rows, alignment_flags=self._alignment_flags(months)
        )

    @staticmethod
    def _normalise(value: float | None, unit: str) -> tuple[float | None, str]:
        """Normalise absolute-dollar values to millions of USD."""
        if value is None:
            return None, unit
        if unit.upper() == "USD":
            return value / _USD_TO_MILLIONS, "USD_millions"
        return value, unit

    def _alignment_flags(self, months: dict[str, int]) -> list[str]:
        """Flag comparisons whose fiscal periods are too far apart."""
        distinct = set(months.values())
        if len(distinct) <= 1:
            return []
        max_gap = max(_month_gap(a, b) for a in distinct for b in distinct)
        if max_gap < self._threshold:
            return []
        described = ", ".join(
            f"{ticker} (FYE {calendar.month_abbr[month]})" for ticker, month in months.items()
        )
        return [
            f"fiscal year-ends differ by up to {max_gap} months across companies "
            f"({described}); period-aligned comparison may be misleading"
        ]
