"""Unit tests for XBRL concept resolution and the EDGAR XBRL repository."""

from __future__ import annotations

from typing import Any

import pytest

from herald.config import Settings
from herald.models import ClaimUnit, FinancialFlag
from herald.retrieval.xbrl_client import EdgarXBRLRepository
from herald.retrieval.xbrl_concepts import (
    get_aliases,
    is_derived,
    is_known_metric,
    metric_unit,
)

# --- concept table -----------------------------------------------------------


def test_revenue_aliases_are_ordered_most_specific_first() -> None:
    aliases = get_aliases("revenue")
    assert aliases[0] == "RevenueFromContractWithCustomerExcludingAssessedTax"
    assert "Revenues" in aliases
    assert "SalesRevenueNet" in aliases


def test_derived_metric_detection_and_units() -> None:
    assert is_derived("gross_margin_pct")
    assert not is_derived("revenue")
    assert metric_unit("gross_margin_pct") is ClaimUnit.PCT
    assert metric_unit("revenue") is ClaimUnit.USD
    assert metric_unit("eps_diluted") is ClaimUnit.USD_PER_SHARE


def test_unknown_metric_is_not_known() -> None:
    assert is_known_metric("revenue")
    assert not is_known_metric("customer_churn_rate")


# --- repository resolution ---------------------------------------------------


class _FakeEdgar:
    """Minimal duck-typed stand-in for EdgarClient returning canned facts."""

    def __init__(self, cik: str, document: dict[str, Any]) -> None:
        self._cik = cik
        self._document = document

    async def get_cik_for_ticker(self, ticker: str) -> str:
        return self._cik

    async def get_company_facts(self, cik: str) -> dict[str, Any]:
        return self._document


def _duration_fact(
    *, start: str, end: str, val: float, fy: int, accn: str, filed: str
) -> dict[str, Any]:
    return {
        "start": start,
        "end": end,
        "val": val,
        "fy": fy,
        "fp": "FY",
        "form": "10-K",
        "accn": accn,
        "filed": filed,
    }


def _company_facts(concepts: dict[str, tuple[str, list[dict[str, Any]]]]) -> dict[str, Any]:
    us_gaap = {
        name: {"label": name, "units": {unit: facts}} for name, (unit, facts) in concepts.items()
    }
    return {"facts": {"us-gaap": us_gaap}}


def _apple_facts() -> dict[str, Any]:
    return _company_facts(
        {
            "RevenueFromContractWithCustomerExcludingAssessedTax": (
                "USD",
                [
                    _duration_fact(
                        start="2022-09-25",
                        end="2023-09-30",
                        val=383_285_000_000,
                        fy=2023,
                        accn="0000320193-23-000106",
                        filed="2023-11-03",
                    ),
                    _duration_fact(
                        start="2021-09-26",
                        end="2022-09-24",
                        val=394_328_000_000,
                        fy=2022,
                        accn="0000320193-22-000108",
                        filed="2022-10-28",
                    ),
                ],
            ),
            "CostOfGoodsAndServicesSold": (
                "USD",
                [
                    _duration_fact(
                        start="2022-09-25",
                        end="2023-09-30",
                        val=214_137_000_000,
                        fy=2023,
                        accn="0000320193-23-000106",
                        filed="2023-11-03",
                    )
                ],
            ),
            "GrossProfit": (
                "USD",
                [
                    _duration_fact(
                        start="2022-09-25",
                        end="2023-09-30",
                        val=169_148_000_000,
                        fy=2023,
                        accn="0000320193-23-000106",
                        filed="2023-11-03",
                    )
                ],
            ),
        }
    )


@pytest.fixture
def apple_repo(settings: Settings) -> EdgarXBRLRepository:
    edgar = _FakeEdgar("0000320193", _apple_facts())
    return EdgarXBRLRepository(edgar, settings)  # type: ignore[arg-type]


async def test_apple_fy2023_revenue_is_exact(apple_repo: EdgarXBRLRepository) -> None:
    result = await apple_repo.get_metric("AAPL", "revenue", 2023)
    assert result.found
    assert result.value == 383_285_000_000
    assert result.flag is FinancialFlag.FOUND
    assert result.confidence == 0.99
    assert result.source_xbrl_concept == ("RevenueFromContractWithCustomerExcludingAssessedTax")
    assert result.period_end_date is not None
    assert result.period_end_date.year == 2023


async def test_selects_correct_year_among_multiple(
    apple_repo: EdgarXBRLRepository,
) -> None:
    result = await apple_repo.get_metric("AAPL", "revenue", 2022)
    assert result.value == 394_328_000_000
    assert result.period_end_date is not None
    assert result.period_end_date.year == 2022


async def test_derived_gross_margin_is_computed(
    apple_repo: EdgarXBRLRepository,
) -> None:
    result = await apple_repo.get_metric("AAPL", "gross_margin_pct", 2023)
    assert result.found
    assert result.unit == "pct"
    assert result.value == pytest.approx(44.13, abs=0.01)


async def test_alias_fallback_to_second_concept(settings: Settings) -> None:
    # Company reports under "Revenues" (2nd alias), not the primary tag.
    facts = _company_facts(
        {
            "Revenues": (
                "USD",
                [
                    _duration_fact(
                        start="2022-01-01",
                        end="2022-12-31",
                        val=282_836_000_000,
                        fy=2022,
                        accn="0001652044-23-000016",
                        filed="2023-02-03",
                    )
                ],
            )
        }
    )
    repo = EdgarXBRLRepository(_FakeEdgar("0001652044", facts), settings)  # type: ignore[arg-type]
    result = await repo.get_metric("GOOGL", "revenue", 2022)
    assert result.value == 282_836_000_000
    assert result.source_xbrl_concept == "Revenues"


async def test_missing_metric_returns_concept_not_in_xbrl(
    apple_repo: EdgarXBRLRepository,
) -> None:
    result = await apple_repo.get_metric("AAPL", "operating_cash_flow", 2023)
    assert result.value is None
    assert result.flag is FinancialFlag.CONCEPT_NOT_IN_XBRL
    assert result.confidence == 0.0


async def test_restatement_is_flagged(settings: Settings) -> None:
    facts = _company_facts(
        {
            "NetIncomeLoss": (
                "USD",
                [
                    _duration_fact(
                        start="2021-01-01",
                        end="2021-12-31",
                        val=100_000_000,
                        fy=2021,
                        accn="orig-21",
                        filed="2022-02-01",
                    ),
                    _duration_fact(
                        start="2021-01-01",
                        end="2021-12-31",
                        val=95_000_000,
                        fy=2021,
                        accn="restate-22",
                        filed="2023-02-01",
                    ),
                ],
            )
        }
    )
    repo = EdgarXBRLRepository(_FakeEdgar("0000000001", facts), settings)  # type: ignore[arg-type]
    result = await repo.get_metric("XYZ", "net_income", 2021)
    assert result.flag is FinancialFlag.RESTATEMENT_FOUND
    assert result.value == 95_000_000  # most recently filed value wins
