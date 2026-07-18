"""XBRL concept alias tables and derived-metric definitions.

The same economic quantity is tagged under different US-GAAP concepts across
companies (revenue alone has four common tags). HERALD maps a stable internal
*metric key* to an **ordered** tuple of candidate concepts; the Financial Agent
tries each in order and takes the first that the company actually reports.

Ratios such as gross margin are not tagged directly in XBRL — they are declared
here as :class:`DerivedMetric` computed from two direct metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

from herald.models import ClaimUnit

# Direct metrics: internal key -> ordered candidate us-gaap concepts.
# Order matters: the most specific / most common tag comes first.
CONCEPT_ALIASES: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ),
    "cost_of_revenue": (
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsSold",
    ),
    "gross_profit": ("GrossProfit",),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "research_and_development": ("ResearchAndDevelopmentExpense",),
    "total_assets": ("Assets",),
    "total_liabilities": ("Liabilities",),
    "stockholders_equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "cash_and_equivalents": ("CashAndCashEquivalentsAtCarryingValue",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "eps_basic": ("EarningsPerShareBasic",),
    "eps_diluted": ("EarningsPerShareDiluted",),
}

# Concepts reported as a point-in-time balance (no period start), so annual
# selection matches on the period-end year rather than a full-year duration.
INSTANT_METRICS: frozenset[str] = frozenset(
    {
        "total_assets",
        "total_liabilities",
        "stockholders_equity",
        "cash_and_equivalents",
    }
)

# Per-share concepts are reported in the ``USD/shares`` unit rather than ``USD``.
PER_SHARE_METRICS: frozenset[str] = frozenset({"eps_basic", "eps_diluted"})


@dataclass(frozen=True, slots=True)
class DerivedMetric:
    """A ratio computed from two direct metrics.

    Attributes:
        numerator: Direct metric key used as the numerator.
        denominator: Direct metric key used as the denominator.
        scale: Multiplier applied to the ratio (100 to express a percentage).
        unit: Reporting unit of the resulting value.
        fallback_numerator: Optional ``(minuend, subtrahend)`` pair used to
            reconstruct the numerator when it is not directly tagged (e.g.
            gross profit = revenue - cost of revenue).
    """

    numerator: str
    denominator: str
    scale: float
    unit: ClaimUnit
    fallback_numerator: tuple[str, str] | None = None


DERIVED_METRICS: dict[str, DerivedMetric] = {
    "gross_margin_pct": DerivedMetric(
        numerator="gross_profit",
        denominator="revenue",
        scale=100.0,
        unit=ClaimUnit.PCT,
        fallback_numerator=("revenue", "cost_of_revenue"),
    ),
    "operating_margin_pct": DerivedMetric(
        numerator="operating_income",
        denominator="revenue",
        scale=100.0,
        unit=ClaimUnit.PCT,
    ),
    "net_margin_pct": DerivedMetric(
        numerator="net_income",
        denominator="revenue",
        scale=100.0,
        unit=ClaimUnit.PCT,
    ),
    "rd_intensity_pct": DerivedMetric(
        numerator="research_and_development",
        denominator="revenue",
        scale=100.0,
        unit=ClaimUnit.PCT,
    ),
}


def is_derived(metric: str) -> bool:
    """Return whether ``metric`` is a computed ratio rather than a direct tag."""
    return metric in DERIVED_METRICS


def get_aliases(metric: str) -> tuple[str, ...]:
    """Return the ordered concept aliases for a direct metric.

    Args:
        metric: Direct metric key.

    Returns:
        Ordered tuple of candidate us-gaap concepts, or an empty tuple if the
        metric is unknown.
    """
    return CONCEPT_ALIASES.get(metric, ())


def metric_unit(metric: str) -> ClaimUnit:
    """Return the natural unit for a metric key."""
    if metric in DERIVED_METRICS:
        return DERIVED_METRICS[metric].unit
    if metric in PER_SHARE_METRICS:
        return ClaimUnit.USD_PER_SHARE
    return ClaimUnit.USD


def is_known_metric(metric: str) -> bool:
    """Return whether HERALD can attempt to resolve ``metric`` from XBRL."""
    return metric in CONCEPT_ALIASES or metric in DERIVED_METRICS


def known_metrics() -> list[str]:
    """Return the sorted list of metric keys HERALD can resolve from XBRL."""
    return sorted(set(CONCEPT_ALIASES) | set(DERIVED_METRICS))
