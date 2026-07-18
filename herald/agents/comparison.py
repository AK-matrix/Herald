"""Comparison Agent — cross-company / cross-period comparison tables.

The hardest query class: comparing a metric across companies whose fiscal
calendars differ. This agent takes the already-resolved XBRL values from the
Financial agent, groups them by the most widely reported metric, and hands them
to the :class:`~herald.retrieval.entity_resolver.EntityResolver`, which
normalises units and flags period misalignment. It activates only when at least
two companies are present.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from herald.agents.base import Agent, AgentType
from herald.logging import get_logger
from herald.models import FinancialResult
from herald.retrieval.entity_resolver import (
    KNOWN_TICKERS,
    ComparisonInput,
    EntityResolver,
)
from herald.state import HeraldState

logger = get_logger(__name__)

_MIN_COMPANIES = 2


class ComparisonAgent(Agent):
    """Builds a flagged comparison table for multi-company queries."""

    name = AgentType.COMPARISON.value

    def __init__(self, resolver: EntityResolver) -> None:
        """Initialise the agent with a fiscal-calendar entity resolver."""
        self._resolver = resolver

    async def run(self, state: HeraldState) -> dict[str, Any]:
        """Produce a comparison table when the query spans companies."""
        results = [
            r
            for r in state.get("financial_results", [])
            if r.found and r.value is not None and r.ticker in KNOWN_TICKERS
        ]
        if len({r.ticker for r in results}) < _MIN_COMPANIES:
            return {"comparison": None}
        metric = self._dominant_metric(results)
        inputs = [
            ComparisonInput(
                ticker=r.ticker,
                fiscal_year=r.fiscal_year,
                value=r.value,
                unit=r.unit,
                period_end_date=r.period_end_date,
            )
            for r in results
            if r.metric == metric
        ]
        table = self._resolver.build_comparison(metric, inputs)
        logger.info(
            "comparison.completed",
            metric=metric,
            rows=len(table.rows),
            flags=len(table.alignment_flags),
        )
        return {"comparison": table}

    @staticmethod
    def _dominant_metric(results: list[FinancialResult]) -> str:
        """Return the metric reported for the most companies."""
        by_metric: Counter[str] = Counter()
        for result in results:
            by_metric[result.metric] += 1
        return by_metric.most_common(1)[0][0]
