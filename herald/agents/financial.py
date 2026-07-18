"""Financial Agent — structured numerical retrieval from XBRL.

Walks the execution plan's numerical sub-questions and resolves each
(company, metric, year) triple through the :class:`~herald.repositories.XBRLRepository`,
which handles concept-alias fallback and derived ratios. The agent never reads
text for numbers; a metric absent from XBRL comes back flagged so the
Synthesizer can acknowledge the data-coverage boundary instead of guessing.
"""

from __future__ import annotations

from typing import Any

from herald.agents.base import Agent, AgentType
from herald.exceptions import EdgarError, XBRLError
from herald.logging import get_logger
from herald.models import (
    ExecutionPlan,
    FinancialFlag,
    FinancialResult,
    PeriodType,
    RetrievalType,
)
from herald.repositories import XBRLRepository
from herald.retrieval.query_router import QueryRouter
from herald.retrieval.xbrl_concepts import is_known_metric, metric_unit
from herald.state import HeraldState

logger = get_logger(__name__)

_NUMERICAL_TYPES = frozenset({RetrievalType.XBRL_STRUCTURED, RetrievalType.HYBRID})


class FinancialAgent(Agent):
    """Resolves the plan's numerical sub-questions to exact XBRL facts."""

    name = AgentType.FINANCIAL.value

    def __init__(self, xbrl: XBRLRepository, router: QueryRouter) -> None:
        """Initialise the agent.

        Args:
            xbrl: Repository providing exact XBRL values.
            router: Used to infer metric/company/year when a sub-question omits
                them.
        """
        self._xbrl = xbrl
        self._router = router

    async def run(self, state: HeraldState) -> dict[str, Any]:
        """Resolve every numerical task in the plan."""
        plan = state.get("plan")
        if plan is None:
            return {"financial_results": []}
        tasks = self._collect_tasks(plan)
        results = [await self._resolve(ticker, metric, year) for ticker, metric, year in tasks]
        logger.info("financial.completed", tasks=len(tasks), resolved=sum(r.found for r in results))
        return {"financial_results": results}

    def _collect_tasks(self, plan: ExecutionPlan) -> list[tuple[str, str, int]]:
        """Expand numerical sub-questions into unique (ticker, metric, year) triples."""
        tasks: dict[tuple[str, str, int], None] = {}
        for sub in plan.sub_questions:
            if sub.retrieval_type not in _NUMERICAL_TYPES and not sub.is_numerical:
                continue
            routed = self._router.route(sub.question)
            metric = self._pick_metric(sub.xbrl_concept_hint, routed.metric)
            if metric is None:
                continue
            companies = sub.target_companies or routed.companies
            years = sub.target_years or routed.years
            for ticker in companies:
                for year in years:
                    tasks[(ticker.upper(), metric, year)] = None
        return list(tasks)

    @staticmethod
    def _pick_metric(hint: str | None, routed_metric: str | None) -> str | None:
        """Prefer a valid concept hint, else the router-detected metric."""
        if hint is not None and is_known_metric(hint):
            return hint
        if routed_metric is not None and is_known_metric(routed_metric):
            return routed_metric
        return None

    async def _resolve(self, ticker: str, metric: str, year: int) -> FinancialResult:
        """Resolve one metric, converting fetch errors into a flagged result."""
        try:
            return await self._xbrl.get_metric(ticker, metric, year)
        except (EdgarError, XBRLError) as exc:
            logger.warning(
                "financial.resolve_failed",
                ticker=ticker,
                metric=metric,
                year=year,
                error=str(exc),
            )
            return FinancialResult(
                ticker=ticker,
                metric=metric,
                value=None,
                unit=metric_unit(metric).value,
                period_type=PeriodType.ANNUAL,
                period_end_date=None,
                fiscal_year=year,
                source_filing_accession="",
                source_xbrl_concept="",
                confidence=0.0,
                flag=FinancialFlag.NOT_FOUND,
            )
