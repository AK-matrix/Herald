"""Unit tests for the Financial agent."""

from __future__ import annotations

from herald.agents.financial import FinancialAgent
from herald.models import (
    Complexity,
    ExecutionPlan,
    FinancialFlag,
    RetrievalStrategy,
    RetrievalType,
    SubQuestion,
)
from herald.retrieval.query_router import QueryRouter
from tests.fakes import FakeXBRLRepository


def _plan(sub_questions: list[SubQuestion]) -> ExecutionPlan:
    return ExecutionPlan(
        sub_questions=sub_questions,
        dependency_graph={},
        retrieval_strategy=RetrievalStrategy.FINANCIAL_PRIMARY,
        estimated_complexity=Complexity.SIMPLE,
    )


def _agent(repo: FakeXBRLRepository) -> FinancialAgent:
    return FinancialAgent(repo, QueryRouter())


async def test_resolves_numerical_sub_question() -> None:
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    plan = _plan(
        [
            SubQuestion(
                id="q1",
                question="Apple revenue FY2023",
                retrieval_type=RetrievalType.XBRL_STRUCTURED,
                target_companies=["AAPL"],
                target_years=[2023],
                is_numerical=True,
                xbrl_concept_hint="revenue",
            )
        ]
    )
    update = await _agent(repo).run({"plan": plan})
    results = update["financial_results"]
    assert len(results) == 1
    assert results[0].value == 383_285_000_000
    assert results[0].found


async def test_infers_metric_company_year_when_hint_absent() -> None:
    repo = FakeXBRLRepository()
    repo.register("MSFT", "revenue", 2022, 198_270_000_000)
    plan = _plan(
        [
            SubQuestion(
                id="q1",
                question="What was Microsoft revenue in 2022?",
                retrieval_type=RetrievalType.XBRL_STRUCTURED,
            )
        ]
    )
    update = await _agent(repo).run({"plan": plan})
    assert update["financial_results"][0].value == 198_270_000_000


async def test_deduplicates_tasks_across_sub_questions() -> None:
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    duplicate = SubQuestion(
        id="q1",
        question="Apple revenue 2023",
        retrieval_type=RetrievalType.XBRL_STRUCTURED,
        target_companies=["AAPL"],
        target_years=[2023],
        xbrl_concept_hint="revenue",
    )
    update = await _agent(repo).run({"plan": _plan([duplicate, duplicate])})
    assert len(update["financial_results"]) == 1


async def test_skips_non_numerical_sub_questions() -> None:
    repo = FakeXBRLRepository()
    plan = _plan(
        [
            SubQuestion(
                id="q1",
                question="Describe Apple's risk factors",
                retrieval_type=RetrievalType.DENSE_SEMANTIC,
            )
        ]
    )
    update = await _agent(repo).run({"plan": plan})
    assert update["financial_results"] == []


async def test_fetch_error_becomes_not_found_result() -> None:
    repo = FakeXBRLRepository()
    repo.fail("AAPL", "revenue", 2023)
    plan = _plan(
        [
            SubQuestion(
                id="q1",
                question="Apple revenue 2023",
                retrieval_type=RetrievalType.XBRL_STRUCTURED,
                target_companies=["AAPL"],
                target_years=[2023],
                xbrl_concept_hint="revenue",
            )
        ]
    )
    update = await _agent(repo).run({"plan": plan})
    assert update["financial_results"][0].flag is FinancialFlag.NOT_FOUND
    assert update["financial_results"][0].value is None


async def test_no_plan_returns_empty() -> None:
    update = await _agent(FakeXBRLRepository()).run({})
    assert update["financial_results"] == []
