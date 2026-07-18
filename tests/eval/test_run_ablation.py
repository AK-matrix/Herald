"""Ablation harness test over the Tier 1 seed set.

Demonstrates, deterministically, that removing the structured multi-agent
retrieval (the single-agent baseline) collapses Tier 1 numerical accuracy, while
the full graph and the no-verifier variant both answer correctly because the
numbers come from XBRL.
"""

from __future__ import annotations

import pytest

from herald.agents.factory import AgentFactory
from herald.config import Settings
from herald.evaluation.ablation import AblationRunner
from herald.evaluation.benchmark import load_questions
from herald.retrieval.query_router import QueryRouter
from tests.fakes import FakeHybridRetriever, FakeLLMClient, FakeXBRLRepository

pytestmark = pytest.mark.eval


def _factory_builder(settings: Settings) -> AgentFactory:
    repo = FakeXBRLRepository()
    for question in load_questions(1):
        assert question.metric is not None and question.expected_value is not None
        for company in question.companies:
            for year in question.years:
                repo.register(company, question.metric, year, question.expected_value)
    return AgentFactory(
        settings=settings,
        llm=FakeLLMClient("not json"),
        xbrl=repo,
        router=QueryRouter(),
        retriever=FakeHybridRetriever(),  # type: ignore[arg-type]
    )


async def test_ablation_isolates_structured_retrieval(settings: Settings) -> None:
    runner = AblationRunner(settings, lambda: _factory_builder(settings))
    summaries = await runner.run(load_questions(1))

    assert set(summaries) == {"herald_full", "no_verifier", "single_agent"}
    # Structured multi-agent configs resolve the numbers exactly.
    assert summaries["herald_full"][1]["accuracy"] == pytest.approx(1.0)
    assert summaries["no_verifier"][1]["accuracy"] == pytest.approx(1.0)
    # The single-agent baseline has no Financial agent, so it cannot answer.
    assert summaries["single_agent"][1]["accuracy"] == pytest.approx(0.0)
