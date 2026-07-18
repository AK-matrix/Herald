"""End-to-end Tier 1 benchmark run over the seed question set.

Uses the real Planner (router fallback), Financial agent, and graph wiring with
a fake XBRL repository and fake LLM, so the benchmark harness and scoring are
exercised end to end without network calls.
"""

from __future__ import annotations

import pytest

from herald.agents.factory import AgentFactory
from herald.config import Settings
from herald.evaluation.benchmark import BenchmarkRunner, load_questions, summarize
from herald.graph import build_graph
from herald.retrieval.query_router import QueryRouter
from tests.fakes import FakeHybridRetriever, FakeLLMClient, FakeXBRLRepository

pytestmark = pytest.mark.eval


def _graph_with_ground_truth(settings: Settings):
    repo = FakeXBRLRepository()
    for question in load_questions(1):
        assert question.metric is not None and question.expected_value is not None
        for company in question.companies:
            for year in question.years:
                repo.register(company, question.metric, year, question.expected_value)
    # Garbage LLM output forces deterministic router-based planning and the
    # synthesizer's deterministic fallback answer.
    factory = AgentFactory(
        settings=settings,
        llm=FakeLLMClient("not json"),
        xbrl=repo,
        router=QueryRouter(),
        retriever=FakeHybridRetriever(),  # type: ignore[arg-type]
    )
    return build_graph(settings, factory=factory)


async def test_tier1_seed_questions_all_correct(settings: Settings) -> None:
    graph = _graph_with_ground_truth(settings)
    questions = load_questions(1)
    results = await BenchmarkRunner(graph).run(questions)

    assert len(results) == len(questions)
    assert all(r.correct for r in results), [
        (r.id, r.predicted_value, r.expected_value) for r in results if not r.correct
    ]
    summary = summarize(results)
    assert summary[1]["accuracy"] == pytest.approx(1.0)


async def test_seed_question_files_are_wellformed() -> None:
    for tier in (1, 2, 3):
        questions = load_questions(tier)
        assert questions
        assert all(q.tier == tier for q in questions)
