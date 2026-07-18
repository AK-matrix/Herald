"""Integration test: the compiled graph routes planner -> financial."""

from __future__ import annotations

import json

import pytest

from herald.agents.factory import AgentFactory
from herald.config import Settings
from herald.graph import build_graph
from herald.retrieval.query_router import QueryRouter
from tests.fakes import FakeLLMClient, FakeXBRLRepository

pytestmark = pytest.mark.integration

_PLAN = {
    "sub_questions": [
        {
            "id": "q1",
            "question": "Apple revenue FY2023",
            "retrieval_type": "xbrl_structured",
            "target_companies": ["AAPL"],
            "target_years": [2023],
            "is_numerical": True,
            "xbrl_concept_hint": "revenue",
        }
    ],
    "dependency_graph": {},
    "retrieval_strategy": "financial_primary",
    "estimated_complexity": "simple",
}


async def test_graph_runs_planner_then_financial(settings: Settings) -> None:
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    factory = AgentFactory(
        settings=settings,
        llm=FakeLLMClient(json.dumps(_PLAN)),
        xbrl=repo,
        router=QueryRouter(),
    )
    graph = build_graph(settings, factory=factory)

    result = await graph.ainvoke(
        {"query": "What was Apple revenue in FY2023?", "query_id": "test-1"}
    )

    assert result["plan"].sub_question_count == 1
    assert result["financial_results"][0].value == 383_285_000_000
