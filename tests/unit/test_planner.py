"""Unit tests for the Planner agent."""

from __future__ import annotations

import json

from herald.agents.planner import PlannerAgent
from herald.config import Settings
from herald.models import ExecutionPlan, RetrievalType
from herald.retrieval.query_router import QueryRouter
from tests.fakes import FakeLLMClient

_VALID_PLAN = {
    "sub_questions": [
        {
            "id": "q1",
            "question": "Apple revenue FY2023",
            "retrieval_type": "xbrl_structured",
            "target_companies": ["AAPL"],
            "target_years": [2023],
            "is_numerical": True,
            "xbrl_concept_hint": "revenue",
        },
        {
            "id": "q2",
            "question": "Apple management commentary on margins",
            "retrieval_type": "hybrid",
            "target_companies": ["AAPL"],
            "target_years": [2023],
            "is_numerical": False,
            "xbrl_concept_hint": None,
        },
    ],
    "dependency_graph": {"q2": ["q1"]},
    "retrieval_strategy": "financial_primary",
    "estimated_complexity": "multi_hop",
}


def _agent(response_text: str, settings: Settings) -> PlannerAgent:
    return PlannerAgent(FakeLLMClient(response_text), QueryRouter(), settings)


async def test_parses_valid_llm_plan(settings: Settings) -> None:
    agent = _agent(json.dumps(_VALID_PLAN), settings)
    update = await agent.run({"query": "How did Apple margins trend?"})
    plan = update["plan"]
    assert isinstance(plan, ExecutionPlan)
    assert plan.sub_question_count == 2
    assert plan.dependency_graph == {"q2": ["q1"]}


async def test_tolerates_prose_and_markdown_around_json(settings: Settings) -> None:
    wrapped = f"Here is the plan:\n```json\n{json.dumps(_VALID_PLAN)}\n```\nDone."
    agent = _agent(wrapped, settings)
    update = await agent.run({"query": "How did Apple margins trend?"})
    assert update["plan"].sub_question_count == 2


async def test_falls_back_on_invalid_json(settings: Settings) -> None:
    agent = _agent("I cannot help with that.", settings)
    update = await agent.run({"query": "What was Apple revenue in 2023?"})
    plan = update["plan"]
    assert plan.sub_question_count == 1
    assert plan.sub_questions[0].retrieval_type is RetrievalType.XBRL_STRUCTURED
    assert plan.sub_questions[0].target_companies == ["AAPL"]


async def test_falls_back_on_schema_violation(settings: Settings) -> None:
    # Valid JSON, but not a valid ExecutionPlan (bad enum value).
    bad = json.dumps(
        {"sub_questions": [], "retrieval_strategy": "nope", "estimated_complexity": "simple"}
    )
    agent = _agent(bad, settings)
    update = await agent.run({"query": "Tell me about Microsoft"})
    assert update["plan"].sub_question_count == 1
