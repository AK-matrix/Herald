"""Integration test for the verification loop conditional edge."""

from __future__ import annotations

import json

import pytest

from herald.agents.factory import AgentFactory
from herald.config import Settings
from herald.graph import build_graph
from herald.llm import LLMClient, LLMResponse
from herald.retrieval.query_router import QueryRouter
from tests.fakes import FakeHybridRetriever, FakeXBRLRepository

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

_WRONG_ANSWER = json.dumps(
    {
        "answer": "Apple revenue was $500 billion in FY2023.",
        "key_figures": [],
        "sources_used": [],
        "gaps": [],
    }
)
_CORRECT_ANSWER = json.dumps(
    {
        "answer": "Apple revenue was 383285000000 in FY2023.",
        "key_figures": [],
        "sources_used": [],
        "gaps": [],
    }
)


class _LoopLLMClient(LLMClient):
    """Plans, then synthesizes wrong first and correct once corrections arrive."""

    def __init__(self, plan: str, wrong: str, correct: str) -> None:
        self._plan = plan
        self._wrong = wrong
        self._correct = correct
        self.synthesis_calls = 0

    async def generate(self, system: str, user: str, *, model: str, max_tokens: int) -> LLMResponse:
        lowered = system.lower()
        if "planning" in lowered:
            return LLMResponse(text=self._plan, model=model)
        if "synthesis" in lowered:
            self.synthesis_calls += 1
            text = self._correct if "CORRECTIONS" in user else self._wrong
            return LLMResponse(text=text, model=model)
        return LLMResponse(text="{}", model=model)


def _build(settings: Settings, llm: LLMClient):
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    factory = AgentFactory(
        settings=settings,
        llm=llm,
        xbrl=repo,
        router=QueryRouter(),
        retriever=FakeHybridRetriever(),  # type: ignore[arg-type]
    )
    return build_graph(settings, factory=factory)


async def test_mismatch_routes_back_and_correction_is_applied(
    settings: Settings,
) -> None:
    llm = _LoopLLMClient(json.dumps(_PLAN), _WRONG_ANSWER, _CORRECT_ANSWER)
    graph = _build(settings, llm)

    result = await graph.ainvoke(
        {"query": "What was Apple revenue in FY2023?", "query_id": "loop-1"}
    )

    # The loop re-synthesised at least once, and the final answer carries the
    # XBRL-correct value rather than the injected wrong one.
    assert llm.synthesis_calls >= 2
    assert result["retry_count"] == 1
    assert "383285000000" in result["draft"].answer
    assert not result["verification"].has_mismatch


async def test_correct_answer_ends_without_looping(settings: Settings) -> None:
    # Synthesizer returns the correct value immediately; no retry should occur.
    llm = _LoopLLMClient(json.dumps(_PLAN), _CORRECT_ANSWER, _CORRECT_ANSWER)
    graph = _build(settings, llm)

    result = await graph.ainvoke(
        {"query": "What was Apple revenue in FY2023?", "query_id": "loop-2"}
    )

    assert llm.synthesis_calls == 1
    assert result.get("retry_count", 0) == 0
    assert not result["verification"].has_mismatch
