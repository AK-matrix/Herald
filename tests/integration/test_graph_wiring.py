"""Integration test: the compiled graph runs planner, parallel branches, synth."""

from __future__ import annotations

import json

import pytest

from herald.agents.factory import AgentFactory
from herald.config import Settings
from herald.graph import build_graph
from herald.models import RetrievalSource, ScoredChunk, SynthesizedAnswer
from herald.retrieval.query_router import QueryRouter
from tests.conftest import ChunkFactory
from tests.fakes import FakeHybridRetriever, FakeXBRLRepository, ScriptedLLMClient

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

_ANSWER = {
    "answer": "Apple revenue was 383285000000 in FY2023.",
    "key_figures": [
        {
            "label": "AAPL revenue FY2023",
            "value": 383_285_000_000,
            "unit": "USD",
            "fiscal_year": 2023,
            "source_xbrl_concept": "us-gaap:Revenues",
            "source_filing_accession": "acc-1",
        }
    ],
    "sources_used": [],
    "gaps": [],
}


async def test_graph_runs_full_phase4_pipeline(
    settings: Settings, make_chunk: ChunkFactory
) -> None:
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    retriever = FakeHybridRetriever(
        {
            "AAPL": [
                ScoredChunk(
                    chunk=make_chunk("Services mix lifted gross margin.", chunk_id="c1"),
                    score=0.8,
                    source=RetrievalSource.RERANK,
                )
            ]
        }
    )
    factory = AgentFactory(
        settings=settings,
        llm=ScriptedLLMClient(planner=json.dumps(_PLAN), synthesizer=json.dumps(_ANSWER)),
        xbrl=repo,
        router=QueryRouter(),
        retriever=retriever,  # type: ignore[arg-type]
    )
    graph = build_graph(settings, factory=factory)

    result = await graph.ainvoke(
        {"query": "How did Apple margins trend in FY2023?", "query_id": "test-1"}
    )

    assert result["plan"].sub_question_count == 2
    assert result["financial_results"][0].value == 383_285_000_000
    assert len(result["retrieved_chunks"]) == 1
    draft = result["draft"]
    assert isinstance(draft, SynthesizedAnswer)
    assert draft.key_figures[0].value == 383_285_000_000
