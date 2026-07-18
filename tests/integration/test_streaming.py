"""Integration tests for the FastAPI server and SSE streaming endpoint."""

from __future__ import annotations

import json

import httpx
import pytest

from herald.agents.factory import AgentFactory
from herald.api.server import create_app
from herald.config import Settings
from herald.graph import build_graph
from herald.retrieval.query_router import QueryRouter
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
        }
    ],
    "dependency_graph": {},
    "retrieval_strategy": "financial_primary",
    "estimated_complexity": "simple",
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


def _app(settings: Settings):
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    factory = AgentFactory(
        settings=settings,
        llm=ScriptedLLMClient(planner=json.dumps(_PLAN), synthesizer=json.dumps(_ANSWER)),
        xbrl=repo,
        router=QueryRouter(),
        retriever=FakeHybridRetriever(),  # type: ignore[arg-type]
    )
    return create_app(settings, graph=build_graph(settings, factory=factory))


def _client(settings: Settings) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(settings)), base_url="http://test"
    )


async def test_health(settings: Settings) -> None:
    async with _client(settings) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_query_returns_structured_answer(settings: Settings) -> None:
    async with _client(settings) as client:
        response = await client.post("/query", json={"query": "Apple revenue FY2023?"})
    assert response.status_code == 200
    body = response.json()
    assert "383285000000" in body["answer"]
    assert body["key_figures"][0]["value"] == 383_285_000_000
    assert body["verification"]["total"] >= 1
    assert body["confidence"] is not None


async def test_stream_emits_per_agent_events(settings: Settings) -> None:
    async with (
        _client(settings) as client,
        client.stream("POST", "/query/stream", json={"query": "Apple revenue FY2023?"}) as response,
    ):
        assert response.status_code == 200
        text = "".join([line async for line in response.aiter_lines()])
    assert "event: start" in text
    assert "event: synthesizer" in text
    assert "event: done" in text


async def test_metrics_endpoint_exposed(settings: Settings) -> None:
    async with _client(settings) as client:
        response = await client.get("/metrics")
    assert response.status_code == 200
    assert "http_request" in response.text
