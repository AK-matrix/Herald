"""Unit tests for the Text Analyst agent."""

from __future__ import annotations

from herald.agents.text_analyst import TextAnalystAgent
from herald.models import (
    Complexity,
    ExecutionPlan,
    RetrievalSource,
    RetrievalStrategy,
    RetrievalType,
    ScoredChunk,
    SubQuestion,
)
from tests.conftest import ChunkFactory
from tests.fakes import FakeHybridRetriever


def _plan(subs: list[SubQuestion]) -> ExecutionPlan:
    return ExecutionPlan(
        sub_questions=subs,
        dependency_graph={},
        retrieval_strategy=RetrievalStrategy.TEXT_PRIMARY,
        estimated_complexity=Complexity.SIMPLE,
    )


def _text_sub(question: str, companies: list[str]) -> SubQuestion:
    return SubQuestion(
        id="q1",
        question=question,
        retrieval_type=RetrievalType.HYBRID,
        target_companies=companies,
        is_numerical=False,
    )


def _scored(make_chunk: ChunkFactory, chunk_id: str, score: float) -> ScoredChunk:
    return ScoredChunk(
        chunk=make_chunk("some text", chunk_id=chunk_id),
        score=score,
        source=RetrievalSource.RERANK,
    )


async def test_retrieves_and_sorts_by_score(make_chunk: ChunkFactory) -> None:
    retriever = FakeHybridRetriever(
        {"AAPL": [_scored(make_chunk, "c1", 0.4), _scored(make_chunk, "c2", 0.9)]}
    )
    agent = TextAnalystAgent(retriever)  # type: ignore[arg-type]
    update = await agent.run({"plan": _plan([_text_sub("Apple risks", ["AAPL"])])})
    chunks = update["retrieved_chunks"]
    assert [c.chunk.id for c in chunks] == ["c2", "c1"]  # descending score


async def test_deduplicates_across_sub_questions(make_chunk: ChunkFactory) -> None:
    retriever = FakeHybridRetriever({"AAPL": [_scored(make_chunk, "c1", 0.5)]})
    agent = TextAnalystAgent(retriever)  # type: ignore[arg-type]
    plan = _plan([_text_sub("Apple risks", ["AAPL"]), _text_sub("Apple outlook", ["AAPL"])])
    update = await agent.run({"plan": plan})
    assert len(update["retrieved_chunks"]) == 1


async def test_queries_each_target_company(make_chunk: ChunkFactory) -> None:
    retriever = FakeHybridRetriever(
        {
            "AAPL": [_scored(make_chunk, "a", 0.5)],
            "MSFT": [_scored(make_chunk, "m", 0.5)],
        }
    )
    agent = TextAnalystAgent(retriever)  # type: ignore[arg-type]
    await agent.run({"plan": _plan([_text_sub("cloud strategy", ["AAPL", "MSFT"])])})
    assert {ticker for _q, ticker in retriever.queries} == {"AAPL", "MSFT"}


async def test_skips_numerical_sub_questions(make_chunk: ChunkFactory) -> None:
    retriever = FakeHybridRetriever({"AAPL": [_scored(make_chunk, "c1", 0.5)]})
    agent = TextAnalystAgent(retriever)  # type: ignore[arg-type]
    numeric = SubQuestion(
        id="q1",
        question="Apple revenue 2023",
        retrieval_type=RetrievalType.XBRL_STRUCTURED,
        is_numerical=True,
    )
    update = await agent.run({"plan": _plan([numeric])})
    assert update["retrieved_chunks"] == []
    assert retriever.queries == []


async def test_no_plan_returns_empty() -> None:
    agent = TextAnalystAgent(FakeHybridRetriever())  # type: ignore[arg-type]
    assert await agent.run({}) == {"retrieved_chunks": []}
