"""Unit tests for RRF fusion and the three-stage hybrid retriever."""

from __future__ import annotations

from collections.abc import Callable

from herald.config import Settings
from herald.models import Chunk, RetrievalSource, ScoredChunk
from herald.retrieval.cross_encoder import Reranker, reciprocal_rank_fusion
from herald.retrieval.hybrid import HybridRetriever
from tests.conftest import ChunkFactory


class _FakeBackend:
    def __init__(self, results: list[ScoredChunk]) -> None:
        self._results = results

    async def search(
        self, query: str, *, top_k: int | None = None, ticker: str | None = None
    ) -> list[ScoredChunk]:
        return self._results if top_k is None else self._results[:top_k]


class _FakeReranker(Reranker):
    def __init__(self, scorer: Callable[[str], float]) -> None:
        self._scorer = scorer

    async def score(self, query: str, documents: list[str]) -> list[float]:
        return [self._scorer(document) for document in documents]


def _scored(chunk: Chunk, score: float) -> ScoredChunk:
    return ScoredChunk(chunk=chunk, score=score, source=RetrievalSource.BM25)


def test_rrf_rewards_agreement_and_deduplicates(make_chunk: ChunkFactory) -> None:
    c1 = make_chunk("alpha", chunk_id="c1")
    c2 = make_chunk("beta", chunk_id="c2")
    c3 = make_chunk("gamma", chunk_id="c3")
    list_a = [_scored(c1, 5), _scored(c2, 4)]
    list_b = [_scored(c1, 9), _scored(c3, 1)]

    fused = reciprocal_rank_fusion([list_a, list_b], k=60)

    assert fused[0].chunk.id == "c1"  # top in both lists
    assert {s.chunk.id for s in fused} == {"c1", "c2", "c3"}  # deduplicated
    assert all(s.source is RetrievalSource.FUSED for s in fused)


async def test_hybrid_reranker_reorders_and_limits(
    settings: Settings, make_chunk: ChunkFactory
) -> None:
    c1 = make_chunk("mentions apple and margin in passing", chunk_id="c1")
    c2 = make_chunk("unrelated boilerplate", chunk_id="c2")
    c3 = make_chunk("apple gross margin improved on services mix WINNER", chunk_id="c3")
    bm25 = _FakeBackend([_scored(c1, 3), _scored(c2, 2)])
    dense = _FakeBackend([_scored(c2, 3), _scored(c3, 1)])
    # Cross-encoder scores the truly relevant chunk highest even though it was
    # ranked last by the first-stage retrievers.
    reranker = _FakeReranker(lambda text: 10.0 if "WINNER" in text else 1.0)

    retriever = HybridRetriever(bm25, dense, reranker, settings)
    results = await retriever.retrieve("apple gross margin drivers", top_k=2)

    assert len(results) == 2
    assert results[0].chunk.id == "c3"
    assert results[0].source is RetrievalSource.RERANK


async def test_hybrid_returns_empty_when_no_candidates(settings: Settings) -> None:
    retriever = HybridRetriever(
        _FakeBackend([]), _FakeBackend([]), _FakeReranker(lambda _t: 1.0), settings
    )
    assert await retriever.retrieve("anything") == []
