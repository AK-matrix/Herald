"""Three-stage hybrid retriever: BM25 + dense, fused, then cross-encoder reranked.

This assembles the full retrieval stack the PRD ablates:

    BM25 only            0.61
    Dense only           0.64
    BM25 + Dense (RRF)   0.68
    + cross-encoder      0.76   <- this class

BM25 and dense each contribute up to their configured candidate counts; RRF
merges and deduplicates them; the cross-encoder re-scores the merged set and the
top results are returned.
"""

from __future__ import annotations

from typing import Protocol

from herald.config import Settings
from herald.logging import get_logger
from herald.models import RetrievalSource, ScoredChunk
from herald.retrieval.cross_encoder import Reranker, reciprocal_rank_fusion

logger = get_logger(__name__)


class SearchBackend(Protocol):
    """Structural type for a retrieval backend (BM25 index or dense retriever)."""

    async def search(
        self, query: str, *, top_k: int | None = None, ticker: str | None = None
    ) -> list[ScoredChunk]:
        """Return scored chunks for a query."""
        ...


class HybridRetriever:
    """Runs BM25 + dense retrieval, RRF fusion, and cross-encoder re-ranking."""

    def __init__(
        self,
        bm25: SearchBackend,
        dense: SearchBackend,
        reranker: Reranker,
        settings: Settings,
    ) -> None:
        """Initialise the retriever with injected stages."""
        self._bm25 = bm25
        self._dense = dense
        self._reranker = reranker
        self._settings = settings

    async def retrieve(
        self, query: str, *, ticker: str | None = None, top_k: int | None = None
    ) -> list[ScoredChunk]:
        """Retrieve the most relevant chunks for a query.

        Args:
            query: Natural-language query.
            ticker: Optional per-company filter applied to both stages.
            top_k: Final number of chunks to return; defaults to the configured
                rerank top-k (8).

        Returns:
            Cross-encoder-ranked chunks in descending relevance order.
        """
        bm25_results = await self._bm25.search(
            query, top_k=self._settings.bm25_top_k, ticker=ticker
        )
        dense_results = await self._dense.search(
            query, top_k=self._settings.dense_top_k, ticker=ticker
        )
        fused = reciprocal_rank_fusion([bm25_results, dense_results], k=self._settings.rrf_k)
        if not fused:
            return []
        limit = top_k if top_k is not None else self._settings.rerank_top_k
        reranked = await self._rerank(query, fused)
        logger.info(
            "hybrid.retrieved",
            ticker=ticker,
            bm25=len(bm25_results),
            dense=len(dense_results),
            fused=len(fused),
            returned=min(limit, len(reranked)),
        )
        return reranked[:limit]

    async def _rerank(self, query: str, fused: list[ScoredChunk]) -> list[ScoredChunk]:
        """Re-score fused candidates with the cross-encoder and sort."""
        scores = await self._reranker.score(query, [c.chunk.text for c in fused])
        reranked = [
            ScoredChunk(chunk=candidate.chunk, score=score, source=RetrievalSource.RERANK)
            for candidate, score in zip(fused, scores, strict=True)
        ]
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked
