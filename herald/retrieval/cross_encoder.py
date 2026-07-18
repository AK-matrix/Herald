"""Reciprocal rank fusion and cross-encoder re-ranking.

The cross-encoder is the stage most demos skip and the one that removes the
false positives BM25 and dense retrieval each produce. BM25 and dense candidate
lists are first merged with reciprocal rank fusion (parameter-light, no score
normalisation), then the merged set is re-scored by a cross-encoder that sees
the query and document *jointly* — which is what lets it rank
"Apple's gross margin improved due to Services mix" above a passage that merely
mentions Apple and gross margin in passing.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any

from herald.config import Settings
from herald.logging import get_logger
from herald.models import Chunk, RetrievalSource, ScoredChunk

logger = get_logger(__name__)


def reciprocal_rank_fusion(
    result_lists: list[list[ScoredChunk]], k: int, *, limit: int | None = None
) -> list[ScoredChunk]:
    """Merge ranked result lists with reciprocal rank fusion.

    RRF score for a chunk is ``sum(1 / (k + rank))`` across the lists it appears
    in, using 1-based ranks. This rewards chunks ranked highly by multiple
    retrievers without needing to reconcile their incompatible score scales.

    Args:
        result_lists: Ranked result lists (already in descending relevance).
        k: RRF constant (60 is the standard default).
        limit: Optional cap on the number of fused results returned.

    Returns:
        Deduplicated chunks ordered by descending fused score.
    """
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for results in result_lists:
        for rank, scored in enumerate(results, start=1):
            chunk_id = scored.chunk.id
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            chunks.setdefault(chunk_id, scored.chunk)
    fused = [
        ScoredChunk(chunk=chunks[chunk_id], score=score, source=RetrievalSource.FUSED)
        for chunk_id, score in scores.items()
    ]
    fused.sort(key=lambda item: item.score, reverse=True)
    return fused[:limit] if limit is not None else fused


class Reranker(ABC):
    """Scores the joint relevance of a query and each candidate document."""

    @abstractmethod
    async def score(self, query: str, documents: list[str]) -> list[float]:
        """Return one relevance score per document, aligned to input order."""
        raise NotImplementedError


class CrossEncoderReranker(Reranker):
    """Reranker backed by a sentence-transformers cross-encoder.

    The model is loaded lazily on first use so importing this module is cheap,
    and inference runs in a worker thread to avoid blocking the event loop.
    """

    def __init__(self, settings: Settings, model: Any | None = None) -> None:
        """Initialise the reranker.

        Args:
            settings: Supplies the cross-encoder model name.
            model: Optional preloaded model (injected in tests) exposing a
                ``predict(pairs)`` method.
        """
        self._model_name = settings.reranker_model
        self._model = model

    def _ensure_model(self) -> Any:
        """Load the cross-encoder model on first use."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("reranker.loading", model=self._model_name)
            self._model = CrossEncoder(self._model_name)
        return self._model

    async def score(self, query: str, documents: list[str]) -> list[float]:
        """Score documents against the query with the cross-encoder."""
        if not documents:
            return []
        model = self._ensure_model()
        pairs = [[query, document] for document in documents]
        scores = await asyncio.to_thread(model.predict, pairs)
        return [float(score) for score in scores]
