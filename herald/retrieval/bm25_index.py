"""Sparse (BM25) retrieval over section-aware chunks.

BM25 is the keyword workhorse of the hybrid stack: it excels at exact matches
on named entities, product names, quoted language, and section headings — the
places dense embeddings are weakest.

Per-company filtering is implemented as separate per-ticker indexes rather than
post-hoc filtering of a global index, so inverse-document-frequency statistics
stay correct within the company being queried.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from herald.logging import get_logger
from herald.models import Chunk, RetrievalSource, ScoredChunk

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lower-case and split text into alphanumeric tokens."""
    return _TOKEN_RE.findall(text.lower())


class _SubIndex:
    """A BM25 model over a fixed list of chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._bm25 = BM25Okapi([_tokenize(chunk.text) for chunk in chunks])

    def search(self, query_tokens: list[str], top_k: int) -> list[ScoredChunk]:
        """Return the ``top_k`` positively-scored chunks for a query."""
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results: list[ScoredChunk] = []
        for index in ranked[:top_k]:
            if scores[index] <= 0.0:
                break
            results.append(
                ScoredChunk(
                    chunk=self._chunks[index],
                    score=float(scores[index]),
                    source=RetrievalSource.BM25,
                )
            )
        return results


class BM25Index:
    """A keyword index supporting global and per-company search."""

    def __init__(self, default_top_k: int = 20) -> None:
        """Initialise an empty index.

        Args:
            default_top_k: Number of candidates returned when ``top_k`` is not
                given at query time.
        """
        self._default_top_k = default_top_k
        self._global: _SubIndex | None = None
        self._by_ticker: dict[str, _SubIndex] = {}

    def build(self, chunks: list[Chunk]) -> None:
        """(Re)build the global and per-ticker indexes from ``chunks``.

        Raises:
            ValueError: If ``chunks`` is empty.
        """
        if not chunks:
            raise ValueError("cannot build a BM25 index from zero chunks")
        self._global = _SubIndex(chunks)
        grouped: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            grouped.setdefault(chunk.ticker, []).append(chunk)
        self._by_ticker = {ticker: _SubIndex(group) for ticker, group in grouped.items()}
        logger.info("bm25.built", chunks=len(chunks), companies=len(self._by_ticker))

    async def search(
        self, query: str, *, top_k: int | None = None, ticker: str | None = None
    ) -> list[ScoredChunk]:
        """Return BM25 matches for a query, optionally scoped to one company.

        Args:
            query: Natural-language query.
            top_k: Maximum candidates to return; defaults to the configured value.
            ticker: Optional company filter.

        Returns:
            Positively-scored chunks in descending score order.

        Raises:
            RuntimeError: If called before :meth:`build`.
        """
        if self._global is None:
            raise RuntimeError("BM25Index.search called before build")
        index = self._select_index(ticker)
        if index is None:
            return []
        limit = top_k if top_k is not None else self._default_top_k
        return index.search(_tokenize(query), limit)

    def _select_index(self, ticker: str | None) -> _SubIndex | None:
        """Pick the per-ticker index or fall back to the global index."""
        if ticker is None:
            return self._global
        return self._by_ticker.get(ticker.upper())
