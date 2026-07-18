"""Unit tests for dense retrieval over an in-memory ChromaDB collection."""

from __future__ import annotations

import math
import re
import uuid
from typing import Any

import chromadb
import pytest

from herald.models import Chunk
from herald.retrieval.dense import DenseRetriever, Embedder
from tests.conftest import ChunkFactory

_DIM = 64


class _BagOfWordsEmbedder(Embedder):
    """Deterministic hashing embedder so token overlap drives similarity."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [0.0] * _DIM
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vector[hash(token) % _DIM] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


def _collection() -> Any:
    client = chromadb.Client()
    return client.get_or_create_collection(
        f"test-{uuid.uuid4()}", metadata={"hnsw:space": "cosine"}
    )


def _corpus(make_chunk: ChunkFactory) -> list[Chunk]:
    return [
        make_chunk(
            "Gross margin improved on a favorable shift toward Services revenue mix.",
            chunk_id="aapl-margin",
            ticker="AAPL",
        ),
        make_chunk(
            "Supply chain disruption remains a significant risk factor.",
            chunk_id="aapl-risk",
            ticker="AAPL",
        ),
        make_chunk(
            "Azure cloud revenue continued to grow rapidly this fiscal year.",
            chunk_id="msft-cloud",
            ticker="MSFT",
        ),
    ]


@pytest.fixture
def retriever(make_chunk: ChunkFactory) -> DenseRetriever:
    return DenseRetriever(_collection(), _BagOfWordsEmbedder(), default_top_k=5)


async def test_indexes_and_retrieves_by_semantic_overlap(
    retriever: DenseRetriever, make_chunk: ChunkFactory
) -> None:
    await retriever.index(_corpus(make_chunk))
    results = await retriever.search("services revenue gross margin mix")
    assert results
    assert results[0].chunk.id == "aapl-margin"
    # Reconstructed chunk retains provenance metadata.
    assert results[0].chunk.ticker == "AAPL"
    assert results[0].chunk.section.value.startswith("item_")


async def test_scores_are_descending(retriever: DenseRetriever, make_chunk: ChunkFactory) -> None:
    await retriever.index(_corpus(make_chunk))
    results = await retriever.search("cloud revenue growth")
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


async def test_ticker_filter_scopes_results(
    retriever: DenseRetriever, make_chunk: ChunkFactory
) -> None:
    await retriever.index(_corpus(make_chunk))
    results = await retriever.search("revenue", ticker="MSFT")
    assert results
    assert all(r.chunk.ticker == "MSFT" for r in results)


async def test_indexing_empty_is_noop(retriever: DenseRetriever) -> None:
    await retriever.index([])
    results = await retriever.search("anything", ticker="NVDA")
    assert results == []
