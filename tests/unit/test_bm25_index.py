"""Unit tests for the BM25 sparse index."""

from __future__ import annotations

import pytest

from herald.models import Chunk, SectionId
from herald.retrieval.bm25_index import BM25Index
from tests.conftest import ChunkFactory


def _corpus(make_chunk: ChunkFactory) -> list[Chunk]:
    # Multiple chunks per company so per-ticker BM25 idf statistics are
    # meaningful (production companies have thousands of chunks each).
    return [
        make_chunk(
            "Gross margin improved on a favorable shift toward Services revenue.",
            chunk_id="aapl-margin",
            ticker="AAPL",
        ),
        make_chunk(
            "Supply chain disruption is a significant risk factor for the company.",
            chunk_id="aapl-risk",
            ticker="AAPL",
            section=SectionId.ITEM_1A,
        ),
        make_chunk(
            "The board declared a quarterly dividend payable to shareholders.",
            chunk_id="aapl-dividend",
            ticker="AAPL",
        ),
        make_chunk(
            "Azure cloud revenue continued to grow at a rapid pace this year.",
            chunk_id="msft-cloud",
            ticker="MSFT",
        ),
        make_chunk(
            "Operating expenses rose due to headcount investment in engineering.",
            chunk_id="msft-opex",
            ticker="MSFT",
        ),
        make_chunk(
            "Deferred revenue reflects commercial bookings recognized over time.",
            chunk_id="msft-deferred",
            ticker="MSFT",
        ),
    ]


async def test_returns_most_relevant_chunk(make_chunk: ChunkFactory) -> None:
    index = BM25Index()
    index.build(_corpus(make_chunk))
    results = await index.search("gross margin services mix", top_k=3)
    assert results
    assert results[0].chunk.id == "aapl-margin"
    assert results[0].score > 0


async def test_per_company_filter_scopes_results(make_chunk: ChunkFactory) -> None:
    index = BM25Index()
    index.build(_corpus(make_chunk))
    results = await index.search("cloud revenue growth", ticker="MSFT")
    assert results
    assert all(r.chunk.ticker == "MSFT" for r in results)


async def test_unknown_ticker_returns_empty(make_chunk: ChunkFactory) -> None:
    index = BM25Index()
    index.build(_corpus(make_chunk))
    assert await index.search("revenue", ticker="NVDA") == []


async def test_search_before_build_raises(make_chunk: ChunkFactory) -> None:
    with pytest.raises(RuntimeError, match="before build"):
        await BM25Index().search("revenue")


def test_build_empty_raises() -> None:
    with pytest.raises(ValueError, match="zero chunks"):
        BM25Index().build([])
