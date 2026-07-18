"""Tests for the document-search MCP server."""

from __future__ import annotations

from herald.config import Settings
from mcp_servers.search_documents import DocumentSearchHandler, build_server
from tests.fakes import FakeEdgarClient, sample_10k_html, sample_submissions


def _handler(settings: Settings) -> DocumentSearchHandler:
    edgar = FakeEdgarClient(
        submissions=sample_submissions(
            [("10-K", "0000320193-23-000106", "aapl.htm", "2023-09-30", "2023-11-03")]
        ),
        document=sample_10k_html(),
    )
    return DocumentSearchHandler(edgar, settings)  # type: ignore[arg-type]


async def test_search_returns_relevant_chunk(settings: Settings) -> None:
    handler = _handler(settings)
    result = await handler.search("gross margin services revenue", "AAPL", [2023], top_k=3)
    assert result["ticker"] == "AAPL"
    assert result["results"], "expected at least one matching chunk"
    top = result["results"][0]
    assert top["section"] == "item_7"
    assert top["score"] > 0
    assert "Gross margin" in top["text"]


async def test_second_search_reuses_index(settings: Settings) -> None:
    handler = _handler(settings)
    await handler.search("risk", "AAPL", [2023])
    # A second search for the same ticker must not re-ingest.
    assert "AAPL" in handler._indexed  # type: ignore[attr-defined]
    again = await handler.search("supply chain", "AAPL", [2023])
    assert again["results"]


async def test_build_server_registers_tool(settings: Settings) -> None:
    names = {tool.name for tool in await build_server(_handler(settings)).list_tools()}
    assert names == {"search_filings"}
