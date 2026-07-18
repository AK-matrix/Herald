"""Tests for the filings MCP server."""

from __future__ import annotations

from herald.ingestion.section_parser import SectionParser
from mcp_servers.fetch_filing import FilingHandler, build_server
from tests.fakes import FakeEdgarClient, sample_10k_html, sample_submissions


def _submissions():
    return sample_submissions(
        [
            ("10-K", "0000320193-23-000106", "aapl.htm", "2023-09-30", "2023-11-03"),
            ("10-K", "0000320193-22-000108", "aapl.htm", "2022-09-24", "2022-10-28"),
            ("8-K", "0000320193-23-000999", "x.htm", "2023-05-01", "2023-05-01"),
        ]
    )


def _handler(**kwargs) -> FilingHandler:
    edgar = FakeEdgarClient(submissions=_submissions(), document=sample_10k_html(), **kwargs)
    return FilingHandler(edgar, SectionParser())  # type: ignore[arg-type]


async def test_resolve_ticker() -> None:
    result = await _handler().resolve_ticker("aapl")
    assert result == {"ticker": "AAPL", "cik": "0000320193"}


async def test_unknown_ticker_returns_error() -> None:
    handler = _handler(unknown_tickers=frozenset({"ZZZZ"}))
    result = await handler.resolve_ticker("ZZZZ")
    assert "error" in result


async def test_list_filings_filters_by_form_and_limit() -> None:
    result = await _handler().list_filings("AAPL", form_type="10-K", limit=1)
    assert len(result["filings"]) == 1
    assert result["filings"][0]["form"] == "10-K"


async def test_get_filing_sections_parses_and_truncates() -> None:
    result = await _handler().get_filing_sections("AAPL", 2023, max_chars=50)
    sections = {s["section"] for s in result["sections"]}
    assert "item_7" in sections
    item7 = next(s for s in result["sections"] if s["section"] == "item_7")
    assert item7["truncated"] is True
    assert len(item7["text"]) == 50


async def test_get_filing_sections_missing_year() -> None:
    result = await _handler().get_filing_sections("AAPL", 1999)
    assert "error" in result


async def test_build_server_registers_tools() -> None:
    names = {tool.name for tool in await build_server(_handler()).list_tools()}
    assert names == {"resolve_ticker", "list_filings", "get_filing_sections"}
