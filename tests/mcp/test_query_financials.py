"""Tests for the financials MCP server."""

from __future__ import annotations

from herald.retrieval.entity_resolver import EntityResolver
from mcp_servers.query_financials import FinancialsHandler, build_server
from tests.fakes import FakeXBRLRepository


def _handler() -> FinancialsHandler:
    repo = FakeXBRLRepository()
    repo.register("AAPL", "revenue", 2023, 383_285_000_000)
    repo.register("MSFT", "revenue", 2023, 211_915_000_000)
    return FinancialsHandler(repo, EntityResolver())


async def test_get_metric_returns_exact_value() -> None:
    result = await _handler().get_metric("aapl", "revenue", 2023)
    assert result["value"] == 383_285_000_000
    assert result["flag"] == "found"


async def test_unknown_metric_returns_error_and_suggestions() -> None:
    result = await _handler().get_metric("AAPL", "customer_churn", 2023)
    assert "error" in result
    assert "revenue" in result["supported_metrics"]


def test_list_metrics_includes_core_metrics() -> None:
    metrics = _handler().list_metrics()
    assert "revenue" in metrics
    assert "gross_margin_pct" in metrics


async def test_compare_builds_table_with_alignment_flag() -> None:
    result = await _handler().compare(["AAPL", "MSFT"], "revenue", 2023)
    assert result["metric"] == "revenue"
    assert {row["ticker"] for row in result["rows"]} == {"AAPL", "MSFT"}
    assert result["alignment_flags"]  # Sept vs June fiscal ends


async def test_unknown_ticker_returns_error() -> None:
    repo = FakeXBRLRepository()  # nothing registered -> not-found result, still no raise
    handler = FinancialsHandler(repo, EntityResolver())
    result = await handler.get_metric("AAPL", "revenue", 2023)
    assert result["flag"] == "concept_not_in_xbrl"


async def test_build_server_registers_tools() -> None:
    server = build_server(_handler())
    names = {tool.name for tool in await server.list_tools()}
    assert names == {"get_financial_metric", "list_supported_metrics", "compare_metric"}
