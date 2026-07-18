"""MCP server: exact financial metric lookups from EDGAR XBRL.

Exposes HERALD's XBRL repository and entity resolver as MCP tools so any MCP
client (Claude Desktop, Claude Code, ...) can fetch exact, source-tagged
financial figures and cross-company comparisons.
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from herald.config import Settings
from herald.exceptions import HeraldError
from herald.ingestion.edgar_client import EdgarClient
from herald.logging import get_logger
from herald.repositories import XBRLRepository
from herald.retrieval.entity_resolver import ComparisonInput, EntityResolver
from herald.retrieval.xbrl_client import EdgarXBRLRepository
from herald.retrieval.xbrl_concepts import is_known_metric, known_metrics
from mcp_servers._runtime import bootstrap

logger = get_logger(__name__)


class FinancialsHandler:
    """Tool logic for the financials server (independent of the MCP transport)."""

    def __init__(self, repo: XBRLRepository, resolver: EntityResolver) -> None:
        self._repo = repo
        self._resolver = resolver

    def list_metrics(self) -> list[str]:
        """Return the metric keys HERALD can resolve."""
        return known_metrics()

    async def get_metric(self, ticker: str, metric: str, fiscal_year: int) -> dict[str, Any]:
        """Resolve one metric to its exact XBRL value."""
        if not is_known_metric(metric):
            return {
                "error": f"unknown metric {metric!r}",
                "supported_metrics": known_metrics(),
            }
        try:
            result = await self._repo.get_metric(ticker.upper(), metric, fiscal_year)
        except HeraldError as exc:
            return {"error": str(exc)}
        return result.model_dump(mode="json")

    async def compare(self, tickers: list[str], metric: str, fiscal_year: int) -> dict[str, Any]:
        """Compare a metric across companies with fiscal-calendar alignment flags."""
        if not is_known_metric(metric):
            return {"error": f"unknown metric {metric!r}", "supported_metrics": known_metrics()}
        try:
            inputs = [await self._input_for(ticker, metric, fiscal_year) for ticker in tickers]
        except HeraldError as exc:
            return {"error": str(exc)}
        table = self._resolver.build_comparison(metric, inputs)
        return table.model_dump(mode="json")

    async def _input_for(self, ticker: str, metric: str, fiscal_year: int) -> ComparisonInput:
        result = await self._repo.get_metric(ticker.upper(), metric, fiscal_year)
        return ComparisonInput(
            ticker=ticker.upper(),
            fiscal_year=fiscal_year,
            value=result.value,
            unit=result.unit,
            period_end_date=result.period_end_date,
        )


def build_server(handler: FinancialsHandler) -> FastMCP:
    """Register the financials tools on a FastMCP server."""
    server = FastMCP("herald-financials")

    @server.tool()
    async def get_financial_metric(ticker: str, metric: str, fiscal_year: int) -> dict[str, Any]:
        """Get the exact XBRL value of a metric for a company and fiscal year.

        Args:
            ticker: Company ticker (e.g. "AAPL").
            metric: Metric key such as "revenue", "net_income", "gross_margin_pct".
            fiscal_year: Fiscal year (e.g. 2023).
        """
        return await handler.get_metric(ticker, metric, fiscal_year)

    @server.tool()
    def list_supported_metrics() -> list[str]:
        """List the metric keys HERALD can resolve from XBRL."""
        return handler.list_metrics()

    @server.tool()
    async def compare_metric(tickers: list[str], metric: str, fiscal_year: int) -> dict[str, Any]:
        """Compare a metric across companies, flagging fiscal-calendar misalignment.

        Args:
            tickers: Company tickers to compare (e.g. ["MSFT", "GOOGL"]).
            metric: Metric key to compare.
            fiscal_year: Fiscal year to compare.
        """
        return await handler.compare(tickers, metric, fiscal_year)

    return server


def _default_handler() -> FinancialsHandler:
    settings: Settings = bootstrap()
    edgar = EdgarClient(settings)
    return FinancialsHandler(EdgarXBRLRepository(edgar, settings), EntityResolver())


def main() -> None:
    """Run the financials MCP server over stdio."""
    build_server(_default_handler()).run()


if __name__ == "__main__":  # pragma: no cover
    main()
