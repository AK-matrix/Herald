"""MCP server: SEC EDGAR full-text search across all filers.

HERALD's "web" search is scoped to the corpus that matters for financial
document intelligence: the SEC EDGAR full-text index. It finds filings across
*all* companies mentioning a phrase — complementary to ``search_documents``,
which searches within one company. A general web-search provider could be
substituted behind the same tool interface.
"""

from __future__ import annotations

from types import TracebackType
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

from herald.config import Settings
from herald.logging import get_logger
from herald.production.rate_limiter import AsyncTokenBucket
from mcp_servers._runtime import bootstrap

logger = get_logger(__name__)

_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
_TIMEOUT_SECONDS = 30.0


def _format_hit(hit: dict[str, Any]) -> dict[str, Any]:
    """Extract the useful fields from an EDGAR full-text search hit."""
    source = hit.get("_source", {})
    return {
        "companies": source.get("display_names", []),
        "form": source.get("root_forms") or source.get("file_type"),
        "filed": source.get("file_date"),
        "ciks": source.get("ciks", []),
        "document_id": hit.get("_id"),
    }


class FullTextSearchHandler:
    """Tool logic for the EDGAR full-text search server."""

    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(
            headers={"User-Agent": settings.edgar_user_agent}, timeout=_TIMEOUT_SECONDS
        )
        self._rate = AsyncTokenBucket(settings.edgar_rate_limit_per_sec)

    async def __aenter__(self) -> FullTextSearchHandler:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._owns_client:
            await self._http.aclose()

    async def search(
        self, query: str, forms: list[str] | None = None, limit: int = 10
    ) -> dict[str, Any]:
        """Run a full-text search over EDGAR filings."""
        params = {"q": query, "forms": ",".join(forms or ["10-K"])}
        await self._rate.acquire()
        try:
            response = await self._http.get(_SEARCH_URL, params=params)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            return {"error": f"EDGAR full-text search failed: {exc}"}
        payload = response.json()
        hits = payload.get("hits", {})
        return {
            "query": query,
            "total": hits.get("total", {}).get("value", 0),
            "results": [_format_hit(hit) for hit in hits.get("hits", [])[:limit]],
        }


def build_server(handler: FullTextSearchHandler) -> FastMCP:
    """Register the full-text search tool on a FastMCP server."""
    server = FastMCP("herald-fulltext")

    @server.tool()
    async def search_filings_fulltext(
        query: str, forms: list[str] | None = None, limit: int = 10
    ) -> dict[str, Any]:
        """Search the SEC EDGAR full-text index across all companies.

        Args:
            query: Phrase to search for (quote multi-word phrases for exactness).
            forms: Filing form types to restrict to (default ["10-K"]).
            limit: Maximum number of hits to return.
        """
        return await handler.search(query, forms, limit)

    return server


def _default_handler() -> FullTextSearchHandler:
    settings: Settings = bootstrap()
    return FullTextSearchHandler(settings)


def main() -> None:
    """Run the EDGAR full-text search MCP server over stdio."""
    build_server(_default_handler()).run()


if __name__ == "__main__":  # pragma: no cover
    main()
