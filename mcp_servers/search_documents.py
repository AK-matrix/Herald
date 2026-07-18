"""MCP server: keyword search over a company's filings.

Ingests the requested company's 10-Ks on demand (fetch -> parse -> chunk), builds
an in-memory BM25 index, and returns the most relevant section-aware chunks. It
is fully self-contained: no vector database or embedding API is required, only
EDGAR access.
"""

from __future__ import annotations

import asyncio
from typing import Any

from mcp.server.fastmcp import FastMCP

from herald.config import Settings
from herald.exceptions import HeraldError
from herald.ingestion.chunker import Chunker
from herald.ingestion.edgar_client import EdgarClient
from herald.ingestion.pipeline import IngestionPipeline
from herald.ingestion.section_parser import SectionParser
from herald.logging import get_logger
from herald.retrieval.bm25_index import BM25Index
from herald.storage import InMemoryChunkRepository
from mcp_servers._runtime import bootstrap

logger = get_logger(__name__)

_DEFAULT_YEARS = [2023, 2022, 2021]
_SNIPPET_CHARS = 600


class DocumentSearchHandler:
    """Tool logic for the document-search server with on-demand indexing."""

    def __init__(self, edgar: EdgarClient, settings: Settings) -> None:
        self._settings = settings
        self._repo = InMemoryChunkRepository()
        self._pipeline = IngestionPipeline(edgar, SectionParser(), Chunker(), self._repo, settings)
        self._bm25 = BM25Index(settings.bm25_top_k)
        self._indexed: set[str] = set()
        self._lock = asyncio.Lock()

    async def search(
        self,
        query: str,
        ticker: str,
        years: list[int] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Search a company's filings for the most relevant chunks."""
        try:
            await self._ensure_indexed(ticker, years or _DEFAULT_YEARS)
        except HeraldError as exc:
            return {"error": str(exc)}
        chunks = await self._repo.get_all()
        if not chunks:
            return {"query": query, "ticker": ticker.upper(), "results": []}
        results = await self._bm25.search(query, top_k=top_k, ticker=ticker.upper())
        return {
            "query": query,
            "ticker": ticker.upper(),
            "results": [
                {
                    "chunk_id": scored.chunk.id,
                    "section": scored.chunk.section.value,
                    "fiscal_year": scored.chunk.fiscal_year,
                    "score": round(scored.score, 4),
                    "text": scored.chunk.text[:_SNIPPET_CHARS],
                }
                for scored in results
            ],
        }

    async def _ensure_indexed(self, ticker: str, years: list[int]) -> None:
        """Ingest and index a company once, rebuilding BM25 over all chunks."""
        symbol = ticker.upper()
        async with self._lock:
            if symbol in self._indexed:
                return
            await self._pipeline.ingest_company(symbol, years)
            self._indexed.add(symbol)
            chunks = await self._repo.get_all()
            if chunks:
                self._bm25.build(chunks)


def build_server(handler: DocumentSearchHandler) -> FastMCP:
    """Register the document-search tool on a FastMCP server."""
    server = FastMCP("herald-documents")

    @server.tool()
    async def search_filings(
        query: str,
        ticker: str,
        years: list[int] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Search a company's 10-K filings for passages relevant to a query.

        Args:
            query: What to search for (e.g. "gross margin drivers").
            ticker: Company ticker to scope the search to.
            years: Fiscal years to index (defaults to the last three).
            top_k: Maximum number of passages to return.
        """
        return await handler.search(query, ticker, years, top_k)

    return server


def _default_handler() -> DocumentSearchHandler:
    settings: Settings = bootstrap()
    return DocumentSearchHandler(EdgarClient(settings), settings)


def main() -> None:
    """Run the document-search MCP server over stdio."""
    build_server(_default_handler()).run()


if __name__ == "__main__":  # pragma: no cover
    main()
