"""MCP server: EDGAR filing retrieval.

Resolves tickers to CIKs, lists a company's filings, and fetches the canonical
sections of a specific 10-K via HERALD's EDGAR client and section parser.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from mcp.server.fastmcp import FastMCP

from herald.config import Settings
from herald.exceptions import HeraldError
from herald.ingestion.edgar_client import EdgarClient
from herald.ingestion.section_parser import SectionParser
from herald.logging import get_logger
from mcp_servers._runtime import bootstrap

logger = get_logger(__name__)

_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"
_DEFAULT_MAX_CHARS = 8000


def _document_url(cik: str, accession: str, primary_document: str) -> str:
    return f"{_ARCHIVES_BASE}/{int(cik)}/{accession.replace('-', '')}/{primary_document}"


def _parse_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _iter_recent(submissions: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten a submissions ``recent`` block into per-filing dicts."""
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    filings: list[dict[str, Any]] = []
    for index, form in enumerate(forms):
        report = _parse_date(recent.get("reportDate", [])[index])
        filings.append(
            {
                "form": form,
                "accession": recent.get("accessionNumber", [])[index],
                "primary_document": recent.get("primaryDocument", [])[index],
                "report_date": report,
                "filing_date": recent.get("filingDate", [])[index],
            }
        )
    return filings


class FilingHandler:
    """Tool logic for the filings server."""

    def __init__(self, edgar: EdgarClient, parser: SectionParser) -> None:
        self._edgar = edgar
        self._parser = parser

    async def resolve_ticker(self, ticker: str) -> dict[str, Any]:
        """Resolve a ticker to its zero-padded CIK."""
        try:
            cik = await self._edgar.get_cik_for_ticker(ticker)
        except HeraldError as exc:
            return {"error": str(exc)}
        return {"ticker": ticker.upper(), "cik": cik}

    async def list_filings(
        self, ticker: str, form_type: str = "10-K", limit: int = 5
    ) -> dict[str, Any]:
        """List a company's most recent filings of a given form type."""
        try:
            cik = await self._edgar.get_cik_for_ticker(ticker)
            submissions = await self._edgar.get_submissions(cik)
        except HeraldError as exc:
            return {"error": str(exc)}
        matches = [f for f in _iter_recent(submissions) if f["form"] == form_type][:limit]
        return {
            "ticker": ticker.upper(),
            "cik": cik,
            "filings": [
                {
                    "form": f["form"],
                    "accession": f["accession"],
                    "report_date": f["report_date"].isoformat() if f["report_date"] else None,
                    "filing_date": f["filing_date"],
                    "primary_document": f["primary_document"],
                }
                for f in matches
            ],
        }

    async def get_filing_sections(
        self, ticker: str, fiscal_year: int, max_chars: int = _DEFAULT_MAX_CHARS
    ) -> dict[str, Any]:
        """Fetch and parse the canonical sections of a company's 10-K for a year."""
        try:
            cik = await self._edgar.get_cik_for_ticker(ticker)
            submissions = await self._edgar.get_submissions(cik)
            filing = self._find_10k(submissions, fiscal_year)
            if filing is None:
                return {"error": f"no 10-K found for {ticker.upper()} FY{fiscal_year}"}
            html = await self._edgar.fetch_document(
                _document_url(cik, filing["accession"], filing["primary_document"])
            )
            sections = self._parser.parse(html)
        except HeraldError as exc:
            return {"error": str(exc)}
        return {
            "ticker": ticker.upper(),
            "fiscal_year": fiscal_year,
            "accession": filing["accession"],
            "sections": [
                {
                    "section": section.value,
                    "char_count": len(text),
                    "truncated": len(text) > max_chars,
                    "text": text[:max_chars],
                }
                for section, text in sections.items()
            ],
        }

    @staticmethod
    def _find_10k(submissions: dict[str, Any], fiscal_year: int) -> dict[str, Any] | None:
        for filing in _iter_recent(submissions):
            report = filing["report_date"]
            if filing["form"] == "10-K" and report is not None and report.year == fiscal_year:
                return filing
        return None


def build_server(handler: FilingHandler) -> FastMCP:
    """Register the filing tools on a FastMCP server."""
    server = FastMCP("herald-filings")

    @server.tool()
    async def resolve_ticker(ticker: str) -> dict[str, Any]:
        """Resolve a ticker symbol to its SEC CIK."""
        return await handler.resolve_ticker(ticker)

    @server.tool()
    async def list_filings(ticker: str, form_type: str = "10-K", limit: int = 5) -> dict[str, Any]:
        """List a company's recent filings of a form type (default 10-K)."""
        return await handler.list_filings(ticker, form_type, limit)

    @server.tool()
    async def get_filing_sections(
        ticker: str, fiscal_year: int, max_chars: int = _DEFAULT_MAX_CHARS
    ) -> dict[str, Any]:
        """Fetch the canonical sections (Item 1A, 7, 8, ...) of a 10-K.

        Args:
            ticker: Company ticker.
            fiscal_year: Fiscal year of the 10-K.
            max_chars: Per-section text truncation limit.
        """
        return await handler.get_filing_sections(ticker, fiscal_year, max_chars)

    return server


def _default_handler() -> FilingHandler:
    settings: Settings = bootstrap()
    return FilingHandler(EdgarClient(settings), SectionParser())


def main() -> None:
    """Run the filings MCP server over stdio."""
    build_server(_default_handler()).run()


if __name__ == "__main__":  # pragma: no cover
    main()
