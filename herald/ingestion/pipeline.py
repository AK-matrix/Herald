"""End-to-end ingestion pipeline: EDGAR -> parse -> chunk -> store.

Given a ticker and target fiscal years, the pipeline locates each 10-K in the
company's submission index, fetches the primary document, splits it into
canonical sections, chunks each section with metadata, and persists the chunks.
Every stage emits structured progress logs so a long ingestion run is
observable, and per-filing failures are isolated so one bad filing does not
abort the batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from herald.config import Settings
from herald.exceptions import IngestionError
from herald.ingestion.chunker import Chunker
from herald.ingestion.edgar_client import EdgarClient
from herald.ingestion.section_parser import SectionParser
from herald.logging import get_logger
from herald.models import FilingRef, SectionId
from herald.repositories import ChunkRepository

logger = get_logger(__name__)

_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"


class IngestionResult(BaseModel):
    """Outcome of ingesting a single filing."""

    ticker: str
    fiscal_year: int
    accession: str
    sections: list[SectionId] = Field(default_factory=list)
    chunk_count: int = 0
    status: Literal["ingested", "error"] = "ingested"
    detail: str = ""


@dataclass(frozen=True, slots=True)
class _FilingEntry:
    """A 10-K located in the submissions index."""

    accession: str
    primary_document: str
    report_date: date
    filing_date: date
    fiscal_year: int


def _parse_date(value: Any) -> date | None:
    """Parse an ISO date string, returning ``None`` on failure."""
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _document_url(cik: str, accession: str, primary_document: str) -> str:
    """Build the absolute URL of a filing's primary document."""
    return f"{_ARCHIVES_BASE}/{int(cik)}/{accession.replace('-', '')}/{primary_document}"


def _find_filings(submissions: dict[str, Any], years: set[int]) -> list[_FilingEntry]:
    """Extract the 10-K entries matching the requested fiscal years.

    Keeps the first (most recently filed) 10-K per fiscal year.
    """
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    entries: dict[int, _FilingEntry] = {}
    for index, form in enumerate(forms):
        if form != "10-K":
            continue
        report_date = _parse_date(recent.get("reportDate", [])[index])
        if report_date is None or report_date.year not in years:
            continue
        if report_date.year in entries:
            continue
        entries[report_date.year] = _FilingEntry(
            accession=recent.get("accessionNumber", [])[index],
            primary_document=recent.get("primaryDocument", [])[index],
            report_date=report_date,
            filing_date=_parse_date(recent.get("filingDate", [])[index]) or report_date,
            fiscal_year=report_date.year,
        )
    return [entries[year] for year in sorted(entries)]


class IngestionPipeline:
    """Coordinates fetching, parsing, chunking, and storing filings."""

    def __init__(
        self,
        edgar: EdgarClient,
        parser: SectionParser,
        chunker: Chunker,
        chunk_repo: ChunkRepository,
        settings: Settings,
    ) -> None:
        """Initialise the pipeline with injected collaborators."""
        self._edgar = edgar
        self._parser = parser
        self._chunker = chunker
        self._chunks = chunk_repo
        self._settings = settings

    async def ingest_company(self, ticker: str, years: list[int]) -> list[IngestionResult]:
        """Ingest every requested 10-K for one company.

        Args:
            ticker: Company ticker symbol.
            years: Fiscal years to ingest.

        Returns:
            One :class:`IngestionResult` per located filing.
        """
        symbol = ticker.upper()
        cik = await self._edgar.get_cik_for_ticker(symbol)
        submissions = await self._edgar.get_submissions(cik)
        entries = _find_filings(submissions, set(years))
        logger.info("pipeline.company_start", ticker=symbol, cik=cik, filings=len(entries))
        results: list[IngestionResult] = []
        for position, entry in enumerate(entries, start=1):
            logger.info(
                "pipeline.filing_start",
                ticker=symbol,
                fiscal_year=entry.fiscal_year,
                progress=f"{position}/{len(entries)}",
            )
            results.append(await self._ingest_filing(symbol, cik, entry))
        total_chunks = sum(r.chunk_count for r in results)
        logger.info(
            "pipeline.company_complete",
            ticker=symbol,
            filings=len(results),
            total_chunks=total_chunks,
        )
        return results

    async def _ingest_filing(self, ticker: str, cik: str, entry: _FilingEntry) -> IngestionResult:
        """Fetch, parse, chunk, and store one filing, isolating failures."""
        try:
            url = _document_url(cik, entry.accession, entry.primary_document)
            html = await self._edgar.fetch_document(url)
            sections = self._parser.parse(html)
            filing = self._build_filing_ref(ticker, cik, entry)
            chunks = self._chunker.chunk_filing(filing, sections)
            await self._chunks.add(chunks)
            logger.info(
                "pipeline.filing_ingested",
                ticker=ticker,
                fiscal_year=entry.fiscal_year,
                sections=len(sections),
                chunks=len(chunks),
            )
            return IngestionResult(
                ticker=ticker,
                fiscal_year=entry.fiscal_year,
                accession=entry.accession,
                sections=sorted(sections, key=lambda s: s.value),
                chunk_count=len(chunks),
                status="ingested",
            )
        except IngestionError as exc:
            logger.error(
                "pipeline.filing_failed",
                ticker=ticker,
                fiscal_year=entry.fiscal_year,
                error=str(exc),
            )
            return IngestionResult(
                ticker=ticker,
                fiscal_year=entry.fiscal_year,
                accession=entry.accession,
                status="error",
                detail=str(exc),
            )

    @staticmethod
    def _build_filing_ref(ticker: str, cik: str, entry: _FilingEntry) -> FilingRef:
        """Assemble the :class:`~herald.models.FilingRef` for a filing."""
        return FilingRef(
            ticker=ticker,
            cik=cik,
            accession=entry.accession,
            form_type="10-K",
            fiscal_year=entry.fiscal_year,
            period_end_date=entry.report_date,
            filing_date=entry.filing_date,
        )
