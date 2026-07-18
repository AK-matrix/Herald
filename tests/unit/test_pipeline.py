"""Unit tests for the ingestion pipeline (no real network calls)."""

from __future__ import annotations

from typing import Any

from herald.config import Settings
from herald.exceptions import EdgarError
from herald.ingestion.chunker import Chunker
from herald.ingestion.pipeline import IngestionPipeline
from herald.ingestion.section_parser import SectionParser
from herald.models import SectionId
from herald.storage import InMemoryChunkRepository


def _filler(sentinel: str) -> str:
    return (
        f"{sentinel}. " + "Substantive disclosure text repeated to clear the minimum length. " * 4
    )


def _ten_k_html() -> str:
    return f"""
    <html><body>
      <table>
        <tr><td>Item 1A.</td><td>Risk Factors</td></tr>
        <tr><td>Item 7.</td><td>MD&amp;A</td></tr>
        <tr><td>Item 8.</td><td>Financials</td></tr>
      </table>
      <h2>Item 1A. Risk Factors</h2><p>{_filler("RISK")}</p>
      <h2>Item 7. MD&amp;A</h2><p>{_filler("MDNA")}</p>
      <h2>Item 8. Financial Statements</h2><p>{_filler("FIN")}</p>
      <h2>Item 9. Other</h2><p>{_filler("OTHER")}</p>
    </body></html>
    """


def _submissions(entries: list[tuple[str, str, str, str, str]]) -> dict[str, Any]:
    recent: dict[str, list[str]] = {
        "form": [],
        "accessionNumber": [],
        "primaryDocument": [],
        "reportDate": [],
        "filingDate": [],
    }
    for form, accn, doc, report, filed in entries:
        recent["form"].append(form)
        recent["accessionNumber"].append(accn)
        recent["primaryDocument"].append(doc)
        recent["reportDate"].append(report)
        recent["filingDate"].append(filed)
    return {"filings": {"recent": recent}}


class _FakeEdgar:
    def __init__(
        self,
        cik: str,
        submissions: dict[str, Any],
        fail_accessions: frozenset[str] = frozenset(),
    ) -> None:
        self._cik = cik
        self._subs = submissions
        self._fail = fail_accessions

    async def get_cik_for_ticker(self, ticker: str) -> str:
        return self._cik

    async def get_submissions(self, cik: str) -> dict[str, Any]:
        return self._subs

    async def fetch_document(self, url: str) -> str:
        for accession in ("0000320193-23-000106", "0000320193-22-000108"):
            if accession.replace("-", "") in url:
                if accession in self._fail:
                    raise EdgarError(f"failed to fetch {accession}")
                return _ten_k_html()
        raise EdgarError("document not found")


def _pipeline(edgar: _FakeEdgar, settings: Settings) -> IngestionPipeline:
    return IngestionPipeline(
        edgar=edgar,  # type: ignore[arg-type]
        parser=SectionParser(),
        chunker=Chunker(target_tokens=40, overlap_tokens=8, min_tokens=10),
        chunk_repo=InMemoryChunkRepository(),
        settings=settings,
    )


def _two_year_submissions() -> dict[str, Any]:
    return _submissions(
        [
            ("10-K", "0000320193-23-000106", "aapl.htm", "2023-09-30", "2023-11-03"),
            ("10-K", "0000320193-22-000108", "aapl.htm", "2022-09-24", "2022-10-28"),
            ("8-K", "0000320193-23-000999", "ignore.htm", "2023-05-01", "2023-05-01"),
        ]
    )


async def test_ingests_requested_years(settings: Settings) -> None:
    edgar = _FakeEdgar("0000320193", _two_year_submissions())
    pipeline = _pipeline(edgar, settings)
    repo = pipeline._chunks  # type: ignore[attr-defined]

    results = await pipeline.ingest_company("AAPL", [2023, 2022])

    assert len(results) == 2
    assert {r.fiscal_year for r in results} == {2022, 2023}
    assert all(r.status == "ingested" for r in results)
    for result in results:
        assert SectionId.ITEM_7 in result.sections
        assert result.chunk_count > 0
    assert await repo.count() == sum(r.chunk_count for r in results)


async def test_ignores_non_10k_and_unrequested_years(settings: Settings) -> None:
    edgar = _FakeEdgar("0000320193", _two_year_submissions())
    pipeline = _pipeline(edgar, settings)
    results = await pipeline.ingest_company("AAPL", [2023])
    assert len(results) == 1
    assert results[0].fiscal_year == 2023


async def test_per_filing_failure_is_isolated(settings: Settings) -> None:
    edgar = _FakeEdgar(
        "0000320193",
        _two_year_submissions(),
        fail_accessions=frozenset({"0000320193-22-000108"}),
    )
    pipeline = _pipeline(edgar, settings)
    repo = pipeline._chunks  # type: ignore[attr-defined]

    results = await pipeline.ingest_company("AAPL", [2023, 2022])

    by_year = {r.fiscal_year: r for r in results}
    assert by_year[2023].status == "ingested"
    assert by_year[2022].status == "error"
    assert "failed to fetch" in by_year[2022].detail
    # Only the successful filing's chunks were stored.
    stored = await repo.get_all()
    assert all(c.fiscal_year == 2023 for c in stored)
