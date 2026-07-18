"""Reusable in-memory fakes for agent and graph tests.

These let unit and integration tests exercise real agent logic and the real
LangGraph wiring without any network calls to EDGAR or an LLM provider.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from herald.exceptions import EdgarError
from herald.llm import LLMClient, LLMResponse
from herald.models import FinancialFlag, FinancialResult, PeriodType, ScoredChunk
from herald.repositories import XBRLRepository


def _filler(sentinel: str) -> str:
    return f"{sentinel}. " + "Substantive disclosure text repeated for length. " * 5


def sample_10k_html() -> str:
    """A minimal but parseable 10-K with Item 1A / 7 / 8 sections."""
    return f"""
    <html><body>
      <table>
        <tr><td>Item 1A.</td><td>Risk Factors</td></tr>
        <tr><td>Item 7.</td><td>MD&amp;A</td></tr>
        <tr><td>Item 8.</td><td>Financials</td></tr>
      </table>
      <h2>Item 1A. Risk Factors</h2><p>{_filler("Supply chain disruption risk")}</p>
      <h2>Item 7. MD&amp;A</h2>
      <p>{_filler("Gross margin improved on a Services revenue mix shift")}</p>
      <h2>Item 8. Financial Statements</h2><p>{_filler("Consolidated statements")}</p>
      <h2>Item 9. Other</h2><p>{_filler("Other information")}</p>
    </body></html>
    """


def sample_submissions(entries: list[tuple[str, str, str, str, str]]) -> dict[str, Any]:
    """Build a submissions document from (form, accession, doc, report, filed) rows."""
    recent: dict[str, list[str]] = {
        "form": [],
        "accessionNumber": [],
        "primaryDocument": [],
        "reportDate": [],
        "filingDate": [],
    }
    for form, accession, document, report, filed in entries:
        recent["form"].append(form)
        recent["accessionNumber"].append(accession)
        recent["primaryDocument"].append(document)
        recent["reportDate"].append(report)
        recent["filingDate"].append(filed)
    return {"filings": {"recent": recent}}


class FakeEdgarClient:
    """Duck-typed EdgarClient returning canned CIK, submissions, and documents."""

    def __init__(
        self,
        *,
        cik: str = "0000320193",
        submissions: dict[str, Any] | None = None,
        document: str = "",
        unknown_tickers: frozenset[str] = frozenset(),
    ) -> None:
        self._cik = cik
        self._submissions = submissions or {"filings": {"recent": {}}}
        self._document = document
        self._unknown = unknown_tickers

    async def get_cik_for_ticker(self, ticker: str) -> str:
        if ticker.upper() in self._unknown:
            raise EdgarError(f"ticker {ticker!r} not found in EDGAR company map")
        return self._cik

    async def get_submissions(self, cik: str) -> dict[str, Any]:
        return self._submissions

    async def fetch_document(self, url: str) -> str:
        return self._document


class FakeLLMClient(LLMClient):
    """LLM client that returns a scripted response and records calls."""

    def __init__(self, response_text: str) -> None:
        self._text = response_text
        self.calls: list[tuple[str, str]] = []

    async def generate(self, system: str, user: str, *, model: str, max_tokens: int) -> LLMResponse:
        self.calls.append((system, user))
        return LLMResponse(text=self._text, model=model, input_tokens=10, output_tokens=20)


class ScriptedLLMClient(LLMClient):
    """Returns different output per agent, keyed on the calling agent's prompt.

    System prompts identify the agent ("planning module", "synthesis module",
    "verification"), letting one shared client serve distinct canned responses
    to each agent in a single graph run.
    """

    def __init__(
        self, *, planner: str = "{}", synthesizer: str = "{}", verifier: str = "{}"
    ) -> None:
        self._responses = {"planning": planner, "synthesis": synthesizer, "verif": verifier}
        self.calls: list[tuple[str, str]] = []

    async def generate(self, system: str, user: str, *, model: str, max_tokens: int) -> LLMResponse:
        self.calls.append((system, user))
        lowered = system.lower()
        for key, text in self._responses.items():
            if key in lowered:
                return LLMResponse(text=text, model=model, input_tokens=10, output_tokens=20)
        return LLMResponse(text="{}", model=model, input_tokens=10, output_tokens=20)


class FakeHybridRetriever:
    """Retriever returning preset chunks per ticker and recording queries."""

    def __init__(
        self, results_by_ticker: dict[str | None, list[ScoredChunk]] | None = None
    ) -> None:
        self._results = results_by_ticker or {}
        self.queries: list[tuple[str, str | None]] = []

    async def retrieve(
        self, query: str, *, ticker: str | None = None, top_k: int | None = None
    ) -> list[ScoredChunk]:
        self.queries.append((query, ticker))
        return self._results.get(ticker, self._results.get(None, []))


class FakeXBRLRepository(XBRLRepository):
    """XBRL repository returning registered values or a not-found result."""

    def __init__(self) -> None:
        self._values: dict[tuple[str, str, int], FinancialResult] = {}
        self._errors: set[tuple[str, str, int]] = set()

    def register(
        self,
        ticker: str,
        metric: str,
        fiscal_year: int,
        value: float,
        *,
        unit: str = "USD",
        concept: str = "us-gaap:Revenues",
        flag: FinancialFlag = FinancialFlag.FOUND,
    ) -> None:
        """Register a value to be returned for a (ticker, metric, year)."""
        self._values[(ticker.upper(), metric, fiscal_year)] = FinancialResult(
            ticker=ticker.upper(),
            metric=metric,
            value=value,
            unit=unit,
            period_type=PeriodType.ANNUAL,
            period_end_date=date(fiscal_year, 12, 31),
            fiscal_year=fiscal_year,
            source_filing_accession="acc-1",
            source_xbrl_concept=concept,
            confidence=0.99,
            flag=flag,
        )

    def fail(self, ticker: str, metric: str, fiscal_year: int) -> None:
        """Register a (ticker, metric, year) that raises on resolution."""
        self._errors.add((ticker.upper(), metric, fiscal_year))

    async def get_metric(self, ticker: str, metric: str, fiscal_year: int) -> FinancialResult:
        key = (ticker.upper(), metric, fiscal_year)
        if key in self._errors:
            raise EdgarError(f"forced failure for {key}")
        if key in self._values:
            return self._values[key]
        return FinancialResult(
            ticker=ticker.upper(),
            metric=metric,
            value=None,
            unit="usd",
            period_type=PeriodType.ANNUAL,
            period_end_date=None,
            fiscal_year=fiscal_year,
            source_filing_accession="",
            source_xbrl_concept="",
            confidence=0.0,
            flag=FinancialFlag.CONCEPT_NOT_IN_XBRL,
        )
