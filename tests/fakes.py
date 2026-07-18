"""Reusable in-memory fakes for agent and graph tests.

These let unit and integration tests exercise real agent logic and the real
LangGraph wiring without any network calls to EDGAR or an LLM provider.
"""

from __future__ import annotations

from datetime import date

from herald.exceptions import EdgarError
from herald.llm import LLMClient, LLMResponse
from herald.models import FinancialFlag, FinancialResult, PeriodType
from herald.repositories import XBRLRepository


class FakeLLMClient(LLMClient):
    """LLM client that returns a scripted response and records calls."""

    def __init__(self, response_text: str) -> None:
        self._text = response_text
        self.calls: list[tuple[str, str]] = []

    async def generate(self, system: str, user: str, *, model: str, max_tokens: int) -> LLMResponse:
        self.calls.append((system, user))
        return LLMResponse(text=self._text, model=model, input_tokens=10, output_tokens=20)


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
