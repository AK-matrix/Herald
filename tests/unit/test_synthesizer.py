"""Unit tests for the Synthesizer agent."""

from __future__ import annotations

import json
from datetime import date

from herald.agents.synthesizer import SynthesizerAgent
from herald.config import Settings
from herald.models import FinancialFlag, FinancialResult, PeriodType, SynthesizedAnswer
from tests.fakes import FakeLLMClient


def _financial(
    metric: str, value: float | None, *, found: bool = True, year: int = 2023
) -> FinancialResult:
    return FinancialResult(
        ticker="AAPL",
        metric=metric,
        value=value,
        unit="USD",
        period_type=PeriodType.ANNUAL,
        period_end_date=date(year, 9, 30) if found else None,
        fiscal_year=year,
        source_filing_accession="acc-1" if found else "",
        source_xbrl_concept="us-gaap:Revenues" if found else "",
        confidence=0.99 if found else 0.0,
        flag=FinancialFlag.FOUND if found else FinancialFlag.CONCEPT_NOT_IN_XBRL,
    )


_VALID_ANSWER = {
    "answer": "Apple revenue was $383,285M in FY2023.",
    "key_figures": [
        {
            "label": "AAPL revenue FY2023",
            "value": 383_285_000_000,
            "unit": "USD",
            "fiscal_year": 2023,
            "source_xbrl_concept": "us-gaap:Revenues",
            "source_filing_accession": "acc-1",
        }
    ],
    "sources_used": [],
    "gaps": [],
}


async def test_parses_structured_answer(settings: Settings) -> None:
    agent = SynthesizerAgent(FakeLLMClient(json.dumps(_VALID_ANSWER)), settings)
    state = {
        "query": "What was Apple revenue in FY2023?",
        "financial_results": [_financial("revenue", 383_285_000_000)],
        "retrieved_chunks": [],
    }
    update = await agent.run(state)
    draft = update["draft"]
    assert isinstance(draft, SynthesizedAnswer)
    assert draft.key_figures[0].value == 383_285_000_000


async def test_fallback_builds_answer_from_financials(settings: Settings) -> None:
    agent = SynthesizerAgent(FakeLLMClient("sorry, no JSON here"), settings)
    state = {
        "query": "Apple revenue and R&D FY2023",
        "financial_results": [
            _financial("revenue", 383_285_000_000),
            _financial("operating_cash_flow", None, found=False),
        ],
        "retrieved_chunks": [],
    }
    update = await agent.run(state)
    draft = update["draft"]
    assert len(draft.key_figures) == 1  # only the found metric
    assert draft.key_figures[0].label == "AAPL revenue FY2023"
    assert any("operating_cash_flow" in gap for gap in draft.gaps)
    assert draft.answer  # non-empty


async def test_corrections_are_included_in_prompt(settings: Settings) -> None:
    llm = FakeLLMClient(json.dumps(_VALID_ANSWER))
    agent = SynthesizerAgent(llm, settings)
    state = {
        "query": "Apple revenue FY2023",
        "financial_results": [_financial("revenue", 383_285_000_000)],
        "retrieved_chunks": [],
        "corrections": ["revenue should be 383285000000 not 400000000000"],
    }
    await agent.run(state)
    _system, user_prompt = llm.calls[0]
    assert "CORRECTIONS" in user_prompt
    assert "383285000000" in user_prompt
