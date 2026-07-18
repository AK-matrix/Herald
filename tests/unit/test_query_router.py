"""Unit tests for the rule-based query router."""

from __future__ import annotations

import pytest

from herald.models import RetrievalType
from herald.retrieval.query_router import QueryRouter


@pytest.fixture
def router() -> QueryRouter:
    return QueryRouter()


def test_metric_company_year_routes_to_xbrl(router: QueryRouter) -> None:
    decision = router.route("What was Apple's total net sales in FY2023?")
    assert decision.retrieval_type is RetrievalType.XBRL_STRUCTURED
    assert decision.metric == "revenue"
    assert "AAPL" in decision.companies
    assert 2023 in decision.years


def test_management_commentary_routes_to_dense(router: QueryRouter) -> None:
    decision = router.route("What does management say about Apple's supply chain risks?")
    assert decision.retrieval_type is RetrievalType.DENSE_SEMANTIC


def test_quoted_company_routes_to_bm25(router: QueryRouter) -> None:
    decision = router.route('Find filings mentioning "Apple" as a competitor')
    assert decision.retrieval_type is RetrievalType.BM25_KEYWORD


def test_bare_metric_and_company_without_year_is_xbrl(router: QueryRouter) -> None:
    decision = router.route("Microsoft gross margin")
    assert decision.retrieval_type is RetrievalType.XBRL_STRUCTURED
    assert decision.metric == "gross_margin_pct"
    assert decision.companies == ["MSFT"]


def test_open_question_defaults_to_hybrid(router: QueryRouter) -> None:
    decision = router.route("Summarize the competitive landscape for cloud vendors")
    assert decision.retrieval_type is RetrievalType.HYBRID


def test_ticker_detected_directly(router: QueryRouter) -> None:
    decision = router.route("NVDA revenue 2022")
    assert "NVDA" in decision.companies
    assert decision.retrieval_type is RetrievalType.XBRL_STRUCTURED
