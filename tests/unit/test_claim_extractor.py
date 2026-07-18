"""Unit tests for numerical claim extraction."""

from __future__ import annotations

import pytest

from herald.agents.claim_extractor import ClaimExtractor
from herald.models import ClaimUnit


@pytest.fixture
def extractor() -> ClaimExtractor:
    return ClaimExtractor()


def test_extracts_single_claim(extractor: ClaimExtractor) -> None:
    claims = extractor.extract("Apple's gross margin was 44.1% in FY2023.")
    assert len(claims) == 1
    claim = claims[0]
    assert claim.ticker == "AAPL"
    assert claim.metric == "gross_margin_pct"
    assert claim.value == pytest.approx(44.1)
    assert claim.unit is ClaimUnit.PCT
    assert claim.year == 2023


def test_extracts_two_claims_with_distinct_metrics(extractor: ClaimExtractor) -> None:
    text = "Apple revenue was $383.285 billion and net income was $97.0 billion in FY2023."
    claims = extractor.extract(text)
    by_metric = {c.metric: c for c in claims}
    assert set(by_metric) == {"revenue", "net_income"}
    assert by_metric["revenue"].value == pytest.approx(383_285_000_000)
    assert by_metric["net_income"].value == pytest.approx(97_000_000_000)


def test_percentages_get_pct_unit(extractor: ClaimExtractor) -> None:
    claims = extractor.extract("Apple gross margin rose from 41.8% in FY2021 to 44.1% in FY2023.")
    assert len(claims) == 2
    assert all(c.unit is ClaimUnit.PCT for c in claims)
    assert {c.year for c in claims} == {2021, 2023}
    assert {round(c.value, 1) for c in claims} == {41.8, 44.1}


def test_scale_words_normalised(extractor: ClaimExtractor) -> None:
    billion = extractor.extract("Apple revenue was $383.285 billion in FY2023.")
    assert billion[0].value == pytest.approx(383_285_000_000)
    trillion = extractor.extract("Apple total assets were $1.5 trillion in FY2023.")
    assert trillion[0].value == pytest.approx(1_500_000_000_000)


def test_years_are_not_extracted_as_values(extractor: ClaimExtractor) -> None:
    # The bare "2023" must not become a spurious claim.
    claims = extractor.extract("Apple's gross margin was 44.1% in FY2023.")
    assert all(c.value != 2023 for c in claims)


def test_uses_defaults_when_company_absent(extractor: ClaimExtractor) -> None:
    claims = extractor.extract("Gross margin was 44.1% in FY2023.", default_ticker="AAPL")
    assert claims[0].ticker == "AAPL"
