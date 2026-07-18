"""Numerical claim extraction from a draft answer.

Extracts ``(company, metric, value, unit, year)`` claims so the Verifier can
re-check each number against XBRL. The core is deterministic — regex for numbers
and scale words, proximity rules for the associated year, and keyword matching
for the metric and company — which keeps it fast and unit-testable offline.

An optional spaCy model and LLM can be layered in to improve company/metric
resolution, but they are enhancers: the extractor is fully functional without
them, degrading gracefully when neither is available.
"""

from __future__ import annotations

import re

from herald.logging import get_logger
from herald.models import Claim, ClaimUnit
from herald.retrieval.entity_resolver import COMPANY_NAMES, KNOWN_TICKERS
from herald.retrieval.query_router import detect_metric

logger = get_logger(__name__)

_NUMBER_RE = re.compile(
    r"(?P<dollar>\$)?\s?(?P<num>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<suffix>%|percent|billion|trillion|million|bn|tn)?",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(?:FY[- ]?)?(19\d{2}|20\d{2})\b", re.IGNORECASE)
_SCALE = {
    "billion": 1e9,
    "bn": 1e9,
    "trillion": 1e12,
    "tn": 1e12,
    "million": 1e6,
}
_BACKWARD_WINDOW = 100
_FORWARD_YEAR_WINDOW = 24
_MIN_YEAR = 1900
_MAX_YEAR = 2100


class ClaimExtractor:
    """Extracts verifiable numerical claims from answer text."""

    def extract(
        self,
        text: str,
        *,
        default_ticker: str | None = None,
        default_year: int | None = None,
    ) -> list[Claim]:
        """Extract numerical claims from a passage.

        Args:
            text: The draft answer text.
            default_ticker: Company to attribute a claim to when none is found
                near the number (typically the query's subject company).
            default_year: Fiscal year fallback when none is found near the number.

        Returns:
            Deduplicated claims with a resolved metric, company, and year.
        """
        seen: set[tuple[str, str, float, int, ClaimUnit]] = set()
        claims: list[Claim] = []
        for match in _NUMBER_RE.finditer(text):
            claim = self._build_claim(text, match, default_ticker, default_year)
            if claim is None:
                continue
            key = (claim.ticker, claim.metric, round(claim.value, 4), claim.year, claim.unit)
            if key not in seen:
                seen.add(key)
                claims.append(claim)
        logger.info("claim_extractor.completed", claims=len(claims))
        return claims

    def _build_claim(
        self,
        text: str,
        match: re.Match[str],
        default_ticker: str | None,
        default_year: int | None,
    ) -> Claim | None:
        """Assemble a claim from one number match, or ``None`` if incomplete."""
        # The metric and company almost always precede the number; the unit
        # qualifier ("per share") follows it.
        backward = text[max(0, match.start() - _BACKWARD_WINDOW) : match.start()].lower()
        forward = text[match.end() : match.end() + _FORWARD_YEAR_WINDOW].lower()
        value, unit = self._parse_value_unit(match, forward)
        if value is None or unit is None:
            return None
        metric = detect_metric(backward)
        ticker = self._detect_company(backward) or default_ticker
        year = self._nearest_year(text, match) or default_year
        if metric is None or ticker is None or year is None:
            return None
        return Claim(
            ticker=ticker,
            metric=metric,
            value=value,
            unit=unit,
            year=year,
            raw_text=match.group(0).strip(),
        )

    @staticmethod
    def _parse_value_unit(
        match: re.Match[str], window: str
    ) -> tuple[float | None, ClaimUnit | None]:
        """Parse the numeric value and normalise its unit and scale."""
        value = float(match.group("num").replace(",", ""))
        suffix = (match.group("suffix") or "").lower()
        if suffix in ("%", "percent"):
            return value, ClaimUnit.PCT
        scale = _SCALE.get(suffix)
        if scale is not None:
            return value * scale, ClaimUnit.USD
        if match.group("dollar"):
            unit = ClaimUnit.USD_PER_SHARE if "per share" in window else ClaimUnit.USD
            return value, unit
        # A bare 4-digit integer in the year range is almost certainly a year.
        if value.is_integer() and _MIN_YEAR <= value <= _MAX_YEAR:
            return None, None
        return value, ClaimUnit.PURE

    @staticmethod
    def _detect_company(window: str) -> str | None:
        """Detect a company by name or ticker within the window."""
        for name, ticker in COMPANY_NAMES.items():
            if name in window:
                return ticker
        for token in re.findall(r"\b[a-z]{1,5}\b", window):
            upper = str(token).upper()
            if upper in KNOWN_TICKERS:
                return upper
        return None

    @staticmethod
    def _nearest_year(text: str, match: re.Match[str]) -> int | None:
        """Prefer a year just after the number ('X% in FY2023'), else nearest."""
        forward = _YEAR_RE.search(text, match.end(), match.end() + _FORWARD_YEAR_WINDOW)
        if forward is not None:
            return int(forward.group(1))
        nearest: tuple[int, int] | None = None
        for candidate in _YEAR_RE.finditer(text):
            distance = abs(candidate.start() - match.start())
            if nearest is None or distance < nearest[0]:
                nearest = (distance, int(candidate.group(1)))
        return nearest[1] if nearest is not None else None
