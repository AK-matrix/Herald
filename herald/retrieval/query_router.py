"""Rule-based query router.

Chooses a retrieval path from the shape of a query, deterministically and
without an LLM call, so routing is fast, free, and auditable:

* a **numerical metric** scoped by a company and/or year -> ``xbrl_structured``
* a **quoted phrase** (exact entity/language) -> ``bm25_keyword``
* a **qualitative** question ("what does management say ...") -> ``dense_semantic``
* otherwise a blended -> ``hybrid``
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from herald.models import RetrievalType
from herald.retrieval.entity_resolver import COMPANY_NAMES, KNOWN_TICKERS

_YEAR_RE = re.compile(r"\b(?:FY[- ]?)?(19\d{2}|20\d{2})\b", re.IGNORECASE)
# Matches straight and curly quotes so quoted phrases in real queries are caught.
_QUOTED_RE = re.compile(r"[\"“‘']([^\"”’']{2,})[\"”’']")  # noqa: RUF001

# Metric key -> surface phrases, checked longest-first for specificity.
_METRIC_SYNONYMS: dict[str, tuple[str, ...]] = {
    "gross_margin_pct": ("gross margin",),
    "operating_margin_pct": ("operating margin",),
    "net_margin_pct": ("net margin", "profit margin"),
    "rd_intensity_pct": ("r&d intensity", "research intensity"),
    "research_and_development": ("research and development", "research & development", "r&d"),
    "operating_income": ("operating income", "operating profit"),
    "net_income": ("net income", "net profit", "net earnings"),
    "revenue": ("total net sales", "net sales", "revenue", "sales", "top line"),
    "eps_diluted": ("diluted eps", "earnings per share", "eps"),
    "total_assets": ("total assets",),
    "cash_and_equivalents": ("cash and cash equivalents", "cash and equivalents"),
    "operating_cash_flow": ("operating cash flow", "cash from operations"),
}

_QUALITATIVE_CUES: tuple[str, ...] = (
    "what does management",
    "management say",
    "management discuss",
    "attribute",
    "commentary",
    "outlook",
    "guidance",
    "strategy",
    "describe",
    "explain",
    "why did",
    "why does",
    "how does",
    "risk factor",
    "discuss",
    "sentiment",
    "narrative",
)


def detect_metric(lowered: str) -> str | None:
    """Return the most specific known metric whose surface phrase appears.

    Args:
        lowered: Lower-cased text to scan.

    Returns:
        The metric key of the longest matching phrase, or ``None``.
    """
    best: tuple[int, str] | None = None
    for metric, phrases in _METRIC_SYNONYMS.items():
        for phrase in phrases:
            if phrase in lowered and (best is None or len(phrase) > best[0]):
                best = (len(phrase), metric)
    return best[1] if best is not None else None


class RouteDecision(BaseModel):
    """The router's classification of a query."""

    retrieval_type: RetrievalType
    reason: str
    companies: list[str] = Field(default_factory=list)
    years: list[int] = Field(default_factory=list)
    metric: str | None = None


class QueryRouter:
    """Classifies a query into a retrieval path using deterministic rules."""

    def route(self, query: str) -> RouteDecision:
        """Return the retrieval path for a query.

        Args:
            query: The natural-language query or sub-question.

        Returns:
            A :class:`RouteDecision` capturing the path and the signals behind it.
        """
        lowered = query.lower()
        companies = self._detect_companies(query, lowered)
        years = self._detect_years(query)
        metric = self._detect_metric(lowered)
        has_quote = bool(_QUOTED_RE.search(query))
        is_qualitative = any(cue in lowered for cue in _QUALITATIVE_CUES)

        retrieval_type, reason = self._decide(
            has_quote=has_quote,
            metric=metric,
            companies=companies,
            years=years,
            is_qualitative=is_qualitative,
        )
        return RouteDecision(
            retrieval_type=retrieval_type,
            reason=reason,
            companies=companies,
            years=years,
            metric=metric,
        )

    @staticmethod
    def _decide(
        *,
        has_quote: bool,
        metric: str | None,
        companies: list[str],
        years: list[int],
        is_qualitative: bool,
    ) -> tuple[RetrievalType, str]:
        """Apply the routing rules in priority order."""
        if has_quote:
            return RetrievalType.BM25_KEYWORD, "quoted exact phrase favours keyword search"
        if metric is not None and (companies or years) and not is_qualitative:
            return (
                RetrievalType.XBRL_STRUCTURED,
                "numerical metric scoped by company/year resolves from XBRL",
            )
        if is_qualitative:
            return RetrievalType.DENSE_SEMANTIC, "qualitative question favours semantic retrieval"
        if metric is not None or companies:
            return RetrievalType.HYBRID, "mixed signals default to hybrid retrieval"
        return RetrievalType.HYBRID, "no strong signal; hybrid retrieval"

    @staticmethod
    def _detect_years(query: str) -> list[int]:
        """Extract four-digit years (optionally ``FY``-prefixed)."""
        return sorted({int(match) for match in _YEAR_RE.findall(query)})

    @staticmethod
    def _detect_companies(query: str, lowered: str) -> list[str]:
        """Detect companies by common name or explicit ticker."""
        found: set[str] = set()
        for name, ticker in COMPANY_NAMES.items():
            if name in lowered:
                found.add(ticker)
        for token in re.findall(r"\b[A-Z]{1,5}\b", query):
            if token in KNOWN_TICKERS:
                found.add(token)
        return sorted(found)

    @staticmethod
    def _detect_metric(lowered: str) -> str | None:
        """Return the most specific metric whose surface phrase appears."""
        return detect_metric(lowered)
