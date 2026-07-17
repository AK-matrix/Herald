"""Shared Pydantic data contracts used across HERALD subsystems.

Every model that crosses an agent, retrieval, or ingestion boundary lives here
so there is a single source of truth for the wire format. Agent-private helper
structures stay inside their own modules; anything shared is defined here.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, computed_field

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class RetrievalType(StrEnum):
    """Retrieval path selected for a sub-question."""

    XBRL_STRUCTURED = "xbrl_structured"
    DENSE_SEMANTIC = "dense_semantic"
    BM25_KEYWORD = "bm25_keyword"
    HYBRID = "hybrid"


class RetrievalStrategy(StrEnum):
    """Top-level strategy chosen by the Planner for the whole query."""

    FINANCIAL_PRIMARY = "financial_primary"
    TEXT_PRIMARY = "text_primary"
    COMPARATIVE = "comparative"


class Complexity(StrEnum):
    """Estimated query complexity, used to size the execution plan."""

    SIMPLE = "simple"
    MULTI_HOP = "multi_hop"
    COMPARATIVE = "comparative"


class SectionId(StrEnum):
    """Canonical 10-K sections HERALD indexes with section-aware chunking."""

    ITEM_1 = "item_1"  # Business
    ITEM_1A = "item_1a"  # Risk Factors
    ITEM_7 = "item_7"  # MD&A
    ITEM_7A = "item_7a"  # Quantitative/Qualitative Market Risk
    ITEM_8 = "item_8"  # Financial Statements
    UNKNOWN = "unknown"


class PeriodType(StrEnum):
    """XBRL fact period granularity."""

    ANNUAL = "annual"
    QUARTERLY = "quarterly"


class FinancialFlag(StrEnum):
    """Outcome flag attached to a :class:`FinancialResult`."""

    FOUND = "found"
    CONCEPT_NOT_IN_XBRL = "concept_not_in_xbrl"
    MULTIPLE_SEGMENTS = "multiple_segments"
    RESTATEMENT_FOUND = "restatement_found"
    NOT_FOUND = "not_found"


class ClaimUnit(StrEnum):
    """Normalised unit for an extracted numerical claim."""

    USD = "usd"
    PCT = "pct"
    USD_PER_SHARE = "usd_per_share"
    SHARES = "shares"
    RATIO = "ratio"
    PURE = "pure"


class VerificationStatus(StrEnum):
    """Result of verifying one claim against independent XBRL data."""

    PASS = "pass"
    APPROX = "approx"
    MISMATCH = "mismatch"
    NOT_VERIFIABLE = "not_verifiable"


class RetrievalSource(StrEnum):
    """Which stage produced a scored chunk (for provenance/debugging)."""

    BM25 = "bm25"
    DENSE = "dense"
    FUSED = "fused"
    RERANK = "rerank"


# ---------------------------------------------------------------------------
# Ingestion / corpus
# ---------------------------------------------------------------------------


class FilingRef(BaseModel):
    """Identifies a single SEC filing in the corpus."""

    ticker: str
    cik: str
    accession: str
    form_type: str = "10-K"
    fiscal_year: int
    period_end_date: date
    filing_date: date


class Chunk(BaseModel):
    """A section-aware text chunk with full provenance metadata.

    The metadata (ticker, fiscal year, section) travels with the chunk through
    every retrieval stage so results can be filtered per company and so the
    Synthesizer knows whether a passage came from MD&A or Risk Factors.
    """

    id: str
    filing_accession: str
    ticker: str
    fiscal_year: int
    section: SectionId
    text: str
    char_start: int
    char_end: int
    token_count: int


class ScoredChunk(BaseModel):
    """A chunk paired with a relevance score from a retrieval stage."""

    chunk: Chunk
    score: float
    source: RetrievalSource


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


class SubQuestion(BaseModel):
    """One decomposed sub-question with its retrieval routing."""

    id: str
    question: str
    retrieval_type: RetrievalType
    target_companies: list[str] = Field(default_factory=list)
    target_years: list[int] = Field(default_factory=list)
    target_filing_types: list[str] = Field(default_factory=lambda: ["10-K"])
    is_numerical: bool = False
    xbrl_concept_hint: str | None = None


class ExecutionPlan(BaseModel):
    """Structured decomposition of a raw query produced by the Planner."""

    sub_questions: list[SubQuestion]
    dependency_graph: dict[str, list[str]] = Field(default_factory=dict)
    retrieval_strategy: RetrievalStrategy
    estimated_complexity: Complexity

    @computed_field  # type: ignore[prop-decorator]
    @property
    def sub_question_count(self) -> int:
        """Number of sub-questions in the plan."""
        return len(self.sub_questions)


# ---------------------------------------------------------------------------
# Financial agent
# ---------------------------------------------------------------------------


class FinancialResult(BaseModel):
    """A single structured numerical fact retrieved from EDGAR XBRL."""

    ticker: str
    metric: str
    value: float | None
    unit: str
    period_type: PeriodType
    period_end_date: date | None
    fiscal_year: int
    source_filing_accession: str
    source_xbrl_concept: str
    confidence: float = Field(ge=0.0, le=1.0)
    flag: FinancialFlag

    @property
    def found(self) -> bool:
        """Whether a value was successfully resolved."""
        return self.value is not None and self.flag is FinancialFlag.FOUND


# ---------------------------------------------------------------------------
# Text analyst / synthesizer
# ---------------------------------------------------------------------------


class SourceRef(BaseModel):
    """A citation back to a retrieved chunk used in the answer."""

    chunk_id: str
    ticker: str
    fiscal_year: int
    section: SectionId
    snippet: str


class KeyFigure(BaseModel):
    """A numerical figure in the answer, traced to its XBRL origin."""

    label: str
    value: float
    unit: str
    fiscal_year: int
    source_xbrl_concept: str
    source_filing_accession: str


class SynthesizedAnswer(BaseModel):
    """Structured draft answer emitted by the Synthesizer.

    The structured shape (rather than free text) is what lets the Verifier and
    Confidence Scorer parse and validate the answer programmatically.
    """

    answer: str
    key_figures: list[KeyFigure] = Field(default_factory=list)
    sources_used: list[SourceRef] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------


class Claim(BaseModel):
    """A numerical claim extracted from a draft answer for verification."""

    ticker: str
    metric: str
    value: float
    unit: ClaimUnit
    year: int
    raw_text: str = ""


class VerificationResult(BaseModel):
    """The outcome of checking one claim against independent XBRL data."""

    claim: Claim
    status: VerificationStatus
    xbrl_value: float | None = None
    xbrl_concept: str | None = None
    relative_difference: float | None = None
    note: str = ""


class VerificationReport(BaseModel):
    """Aggregate of all claim verifications for one synthesis pass."""

    results: list[VerificationResult] = Field(default_factory=list)

    @property
    def mismatches(self) -> list[VerificationResult]:
        """Results that exceeded the APPROX band and require correction."""
        return [r for r in self.results if r.status is VerificationStatus.MISMATCH]

    @property
    def has_mismatch(self) -> bool:
        """Whether any claim was a hard MISMATCH."""
        return len(self.mismatches) > 0

    @property
    def verified_count(self) -> int:
        """Count of claims that passed at PASS or APPROX tolerance."""
        return sum(
            r.status in (VerificationStatus.PASS, VerificationStatus.APPROX)
            for r in self.results
        )

    @property
    def checkable_count(self) -> int:
        """Count of claims that were verifiable against XBRL."""
        return sum(
            r.status is not VerificationStatus.NOT_VERIFIABLE for r in self.results
        )


# ---------------------------------------------------------------------------
# Comparison agent
# ---------------------------------------------------------------------------


class ComparisonRow(BaseModel):
    """One (company, metric, period) cell in a comparison table."""

    ticker: str
    metric: str
    fiscal_year: int
    period_end_date: date | None
    value: float | None
    unit: str
    flags: list[str] = Field(default_factory=list)


class ComparisonTable(BaseModel):
    """A cross-company / cross-period comparison with alignment flags."""

    metric: str
    rows: list[ComparisonRow] = Field(default_factory=list)
    alignment_flags: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Confidence scorer
# ---------------------------------------------------------------------------


class ConfidenceBreakdown(BaseModel):
    """The four structural signals behind a calibrated confidence score."""

    verification_rate: float = Field(ge=0.0, le=1.0)
    source_coverage: float = Field(ge=0.0, le=1.0)
    retrieval_signal_strength: float = Field(ge=0.0, le=1.0)
    decomposition_completeness: float = Field(ge=0.0, le=1.0)
    raw_score: float = Field(ge=0.0, le=1.0)
    calibrated_score: float = Field(ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------


class AgentTiming(BaseModel):
    """Wall-clock timing and token usage for a single agent invocation."""

    agent: str
    duration_ms: float
    input_tokens: int = 0
    output_tokens: int = 0


class AuditRecord(BaseModel):
    """Complete, queryable record of a single query execution."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    query_id: str
    query: str
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    plan: ExecutionPlan | None = None
    timings: list[AgentTiming] = Field(default_factory=list)
    verification: VerificationReport | None = None
    confidence: ConfidenceBreakdown | None = None
    model_used: str = ""
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    retries: int = 0
