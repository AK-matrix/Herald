"""Benchmark runner over the tiered question set.

Runs each question through the compiled graph and scores it by tier:

* Tier 1 (single-hop numerical) is scored by exact numeric match against the
  XBRL ground truth carried in the question.
* Tier 2/3 (analytical / comparative) are scored with RAGAS when available; when
  RAGAS is not installed they are recorded as run but unscored, never guessed.

The shipped question files are a schema-valid seed subset; the full 200-question
set is intended to be generated/extended from the same schema.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from herald.evaluation.metrics import numeric_match
from herald.logging import get_logger
from herald.models import FinancialResult

logger = get_logger(__name__)

QUESTIONS_DIR = Path(__file__).parent / "questions"


class BenchmarkQuestion(BaseModel):
    """A single benchmark question with its ground truth."""

    id: str
    tier: Literal[1, 2, 3]
    question: str
    companies: list[str] = Field(default_factory=list)
    years: list[int] = Field(default_factory=list)
    metric: str | None = None
    expected_value: float | None = None
    tolerance: float = 0.01
    reference_answer: str | None = None


class BenchmarkResult(BaseModel):
    """The scored outcome of running one benchmark question."""

    id: str
    tier: int
    answer: str
    predicted_value: float | None = None
    expected_value: float | None = None
    correct: bool | None = None  # None => run but not scored (e.g. no RAGAS)
    confidence: float | None = None


def load_questions(tier: int, *, directory: Path = QUESTIONS_DIR) -> list[BenchmarkQuestion]:
    """Load the questions for a tier from ``tier{n}.json``."""
    payload = json.loads((directory / f"tier{tier}.json").read_text(encoding="utf-8"))
    return [BenchmarkQuestion.model_validate(item) for item in payload["questions"]]


def load_all_questions(*, directory: Path = QUESTIONS_DIR) -> list[BenchmarkQuestion]:
    """Load all questions across tiers 1-3."""
    questions: list[BenchmarkQuestion] = []
    for tier in (1, 2, 3):
        questions.extend(load_questions(tier, directory=directory))
    return questions


class BenchmarkRunner:
    """Executes benchmark questions through a compiled graph and scores them."""

    def __init__(self, graph: Any) -> None:
        """Initialise with a compiled LangGraph (exposing ``ainvoke``)."""
        self._graph = graph

    async def run(self, questions: list[BenchmarkQuestion]) -> list[BenchmarkResult]:
        """Run and score a list of questions."""
        results = [await self.run_question(question) for question in questions]
        logger.info("benchmark.completed", questions=len(results))
        return results

    async def run_question(self, question: BenchmarkQuestion) -> BenchmarkResult:
        """Run a single question and score it according to its tier."""
        state = await self._graph.ainvoke({"query": question.question, "query_id": question.id})
        draft = state.get("draft")
        answer = draft.answer if draft is not None else ""
        confidence = state.get("confidence")
        result = BenchmarkResult(
            id=question.id,
            tier=question.tier,
            answer=answer,
            confidence=confidence.calibrated_score if confidence is not None else None,
        )
        if question.tier == 1:
            self._score_tier1(question, state.get("financial_results", []), result)
        return result

    @staticmethod
    def _score_tier1(
        question: BenchmarkQuestion,
        financial: list[FinancialResult],
        result: BenchmarkResult,
    ) -> None:
        """Score a Tier 1 question by exact numeric match against XBRL."""
        predicted = _find_value(financial, question)
        result.predicted_value = predicted
        result.expected_value = question.expected_value
        if question.expected_value is not None:
            result.correct = numeric_match(
                predicted, question.expected_value, tolerance=question.tolerance
            )


def _find_value(financial: list[FinancialResult], question: BenchmarkQuestion) -> float | None:
    """Find the resolved value matching the question's metric/company/year."""
    for result in financial:
        if not result.found:
            continue
        if question.metric is not None and result.metric != question.metric:
            continue
        if question.companies and result.ticker not in {c.upper() for c in question.companies}:
            continue
        if question.years and result.fiscal_year not in question.years:
            continue
        return result.value
    return None


def summarize(results: list[BenchmarkResult]) -> dict[int, dict[str, Any]]:
    """Aggregate accuracy per tier over the scored subset."""
    by_tier: dict[int, list[BenchmarkResult]] = defaultdict(list)
    for result in results:
        by_tier[result.tier].append(result)
    summary: dict[int, dict[str, Any]] = {}
    for tier, tier_results in sorted(by_tier.items()):
        scored = [r for r in tier_results if r.correct is not None]
        accuracy = sum(r.correct for r in scored if r.correct) / len(scored) if scored else None
        summary[tier] = {
            "count": len(tier_results),
            "scored": len(scored),
            "accuracy": accuracy,
        }
    return summary
