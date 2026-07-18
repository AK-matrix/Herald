"""Text Analyst Agent — three-stage hybrid retrieval for qualitative content.

Runs the plan's non-numerical sub-questions through the
:class:`~herald.retrieval.hybrid.HybridRetriever` (BM25 + dense + cross-encoder),
scoped per company where the sub-question names one. Retrieved chunks are
deduplicated across sub-questions keeping the strongest cross-encoder score, so
the Synthesizer sees the best evidence for each passage exactly once.
"""

from __future__ import annotations

from typing import Any

from herald.agents.base import Agent, AgentType
from herald.logging import get_logger
from herald.models import ExecutionPlan, RetrievalType, ScoredChunk, SubQuestion
from herald.retrieval.hybrid import HybridRetriever
from herald.state import HeraldState

logger = get_logger(__name__)

_TEXT_TYPES = frozenset(
    {RetrievalType.DENSE_SEMANTIC, RetrievalType.BM25_KEYWORD, RetrievalType.HYBRID}
)


class TextAnalystAgent(Agent):
    """Retrieves qualitative evidence for the plan's text sub-questions."""

    name = AgentType.TEXT_ANALYST.value

    def __init__(self, retriever: HybridRetriever) -> None:
        """Initialise the agent with a three-stage hybrid retriever."""
        self._retriever = retriever

    async def run(self, state: HeraldState) -> dict[str, Any]:
        """Retrieve and merge evidence for every text sub-question."""
        plan = state.get("plan")
        if plan is None:
            return {"retrieved_chunks": []}
        collected: dict[str, ScoredChunk] = {}
        for sub in self._text_sub_questions(plan):
            await self._retrieve_sub_question(sub, collected)
        merged = sorted(collected.values(), key=lambda item: item.score, reverse=True)
        logger.info("text_analyst.completed", chunks=len(merged))
        return {"retrieved_chunks": merged}

    async def _retrieve_sub_question(
        self, sub: SubQuestion, collected: dict[str, ScoredChunk]
    ) -> None:
        """Retrieve for one sub-question across its target companies."""
        tickers: list[str | None] = list(sub.target_companies) or [None]
        for ticker in tickers:
            results = await self._retriever.retrieve(sub.question, ticker=ticker)
            for scored in results:
                existing = collected.get(scored.chunk.id)
                if existing is None or scored.score > existing.score:
                    collected[scored.chunk.id] = scored

    @staticmethod
    def _text_sub_questions(plan: ExecutionPlan) -> list[SubQuestion]:
        """Select sub-questions that call for text retrieval."""
        return [
            sub
            for sub in plan.sub_questions
            if sub.retrieval_type in _TEXT_TYPES and not sub.is_numerical
        ]
