"""Planner Agent — decomposes a query into a structured execution plan.

The Planner asks the LLM to emit JSON conforming to the :class:`ExecutionPlan`
schema (the schema itself is injected into the prompt), then validates the
output with Pydantic. If the model returns unusable output, the agent falls back
to a deterministic single-sub-question plan derived from the rule-based router,
so the pipeline degrades gracefully rather than failing.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from herald.agents.base import Agent, AgentType
from herald.config import Settings
from herald.exceptions import AgentError
from herald.llm import LLMClient, parse_json_object
from herald.logging import get_logger
from herald.models import (
    Complexity,
    ExecutionPlan,
    RetrievalStrategy,
    RetrievalType,
    SubQuestion,
)
from herald.retrieval.query_router import QueryRouter
from herald.state import HeraldState

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "You are the planning module of a financial-document QA system. Decompose "
    "the user's question into atomic sub-questions, each routed to a retrieval "
    "strategy. Numerical facts (revenue, margins, EPS) must be routed to "
    "'xbrl_structured'. Management commentary must be routed to 'dense_semantic' "
    "or 'hybrid'. Respond with ONLY a JSON object matching this schema:\n"
)


class PlannerAgent(Agent):
    """Turns a raw query into a validated :class:`ExecutionPlan`."""

    name = AgentType.PLANNER.value

    def __init__(self, llm: LLMClient, router: QueryRouter, settings: Settings) -> None:
        """Initialise the agent with an LLM client, router, and settings."""
        self._llm = llm
        self._router = router
        self._settings = settings

    async def run(self, state: HeraldState) -> dict[str, Any]:
        """Produce an execution plan for the query in state."""
        query = state["query"]
        try:
            plan = await self._plan_with_llm(query)
            logger.info("planner.completed", sub_questions=plan.sub_question_count)
        except (AgentError, ValidationError) as exc:
            logger.warning("planner.fallback", error=str(exc))
            plan = self._fallback_plan(query)
        return {"plan": plan}

    async def _plan_with_llm(self, query: str) -> ExecutionPlan:
        """Ask the LLM for a plan and validate it against the schema."""
        schema = json.dumps(ExecutionPlan.model_json_schema())
        response = await self._llm.generate(
            _SYSTEM_PROMPT + schema,
            f"Question: {query}",
            model=self._settings.planner_model,
            max_tokens=self._settings.llm_max_tokens,
        )
        return ExecutionPlan.model_validate(parse_json_object(response.text))

    def _fallback_plan(self, query: str) -> ExecutionPlan:
        """Build a deterministic single-sub-question plan from the router."""
        routed = self._router.route(query)
        sub = SubQuestion(
            id="q1",
            question=query,
            retrieval_type=routed.retrieval_type,
            target_companies=routed.companies,
            target_years=routed.years,
            is_numerical=routed.retrieval_type is RetrievalType.XBRL_STRUCTURED,
            xbrl_concept_hint=routed.metric,
        )
        return ExecutionPlan(
            sub_questions=[sub],
            dependency_graph={},
            retrieval_strategy=self._infer_strategy(routed.companies, routed.metric),
            estimated_complexity=(
                Complexity.COMPARATIVE if len(routed.companies) > 1 else Complexity.SIMPLE
            ),
        )

    @staticmethod
    def _infer_strategy(companies: list[str], metric: str | None) -> RetrievalStrategy:
        """Choose a top-level strategy for the fallback plan."""
        if len(companies) > 1:
            return RetrievalStrategy.COMPARATIVE
        if metric is not None:
            return RetrievalStrategy.FINANCIAL_PRIMARY
        return RetrievalStrategy.TEXT_PRIMARY
