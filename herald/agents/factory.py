"""Agent factory.

Centralises agent construction so the graph asks for agents by type and never
wires their dependencies itself. Each agent's collaborators (LLM client,
repositories, router) are injected into the factory once and shared across the
agents that need them.
"""

from __future__ import annotations

from collections.abc import Callable

from herald.agents.base import Agent, AgentType
from herald.agents.claim_extractor import ClaimExtractor
from herald.agents.comparison import ComparisonAgent
from herald.agents.confidence import Calibrator, ConfidenceScorer
from herald.agents.financial import FinancialAgent
from herald.agents.planner import PlannerAgent
from herald.agents.synthesizer import SynthesizerAgent
from herald.agents.text_analyst import TextAnalystAgent
from herald.agents.verifier import VerifierAgent
from herald.config import Settings
from herald.exceptions import AgentError
from herald.llm import LLMClient
from herald.repositories import XBRLRepository
from herald.retrieval.entity_resolver import EntityResolver
from herald.retrieval.hybrid import HybridRetriever
from herald.retrieval.query_router import QueryRouter


class AgentFactory:
    """Builds agents by type from a shared set of injected dependencies."""

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        xbrl: XBRLRepository,
        router: QueryRouter,
        retriever: HybridRetriever | None = None,
        calibrator: Calibrator | None = None,
    ) -> None:
        """Initialise the factory with shared dependencies.

        Args:
            settings: Application settings.
            llm: LLM client for reasoning agents.
            xbrl: XBRL repository for the Financial agent.
            router: Rule-based query router.
            retriever: Three-stage retriever for the Text Analyst; required only
                if a Text Analyst agent is requested.
            calibrator: Optional fitted calibrator for the Confidence Scorer.
        """
        self._settings = settings
        self._llm = llm
        self._xbrl = xbrl
        self._router = router
        self._retriever = retriever
        self._calibrator = calibrator
        self._builders: dict[AgentType, Callable[[], Agent]] = {
            AgentType.PLANNER: self._build_planner,
            AgentType.FINANCIAL: self._build_financial,
            AgentType.TEXT_ANALYST: self._build_text_analyst,
            AgentType.SYNTHESIZER: self._build_synthesizer,
            AgentType.VERIFIER: self._build_verifier,
            AgentType.COMPARISON: self._build_comparison,
            AgentType.CONFIDENCE: self._build_confidence,
        }

    def create(self, agent_type: AgentType) -> Agent:
        """Construct an agent of the requested type.

        Raises:
            AgentError: If no builder is registered for the type.
        """
        try:
            builder = self._builders[agent_type]
        except KeyError as exc:
            raise AgentError(f"no builder registered for agent {agent_type!r}") from exc
        return builder()

    def _build_planner(self) -> Agent:
        return PlannerAgent(self._llm, self._router, self._settings)

    def _build_financial(self) -> Agent:
        return FinancialAgent(self._xbrl, self._router)

    def _build_text_analyst(self) -> Agent:
        if self._retriever is None:
            raise AgentError("a HybridRetriever is required to build a Text Analyst")
        return TextAnalystAgent(self._retriever)

    def _build_synthesizer(self) -> Agent:
        return SynthesizerAgent(self._llm, self._settings)

    def _build_verifier(self) -> Agent:
        return VerifierAgent(self._xbrl, ClaimExtractor(), self._settings)

    def _build_comparison(self) -> Agent:
        return ComparisonAgent(EntityResolver())

    def _build_confidence(self) -> Agent:
        return ConfidenceScorer(self._calibrator)
