"""Agent factory.

Centralises agent construction so the graph asks for agents by type and never
wires their dependencies itself. Each agent's collaborators (LLM client,
repositories, router) are injected into the factory once and shared across the
agents that need them.
"""

from __future__ import annotations

from collections.abc import Callable

from herald.agents.base import Agent, AgentType
from herald.agents.financial import FinancialAgent
from herald.agents.planner import PlannerAgent
from herald.config import Settings
from herald.exceptions import AgentError
from herald.llm import LLMClient
from herald.repositories import XBRLRepository
from herald.retrieval.query_router import QueryRouter


class AgentFactory:
    """Builds agents by type from a shared set of injected dependencies."""

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        xbrl: XBRLRepository,
        router: QueryRouter,
    ) -> None:
        """Initialise the factory with shared dependencies."""
        self._settings = settings
        self._llm = llm
        self._xbrl = xbrl
        self._router = router
        self._builders: dict[AgentType, Callable[[], Agent]] = {
            AgentType.PLANNER: self._build_planner,
            AgentType.FINANCIAL: self._build_financial,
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
