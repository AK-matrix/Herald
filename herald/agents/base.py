"""Agent base class and agent-type registry.

Every agent is a LangGraph node: an object whose :meth:`Agent.run` takes the
current :class:`~herald.state.HeraldState` and returns a partial state update.
Agents are constructed exclusively through
:class:`~herald.agents.factory.AgentFactory`, never instantiated directly inside
the graph, so their dependencies stay injected and swappable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any

from herald.state import HeraldState


class AgentType(StrEnum):
    """Identifiers for the agents the factory can build."""

    PLANNER = "planner"
    FINANCIAL = "financial"
    TEXT_ANALYST = "text_analyst"
    COMPARISON = "comparison"
    SYNTHESIZER = "synthesizer"
    VERIFIER = "verifier"
    CONFIDENCE = "confidence"


class Agent(ABC):
    """Base class for all LangGraph agent nodes."""

    #: Stable node name used as the LangGraph node id and in the audit trail.
    name: str

    @abstractmethod
    async def run(self, state: HeraldState) -> dict[str, Any]:
        """Execute the agent and return a partial state update.

        Args:
            state: The current graph state.

        Returns:
            A mapping of the state keys this agent owns to their new values.
        """
        raise NotImplementedError
