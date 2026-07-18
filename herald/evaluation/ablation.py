"""Ablation harness — compare graph configurations on the same benchmark.

Each configuration compiles a different graph topology from the same injected
:class:`~herald.agents.factory.AgentFactory`, so the effect of a single design
choice (the Verifier loop, multi-agent decomposition) can be isolated:

* ``herald_full``  — the complete DAG including the verification loop
* ``no_verifier``  — the full DAG with the verification loop removed
* ``single_agent`` — a single Synthesizer pass with no structured retrieval

Retrieval-stack ablations (BM25-only vs +dense vs +cross-encoder) are measured
separately against the real corpus; see the retrieval ablation notebook.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph

from herald.agents.base import AgentType
from herald.agents.factory import AgentFactory
from herald.config import Settings
from herald.evaluation.benchmark import BenchmarkQuestion, BenchmarkRunner, summarize
from herald.graph import build_graph
from herald.logging import get_logger
from herald.state import HeraldState

logger = get_logger(__name__)

GraphBuilder = Callable[[Settings, AgentFactory], Any]


@dataclass(frozen=True, slots=True)
class AblationConfig:
    """A named ablation: a label and the graph builder it compares."""

    name: str
    build: GraphBuilder


def build_no_verifier_graph(settings: Settings, factory: AgentFactory) -> Any:
    """Build the full DAG without the Verifier or its correction loop."""
    planner = factory.create(AgentType.PLANNER)
    financial = factory.create(AgentType.FINANCIAL)
    text_analyst = factory.create(AgentType.TEXT_ANALYST)
    comparison = factory.create(AgentType.COMPARISON)
    synthesizer = factory.create(AgentType.SYNTHESIZER)
    confidence = factory.create(AgentType.CONFIDENCE)

    graph = StateGraph(HeraldState)
    for agent in (planner, financial, text_analyst, comparison, synthesizer, confidence):
        graph.add_node(agent.name, agent.run)
    graph.add_edge(START, planner.name)
    graph.add_edge(planner.name, financial.name)
    graph.add_edge(planner.name, text_analyst.name)
    graph.add_edge(financial.name, comparison.name)
    graph.add_edge(text_analyst.name, comparison.name)
    graph.add_edge(comparison.name, synthesizer.name)
    graph.add_edge(synthesizer.name, confidence.name)
    graph.add_edge(confidence.name, END)
    return graph.compile()


def build_single_agent_graph(settings: Settings, factory: AgentFactory) -> Any:
    """Build a single-pass Synthesizer baseline with no structured retrieval."""
    synthesizer = factory.create(AgentType.SYNTHESIZER)
    graph = StateGraph(HeraldState)
    graph.add_node(synthesizer.name, synthesizer.run)
    graph.add_edge(START, synthesizer.name)
    graph.add_edge(synthesizer.name, END)
    return graph.compile()


DEFAULT_ABLATIONS: tuple[AblationConfig, ...] = (
    AblationConfig("herald_full", build_graph),
    AblationConfig("no_verifier", build_no_verifier_graph),
    AblationConfig("single_agent", build_single_agent_graph),
)


class AblationRunner:
    """Runs the benchmark across a set of ablation configurations."""

    def __init__(self, settings: Settings, factory_builder: Callable[[], AgentFactory]) -> None:
        """Initialise the runner.

        Args:
            settings: Application settings.
            factory_builder: Returns a fresh :class:`AgentFactory` per config so
                configurations never share agent instances.
        """
        self._settings = settings
        self._factory_builder = factory_builder

    async def run(
        self,
        questions: list[BenchmarkQuestion],
        configs: tuple[AblationConfig, ...] = DEFAULT_ABLATIONS,
    ) -> dict[str, dict[int, dict[str, Any]]]:
        """Run every configuration and return per-config, per-tier summaries."""
        summaries: dict[str, dict[int, dict[str, Any]]] = {}
        for config in configs:
            graph = config.build(self._settings, self._factory_builder())
            results = await BenchmarkRunner(graph).run(questions)
            summaries[config.name] = summarize(results)
            logger.info("ablation.config_completed", config=config.name)
        return summaries
