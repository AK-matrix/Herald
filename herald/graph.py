"""LangGraph assembly for the HERALD agent DAG.

:func:`build_graph` is the single place the graph topology is defined. It takes
:class:`~herald.config.Settings` and an optional :class:`AgentFactory` (injected
in tests with fake dependencies); when the factory is omitted a production
factory backed by live EDGAR, Anthropic, and ChromaDB clients is created.

The topology grows phase by phase. Currently::

    START -> planner -> { financial, text_analyst } -> comparison -> synthesizer
    synthesizer -> verifier
    verifier --mismatch (within retry budget)--> synthesizer   (re-synthesise)
    verifier --pass / budget exhausted--------> confidence -> END

The Financial and Text Analyst branches run in parallel. Comparison is the
fan-in barrier: it waits for both branches (equalising their depth so the
Synthesizer is triggered exactly once) and builds a comparison table from the
financial results. The Verifier re-queries XBRL independently and can route back
to the Synthesizer with corrections until the retry budget is exhausted.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from herald.agents.base import AgentType
from herald.agents.factory import AgentFactory
from herald.config import Settings
from herald.ingestion.edgar_client import EdgarClient
from herald.llm import AnthropicLLMClient
from herald.retrieval.bm25_index import BM25Index
from herald.retrieval.cross_encoder import CrossEncoderReranker
from herald.retrieval.dense import DenseRetriever, OpenAIEmbedder, create_chroma_collection
from herald.retrieval.hybrid import HybridRetriever
from herald.retrieval.query_router import QueryRouter
from herald.retrieval.xbrl_client import EdgarXBRLRepository
from herald.state import HeraldState


def create_default_factory(settings: Settings) -> AgentFactory:
    """Build an :class:`AgentFactory` wired to live production clients.

    The BM25 index is created empty; the ingestion/app layer is responsible for
    building it from the stored corpus before serving queries.
    """
    edgar = EdgarClient(settings)
    dense = DenseRetriever(
        create_chroma_collection(settings),
        OpenAIEmbedder(settings),
        default_top_k=settings.dense_top_k,
    )
    retriever = HybridRetriever(
        bm25=BM25Index(settings.bm25_top_k),
        dense=dense,
        reranker=CrossEncoderReranker(settings),
        settings=settings,
    )
    return AgentFactory(
        settings=settings,
        llm=AnthropicLLMClient(settings),
        xbrl=EdgarXBRLRepository(edgar, settings),
        router=QueryRouter(),
        retriever=retriever,
    )


def build_graph(settings: Settings, factory: AgentFactory | None = None) -> Any:
    """Compile the HERALD agent graph.

    Args:
        settings: Application settings.
        factory: Optional agent factory; a production factory is created when
            omitted.

    Returns:
        The compiled LangGraph, invokable via ``ainvoke``.
    """
    factory = factory or create_default_factory(settings)
    planner = factory.create(AgentType.PLANNER)
    financial = factory.create(AgentType.FINANCIAL)
    text_analyst = factory.create(AgentType.TEXT_ANALYST)
    comparison = factory.create(AgentType.COMPARISON)
    synthesizer = factory.create(AgentType.SYNTHESIZER)
    verifier = factory.create(AgentType.VERIFIER)
    confidence = factory.create(AgentType.CONFIDENCE)

    graph = StateGraph(HeraldState)
    for agent in (
        planner,
        financial,
        text_analyst,
        comparison,
        synthesizer,
        verifier,
        confidence,
    ):
        graph.add_node(agent.name, agent.run)

    graph.add_edge(START, planner.name)
    graph.add_edge(planner.name, financial.name)
    graph.add_edge(planner.name, text_analyst.name)
    # Comparison is the fan-in barrier for both parallel branches; it only reads
    # the financial results but waiting on the text branch keeps the branch
    # depths equal so the Synthesizer is triggered exactly once.
    graph.add_edge(financial.name, comparison.name)
    graph.add_edge(text_analyst.name, comparison.name)
    graph.add_edge(comparison.name, synthesizer.name)
    graph.add_edge(synthesizer.name, verifier.name)
    graph.add_conditional_edges(
        verifier.name,
        _verification_router(settings, synthesizer.name, confidence.name),
        {synthesizer.name: synthesizer.name, confidence.name: confidence.name},
    )
    graph.add_edge(confidence.name, END)

    return graph.compile()


def _verification_router(
    settings: Settings, synthesizer_name: str, confidence_name: str
) -> Callable[[HeraldState], str]:
    """Build the conditional-edge function for the verification loop.

    Routes back to the Synthesizer when the draft has an unresolved numerical
    mismatch and the retry budget is not yet exhausted; otherwise proceeds to
    the Confidence Scorer.
    """

    def route(state: HeraldState) -> str:
        report = state.get("verification")
        retry_count = state.get("retry_count", 0)
        if (
            report is not None
            and report.has_mismatch
            and retry_count <= settings.verify_max_retries
        ):
            return synthesizer_name
        return confidence_name

    return route
