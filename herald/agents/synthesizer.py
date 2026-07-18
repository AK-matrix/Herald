"""Synthesizer Agent — combines agent outputs into a structured draft answer.

Emits a :class:`~herald.models.SynthesizedAnswer` (answer, key_figures,
sources_used, gaps) so the Verifier and Confidence Scorer can validate it
programmatically. Hard rules are enforced in the system prompt: every number
must come verbatim from the XBRL results, every qualitative claim must trace to
a retrieved chunk, and unavailable data must be acknowledged rather than
invented. When the Verifier injects corrections, they are threaded back into the
prompt for re-synthesis.
"""

from __future__ import annotations

import json
from typing import Any

from herald.agents.base import Agent, AgentType
from herald.config import Settings
from herald.exceptions import AgentError
from herald.llm import LLMClient, parse_json_object
from herald.logging import get_logger
from herald.models import (
    FinancialResult,
    KeyFigure,
    ScoredChunk,
    SourceRef,
    SynthesizedAnswer,
)
from herald.state import HeraldState

logger = get_logger(__name__)

_MAX_CHUNKS_IN_PROMPT = 8
_SNIPPET_CHARS = 240

_SYSTEM_PROMPT = (
    "You are the synthesis module of a financial-document QA system. Compose a "
    "precise answer under these non-negotiable rules:\n"
    "1. Every number MUST come verbatim from XBRL_RESULTS. Never round, "
    "estimate, or use figures from memory.\n"
    "2. Every qualitative claim MUST trace to a specific RETRIEVED_CHUNK. If no "
    "chunk supports a claim, do not make it.\n"
    "3. If a figure is marked NOT AVAILABLE, acknowledge the data limitation "
    "explicitly in 'gaps'.\n"
    "4. If CORRECTIONS are present, they override any conflicting prior text.\n"
    "Respond with ONLY a JSON object matching this schema:\n"
)


class SynthesizerAgent(Agent):
    """Produces a structured draft answer from financial and text evidence."""

    name = AgentType.SYNTHESIZER.value

    def __init__(self, llm: LLMClient, settings: Settings) -> None:
        """Initialise the agent with an LLM client and settings."""
        self._llm = llm
        self._settings = settings

    async def run(self, state: HeraldState) -> dict[str, Any]:
        """Synthesize a draft answer from the accumulated state."""
        financial = state.get("financial_results", [])
        chunks = state.get("retrieved_chunks", [])
        corrections = state.get("corrections", [])
        try:
            answer = await self._synthesize(state["query"], financial, chunks, corrections)
            logger.info("synthesizer.completed", figures=len(answer.key_figures))
        except AgentError as exc:
            logger.warning("synthesizer.fallback", error=str(exc))
            answer = self._fallback_answer(financial, chunks)
        return {"draft": answer}

    async def _synthesize(
        self,
        query: str,
        financial: list[FinancialResult],
        chunks: list[ScoredChunk],
        corrections: list[str],
    ) -> SynthesizedAnswer:
        """Call the LLM and validate its structured output."""
        schema = json.dumps(SynthesizedAnswer.model_json_schema())
        response = await self._llm.generate(
            _SYSTEM_PROMPT + schema,
            self._build_user_prompt(query, financial, chunks, corrections),
            model=self._settings.synthesis_model,
            max_tokens=self._settings.llm_max_tokens,
        )
        return SynthesizedAnswer.model_validate(parse_json_object(response.text))

    @staticmethod
    def _build_user_prompt(
        query: str,
        financial: list[FinancialResult],
        chunks: list[ScoredChunk],
        corrections: list[str],
    ) -> str:
        """Assemble the user prompt from evidence blocks."""
        parts = [
            f"QUESTION:\n{query}",
            f"XBRL_RESULTS:\n{_format_financials(financial)}",
            f"RETRIEVED_CHUNKS:\n{_format_chunks(chunks)}",
        ]
        if corrections:
            parts.append("CORRECTIONS:\n" + "\n".join(f"- {c}" for c in corrections))
        return "\n\n".join(parts)

    @staticmethod
    def _fallback_answer(
        financial: list[FinancialResult], chunks: list[ScoredChunk]
    ) -> SynthesizedAnswer:
        """Build a deterministic answer directly from the structured evidence."""
        figures = [
            KeyFigure(
                label=f"{r.ticker} {r.metric} FY{r.fiscal_year}",
                value=r.value,
                unit=r.unit,
                fiscal_year=r.fiscal_year,
                source_xbrl_concept=r.source_xbrl_concept,
                source_filing_accession=r.source_filing_accession,
            )
            for r in financial
            if r.found and r.value is not None
        ]
        sources = [
            SourceRef(
                chunk_id=c.chunk.id,
                ticker=c.chunk.ticker,
                fiscal_year=c.chunk.fiscal_year,
                section=c.chunk.section,
                snippet=c.chunk.text[:_SNIPPET_CHARS],
            )
            for c in chunks[:_MAX_CHUNKS_IN_PROMPT]
        ]
        answer = "; ".join(f"{f.label} = {f.value} {f.unit}" for f in figures)
        gaps = [
            f"{r.ticker} {r.metric} FY{r.fiscal_year} not available in XBRL"
            for r in financial
            if not r.found
        ]
        return SynthesizedAnswer(
            answer=answer or "No structured financial data was available.",
            key_figures=figures,
            sources_used=sources,
            gaps=gaps,
        )


def _format_financials(results: list[FinancialResult]) -> str:
    """Render XBRL results as an exact, source-tagged evidence block."""
    if not results:
        return "(none)"
    lines: list[str] = []
    for result in results:
        if result.found:
            lines.append(
                f"- {result.ticker} {result.metric} FY{result.fiscal_year} = "
                f"{result.value} {result.unit} "
                f"[concept={result.source_xbrl_concept}] "
                f"[accession={result.source_filing_accession}]"
            )
        else:
            lines.append(
                f"- {result.ticker} {result.metric} FY{result.fiscal_year}: "
                f"NOT AVAILABLE (flag={result.flag.value})"
            )
    return "\n".join(lines)


def _format_chunks(chunks: list[ScoredChunk]) -> str:
    """Render retrieved chunks with provenance for citation."""
    if not chunks:
        return "(none)"
    lines = [
        f"[{c.chunk.id} | {c.chunk.ticker} FY{c.chunk.fiscal_year} | "
        f"{c.chunk.section.value} | score={c.score:.3f}] {c.chunk.text}"
        for c in chunks[:_MAX_CHUNKS_IN_PROMPT]
    ]
    return "\n".join(lines)
