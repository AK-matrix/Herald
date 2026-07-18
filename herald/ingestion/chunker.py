"""Section-aware chunker with metadata preservation.

Chunks are produced per section so every chunk carries its ``SectionId``. This
is what lets retrieval distinguish "revenue will grow 15%" in MD&A (guidance)
from the same sentence in Risk Factors (a downside scenario).

Windows are sized in whitespace tokens with overlap, and chunk boundaries are
nudged to the nearest sentence end within a slack window so chunks rarely split
mid-sentence. Character offsets are exact relative to the section text.
"""

from __future__ import annotations

import re

from herald.logging import get_logger
from herald.models import Chunk, FilingRef, SectionId

logger = get_logger(__name__)

_WORD_RE = re.compile(r"\S+")
_SENTENCE_ENDINGS = (".", "!", "?", '."', ".”", '!"', '?"')

_DEFAULT_TARGET_TOKENS = 380
_DEFAULT_OVERLAP_TOKENS = 64
_DEFAULT_MIN_TOKENS = 40
_DEFAULT_BOUNDARY_SLACK = 40


class Chunker:
    """Splits section text into overlapping, sentence-aligned chunks."""

    def __init__(
        self,
        target_tokens: int = _DEFAULT_TARGET_TOKENS,
        overlap_tokens: int = _DEFAULT_OVERLAP_TOKENS,
        min_tokens: int = _DEFAULT_MIN_TOKENS,
        boundary_slack: int = _DEFAULT_BOUNDARY_SLACK,
    ) -> None:
        """Initialise the chunker.

        Args:
            target_tokens: Desired chunk size in whitespace tokens.
            overlap_tokens: Tokens of overlap carried between adjacent chunks.
            min_tokens: Minimum size for a non-final chunk to be emitted.
            boundary_slack: How far back to look for a sentence boundary.

        Raises:
            ValueError: If overlap is not smaller than the target size.
        """
        if overlap_tokens >= target_tokens:
            raise ValueError("overlap_tokens must be smaller than target_tokens")
        if min_tokens >= target_tokens:
            raise ValueError("min_tokens must be smaller than target_tokens")
        self._target = target_tokens
        self._overlap = overlap_tokens
        self._min_tokens = min_tokens
        self._slack = boundary_slack

    def chunk_filing(self, filing: FilingRef, sections: dict[SectionId, str]) -> list[Chunk]:
        """Chunk every section of a filing.

        Args:
            filing: The filing the sections belong to.
            sections: Mapping of section id to section body text.

        Returns:
            All chunks across all sections, in section then document order.
        """
        chunks: list[Chunk] = []
        for section, text in sections.items():
            chunks.extend(self._chunk_section(filing, section, text))
        logger.info(
            "chunker.filing_chunked",
            accession=filing.accession,
            ticker=filing.ticker,
            chunks=len(chunks),
        )
        return chunks

    def _chunk_section(self, filing: FilingRef, section: SectionId, text: str) -> list[Chunk]:
        """Produce overlapping chunks for a single section."""
        words = [(m.group(), m.start(), m.end()) for m in _WORD_RE.finditer(text)]
        total = len(words)
        chunks: list[Chunk] = []
        start = 0
        index = 0
        while start < total:
            end = self._sentence_adjusted_end(words, start, min(start + self._target, total))
            # Absorb a tail too small to stand alone into this final chunk so no
            # trailing text is ever dropped.
            if 0 < total - end < self._min_tokens:
                end = total
            window = words[start:end]
            if len(window) >= self._min_tokens or index == 0:
                chunks.append(self._build_chunk(filing, section, text, window, index))
                index += 1
            if end >= total:
                break
            start = max(end - self._overlap, start + 1)
        return chunks

    def _sentence_adjusted_end(
        self, words: list[tuple[str, int, int]], start: int, proposed_end: int
    ) -> int:
        """Nudge the window end back to the nearest sentence boundary."""
        if proposed_end >= len(words):
            return proposed_end
        floor = max(start + self._min_tokens, proposed_end - self._slack)
        for end in range(proposed_end, floor - 1, -1):
            if words[end - 1][0].endswith(_SENTENCE_ENDINGS):
                return end
        return proposed_end

    @staticmethod
    def _build_chunk(
        filing: FilingRef,
        section: SectionId,
        text: str,
        window: list[tuple[str, int, int]],
        index: int,
    ) -> Chunk:
        """Materialise a :class:`~herald.models.Chunk` from a token window."""
        char_start = window[0][1]
        char_end = window[-1][2]
        return Chunk(
            id=f"{filing.accession}:{section.value}:{index:04d}",
            filing_accession=filing.accession,
            ticker=filing.ticker.upper(),
            fiscal_year=filing.fiscal_year,
            section=section,
            text=text[char_start:char_end],
            char_start=char_start,
            char_end=char_end,
            token_count=len(window),
        )
