"""10-K section parser resilient to decades of SEC HTML variation.

A single 10-K expresses the same heading as ``Item 1A.``, ``ITEM 1A.``,
``Item 1A —``, ``Item 1A:``, sometimes bolded inside a paragraph and sometimes
as an ``<h2>``. Worse, every heading also appears in the table of contents, so a
naive "first match" lands in the TOC rather than the body.

Strategy (applied in order, each a fallback for the last):

1. Flatten the HTML to line-structured text (headings survive as their own lines).
2. Find every ``Item N`` heading anchored to the start of a line.
3. For each item number, select the occurrence with the **largest gap** to the
   next heading — TOC entries sit adjacent to one another (tiny gaps) while a
   real section body runs for pages (large gap). This single heuristic rejects
   both the TOC cluster and stray inline references.
4. Bound each target section by the next body heading in document order.
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup

from herald.exceptions import SectionParseError
from herald.logging import get_logger
from herald.models import SectionId

logger = get_logger(__name__)

# Line-anchored heading: "Item" + number (1-2 digits, optional a/b suffix),
# tolerating any of the observed separators and surrounding whitespace.
# The character class intentionally includes en- and em-dashes: both appear as
# heading separators in real filings.
_HEADING_RE = re.compile(
    r"(?im)^[ \t>]*item[ \t]+(\d{1,2}[ab]?)\b[ \t]*[.\-–—:)]?",  # noqa: RUF001
)

# Captured number (lower-cased) -> canonical section, for the targets we extract.
_NUMBER_TO_SECTION: dict[str, SectionId] = {
    "1": SectionId.ITEM_1,
    "1a": SectionId.ITEM_1A,
    "7": SectionId.ITEM_7,
    "7a": SectionId.ITEM_7A,
    "8": SectionId.ITEM_8,
}

_DEFAULT_MIN_SECTION_CHARS = 200


class SectionParser:
    """Splits raw 10-K HTML into its canonical sections."""

    def __init__(self, min_section_chars: int = _DEFAULT_MIN_SECTION_CHARS) -> None:
        """Initialise the parser.

        Args:
            min_section_chars: Minimum length for an extracted section to be
                retained; guards against selecting a heading followed by only a
                stray reference.
        """
        self._min_section_chars = min_section_chars

    def parse(self, html: str) -> dict[SectionId, str]:
        """Extract the canonical sections from a 10-K document.

        Args:
            html: Raw filing HTML (or already-flattened text).

        Returns:
            Mapping of section id to section body text for every target section
            found.

        Raises:
            SectionParseError: If no target section could be located.
        """
        text = self._to_text(html)
        matches = [(m.start(), m.group(1).lower()) for m in _HEADING_RE.finditer(text)]
        if not matches:
            raise SectionParseError("no Item headings found in document")

        body_positions = _select_body_positions(matches, len(text))
        ordered = sorted(body_positions.values())
        sections = self._slice_sections(text, body_positions, ordered)
        if not sections:
            raise SectionParseError("no target sections met the minimum length")
        logger.info("section_parser.parsed", sections=sorted(s.value for s in sections))
        return sections

    def _slice_sections(
        self,
        text: str,
        body_positions: dict[str, int],
        ordered: list[int],
    ) -> dict[SectionId, str]:
        """Bound each target section by the next body heading."""
        sections: dict[SectionId, str] = {}
        for number, section in _NUMBER_TO_SECTION.items():
            start = body_positions.get(number)
            if start is None:
                continue
            end = _next_position(ordered, start, len(text))
            body = text[start:end].strip()
            if len(body) >= self._min_section_chars:
                sections[section] = body
        return sections

    @staticmethod
    def _to_text(html: str) -> str:
        """Flatten HTML to newline-separated text, preserving heading lines."""
        if "<" not in html:
            return html
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        text = text.replace("\xa0", " ")
        # Collapse runs of blank lines so headings stay on their own line.
        return re.sub(r"\n[ \t]*\n[ \t\n]*", "\n\n", text)


def _select_body_positions(matches: list[tuple[int, str]], end_of_text: int) -> dict[str, int]:
    """Pick, per item number, the occurrence with the largest gap to the next.

    Args:
        matches: ``(position, number)`` heading hits in document order.
        end_of_text: Length of the document, used as the final boundary.

    Returns:
        Mapping of item number to the chosen body-heading position.
    """
    best: dict[str, tuple[int, int]] = {}
    for index, (position, number) in enumerate(matches):
        next_position = matches[index + 1][0] if index + 1 < len(matches) else end_of_text
        gap = next_position - position
        if number not in best or gap > best[number][0]:
            best[number] = (gap, position)
    return {number: position for number, (_gap, position) in best.items()}


def _next_position(ordered: list[int], start: int, end_of_text: int) -> int:
    """Return the smallest body-heading position greater than ``start``."""
    for position in ordered:
        if position > start:
            return position
    return end_of_text
