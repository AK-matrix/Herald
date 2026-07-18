"""Unit tests for the section-aware chunker."""

from __future__ import annotations

from datetime import date
from itertools import pairwise

import pytest

from herald.ingestion.chunker import Chunker
from herald.models import FilingRef, SectionId


@pytest.fixture
def filing() -> FilingRef:
    return FilingRef(
        ticker="aapl",
        cik="0000320193",
        accession="0000320193-23-000106",
        form_type="10-K",
        fiscal_year=2023,
        period_end_date=date(2023, 9, 30),
        filing_date=date(2023, 11, 3),
    )


def _long_text() -> str:
    sentence = (
        "The company reported that gross margin improved during the fiscal year "
        "driven by a favorable shift toward higher margin services revenue. "
    )
    return sentence * 12


def test_metadata_is_preserved(filing: FilingRef) -> None:
    sections = {SectionId.ITEM_7: _long_text()}
    chunks = Chunker(target_tokens=30, overlap_tokens=8, min_tokens=10).chunk_filing(
        filing, sections
    )
    assert chunks
    for chunk in chunks:
        assert chunk.ticker == "AAPL"  # normalised
        assert chunk.fiscal_year == 2023
        assert chunk.section is SectionId.ITEM_7
        assert chunk.filing_accession == "0000320193-23-000106"


def test_ids_are_unique_and_deterministic(filing: FilingRef) -> None:
    sections = {SectionId.ITEM_7: _long_text()}
    chunker = Chunker(target_tokens=30, overlap_tokens=8, min_tokens=10)
    first = chunker.chunk_filing(filing, sections)
    second = chunker.chunk_filing(filing, sections)
    ids = [c.id for c in first]
    assert len(ids) == len(set(ids))
    assert ids == [c.id for c in second]


def test_char_offsets_match_section_text(filing: FilingRef) -> None:
    text = _long_text()
    sections = {SectionId.ITEM_7: text}
    chunks = Chunker(target_tokens=30, overlap_tokens=8, min_tokens=10).chunk_filing(
        filing, sections
    )
    for chunk in chunks:
        assert text[chunk.char_start : chunk.char_end] == chunk.text
        assert chunk.token_count == len(chunk.text.split())


def test_adjacent_chunks_overlap(filing: FilingRef) -> None:
    sections = {SectionId.ITEM_7: _long_text()}
    chunks = Chunker(target_tokens=30, overlap_tokens=8, min_tokens=10).chunk_filing(
        filing, sections
    )
    assert len(chunks) >= 3
    for current, nxt in pairwise(chunks):
        assert nxt.char_start < current.char_end  # windows overlap


def test_no_trailing_text_is_dropped(filing: FilingRef) -> None:
    text = _long_text()
    sections = {SectionId.ITEM_7: text}
    chunks = Chunker(target_tokens=30, overlap_tokens=8, min_tokens=10).chunk_filing(
        filing, sections
    )
    # The final chunk must reach the end of the section text.
    assert chunks[-1].char_end == len(text.rstrip())


def test_short_section_yields_single_chunk(filing: FilingRef) -> None:
    sections = {SectionId.ITEM_1A: "A very short risk factor sentence."}
    chunks = Chunker(target_tokens=30, overlap_tokens=8, min_tokens=10).chunk_filing(
        filing, sections
    )
    assert len(chunks) == 1
    assert chunks[0].section is SectionId.ITEM_1A


def test_invalid_overlap_rejected() -> None:
    with pytest.raises(ValueError, match="overlap_tokens must be smaller"):
        Chunker(target_tokens=30, overlap_tokens=30)
