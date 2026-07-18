"""Unit tests for the 10-K section parser."""

from __future__ import annotations

import pytest

from herald.exceptions import SectionParseError
from herald.ingestion.section_parser import SectionParser
from herald.models import SectionId


def _filler(sentinel: str) -> str:
    """Return a paragraph comfortably above the minimum section length."""
    return (
        f"{sentinel}. "
        + (
            "This section contains substantive disclosure spanning several "
            "sentences so that it clears the minimum-length threshold used by "
            "the parser to reject spurious single-line heading references. "
        )
        * 3
    )


def _standard_10k_html() -> str:
    """A filing with a table of contents followed by the section bodies."""
    return f"""
    <html><body>
      <table>
        <tr><td>Item 1.</td><td>Business</td><td>3</td></tr>
        <tr><td>Item 1A.</td><td>Risk Factors</td><td>10</td></tr>
        <tr><td>Item 7.</td><td>MD&amp;A</td><td>30</td></tr>
        <tr><td>Item 7A.</td><td>Market Risk</td><td>50</td></tr>
        <tr><td>Item 8.</td><td>Financial Statements</td><td>55</td></tr>
      </table>
      <h2>Item 1. Business</h2>
      <p>{_filler("SENTINEL_BUSINESS")}</p>
      <h2>Item 1A. Risk Factors</h2>
      <p>{_filler("SENTINEL_RISK")} Competition and supply chain disruption.</p>
      <h2>Item 7. Management's Discussion and Analysis</h2>
      <p>{_filler("SENTINEL_MDNA")} Gross margin increased on Services mix.</p>
      <h2>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</h2>
      <p>{_filler("SENTINEL_MARKET")}</p>
      <h2>Item 8. Financial Statements and Supplementary Data</h2>
      <p>{_filler("SENTINEL_FIN")}</p>
      <h2>Item 9. Changes in and Disagreements with Accountants</h2>
      <p>{_filler("SENTINEL_ITEM9")}</p>
    </body></html>
    """


def test_extracts_item_1a_risk_factors() -> None:
    sections = SectionParser().parse(_standard_10k_html())
    assert SectionId.ITEM_1A in sections
    risk = sections[SectionId.ITEM_1A]
    assert "SENTINEL_RISK" in risk
    # Must not bleed into the following MD&A section.
    assert "SENTINEL_MDNA" not in risk


def test_extracts_item_7_mdna_bounded_by_7a() -> None:
    sections = SectionParser().parse(_standard_10k_html())
    assert SectionId.ITEM_7 in sections
    mdna = sections[SectionId.ITEM_7]
    assert "SENTINEL_MDNA" in mdna
    assert "Gross margin increased" in mdna
    # Item 7 must stop at Item 7A, not swallow market-risk content.
    assert "SENTINEL_MARKET" not in mdna


def test_body_selected_over_table_of_contents() -> None:
    sections = SectionParser().parse(_standard_10k_html())
    # The TOC line "Item 1. Business 3" is short; the parser must select the
    # body occurrence, which contains the sentinel.
    assert "SENTINEL_BUSINESS" in sections[SectionId.ITEM_1]


def test_handles_heading_format_variants() -> None:
    # Upper-case "ITEM 1A." and dash-separated "ITEM 7 —" in the same doc.
    html = f"""
    <html><body>
      <p>ITEM 1A.</p>
      <p>{_filler("SENTINEL_RISK")}</p>
      <p>ITEM 7 &mdash;</p>
      <p>{_filler("SENTINEL_MDNA")}</p>
      <p>Item 8.</p>
      <p>{_filler("SENTINEL_FIN")}</p>
    </body></html>
    """
    sections = SectionParser().parse(html)
    assert "SENTINEL_RISK" in sections[SectionId.ITEM_1A]
    assert "SENTINEL_MDNA" in sections[SectionId.ITEM_7]


def test_raises_when_no_headings_present() -> None:
    with pytest.raises(SectionParseError, match="no Item headings"):
        SectionParser().parse("<html><body><p>Just prose, no items.</p></body></html>")
