# ADR 001: Use XBRL, not text retrieval, for numerical facts

## Status

Accepted.

## Context

Financial questions hinge on exact numbers. Large language models confidently
fabricate specific figures, and text retrieval surfaces numbers that are already
rounded ("$383.3 billion"), attributed to the wrong period, or lifted from a
segment total mentioned near the consolidated one. For an investment-banking
workflow, a number that is off by a rounding step is a wrong answer.

Every SEC filing since 2009 includes machine-readable XBRL: financial facts
tagged with standardized US-GAAP concepts, each with a value, unit, period, and
source filing.

## Decision

All numerical facts are retrieved from EDGAR XBRL, never from text. The Financial
Agent resolves a HERALD metric key to a value through
`EdgarXBRLRepository` (`herald/retrieval/xbrl_client.py`), which:

1. Tries an ordered list of candidate us-gaap concepts (revenue alone has four).
2. Selects the annual fact whose period matches the requested fiscal year,
   preferring the most recently filed value and flagging restatements.
3. Computes ratios (gross margin, R&D intensity) from their component metrics,
   with a subtraction fallback when a component is not tagged directly.

When no concept matches, the result is flagged `concept_not_in_xbrl` and the
query falls back to text retrieval with the data limitation surfaced.

## Consequences

* **Positive:** Numbers are exact and carry provenance (concept + accession).
  This also gives the Verifier a near-perfect oracle (see ADR 003).
* **Positive:** Company-specific tagging differences are handled centrally in one
  alias table rather than scattered through prompts.
* **Negative:** Segment-level and non-standard metrics are outside coverage and
  must be flagged rather than answered numerically.
* **Negative:** Requires maintaining the concept alias table as new metrics are
  supported.

## Alternatives considered

* **Pure text/RAG for numbers.** Rejected: rounding and misattribution make it
  unfit for exact financial figures.
* **LLM function-calling to "compute" numbers.** Rejected: reintroduces
  hallucination and has no ground-truth anchor.
* **A third-party fundamentals API.** Rejected: adds a paid dependency and a
  second source of truth; EDGAR XBRL is authoritative and free.
