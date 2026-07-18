# ADR 003: The Verifier re-queries XBRL with independent context

## Status

Accepted.

## Context

The Synthesizer can copy a slightly wrong number out of a retrieved passage —
for example a competitor's figure sitting next to the target company's, or a
prior-year comparative. We need to catch numerical errors that survive
retrieval, not just improve retrieval quality.

A naive verifier re-reads the same retrieved context and "checks" the answer
against it. This cannot work: if the error was copied *from* that context,
re-reading it confirms the error.

## Decision

The Verifier (`herald/agents/verifier.py`) runs with a clean context. It reads
only the **draft answer text**, extracts every numerical claim, and re-queries
EDGAR XBRL independently for each claim. It never reads `retrieved_chunks`.

Each claim is classified against the XBRL value: `PASS` (<1%), `APPROX` (1–5%),
`MISMATCH` (>5%), or `NOT_VERIFIABLE` (metric absent from XBRL). On a `MISMATCH`,
a correction is written into the graph state and the conditional edge routes back
to the Synthesizer, up to the retry budget.

## Consequences

* **Positive:** Numerical hallucinations are caught structurally, against ground
  truth, independent of retrieval quality.
* **Positive:** The retry budget lives in the graph's conditional edge, so the
  Verifier stays a pure function of the draft.
* **Negative:** Extra XBRL round-trips per query (mitigated by the persistent
  XBRL cache; verification results themselves are never cached).
* **Negative:** Claims whose metric is outside XBRL coverage are
  `NOT_VERIFIABLE` — the boundary is data coverage, and must be communicated as
  such rather than treated as a pass.

## Alternatives considered

* **Verifier re-reads retrieved context.** Rejected: cannot catch an error copied
  from that context — the core failure mode.
* **A second LLM "judge" over the answer.** Rejected: no ground-truth anchor;
  trades one model's hallucination for another's.
* **Constrained decoding to force verbatim numbers.** Rejected: helps at
  synthesis time but provides no independent post-hoc check and no audit signal.
