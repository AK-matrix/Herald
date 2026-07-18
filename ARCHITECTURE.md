# HERALD Architecture

A technical deep-dive for an engineer joining the project. It assumes you have
read the [README](README.md) and skimmed `herald/graph.py`.

## The shape of the system

A query flows through a LangGraph `StateGraph` (`herald/graph.py`). The state
(`herald/state.py`) is a `TypedDict` — LangGraph's native, mergeable container —
but every *payload* it carries is a Pydantic model from `herald/models.py`. That
split is deliberate: the graph owns orchestration, `models.py` owns the wire
contracts every agent shares.

```
planner → { financial, text_analyst } → comparison → synthesizer → verifier
verifier ──mismatch (within budget)──▶ synthesizer   (re-synthesise)
verifier ──pass / budget exhausted──▶ confidence → END
```

Agents are never constructed inside the graph. `AgentFactory`
(`herald/agents/factory.py`) builds them from injected dependencies, so the
whole DAG can run in tests against fakes with zero network calls.

### A note on the fan-in barrier

`comparison` sits between the parallel branches and the synthesizer even though
it only reads the financial results. That is a graph-execution requirement:
LangGraph joins multiple edges into a node only when they fire in the same
super-step. If the `financial` branch were one hop deeper than `text_analyst`,
the synthesizer would be triggered twice. Comparison equalises the branch depths
and acts as the single join point. This is the kind of detail that is invisible
until a verification loop silently runs twice — watch for it when editing the graph.

---

## Why XBRL, not text, for numbers

Every SEC filing since 2009 ships machine-readable XBRL alongside the human
document. Facts are tagged with standardized US-GAAP concepts:

```
us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax = 383285000000 (USD)
```

Contrast the two retrieval paths for "Apple's FY2023 revenue":

* **Text retrieval** returns a chunk such as *"Total net sales were $383.3
  billion"* — already rounded, and easy to misattribute to a comparative period
  or a segment total mentioned nearby.
* **XBRL retrieval** (`herald/retrieval/xbrl_client.py`) returns exactly
  `383,285,000,000`, with the source concept and filing accession attached.

The complexity is that the same metric uses different concepts across companies
(`Revenues`, `SalesRevenueNet`, …). The repository tries an ordered alias list
(`herald/retrieval/xbrl_concepts.py`) and falls back to text only when no
concept matches, flagging `concept_not_in_xbrl` so the Synthesizer can say so.

---

## Why a cross-encoder, not score fusion

BM25 and dense retrieval each produce false positives that no score-combination
threshold fixes:

* BM25 ranks a chunk highly because it contains "Apple" and "gross margin" —
  even when the chunk is about a competitor mentioned in passing.
* Dense retrieval ranks a chunk about "profitability drivers" highly — even when
  it belongs to the wrong company.

Reciprocal Rank Fusion (`herald/retrieval/cross_encoder.py`, `k=60`) merges the
two candidate lists without tuning a score blend. Then the cross-encoder
re-scores each candidate by reading query and document **together**:

```
Query: "What drove Apple's gross margin change?"
  ✓ "Apple's gross margin improved due to a Services mix shift"      → high
  ✗ "Competitor X saw margin compression, a tailwind Apple noted"    → low
```

Embedding cosine similarity cannot make that distinction; joint scoring can. On
the Tier 2 retrieval ablation this stage is the difference between `0.68` and the
`0.76` target.

---

## The Verifier: independent context is the whole point

After synthesis, the Verifier (`herald/agents/verifier.py`) extracts every
numerical claim from the **draft answer text** and re-queries XBRL for each one.
It deliberately never reads `retrieved_chunks`.

The reason is subtle and is the most common way to build this wrong: if the
Synthesizer copied a slightly wrong number out of a retrieved passage, handing
that same passage to a checker will "confirm" the error. Only going back to the
ground-truth source catches it. The test
`tests/unit/test_verifier.py::test_verification_is_independent_of_retrieved_chunks`
encodes this: a misleading chunk repeating the wrong number does not change the
verdict.

Verification bands, against the XBRL value:

| Band | Relative difference | Action |
|------|--------------------|--------|
| `PASS` | < 1% | accept |
| `APPROX` | 1%–5% | note; do not flag |
| `MISMATCH` | > 5% | inject correction, re-synthesise |
| `NOT_VERIFIABLE` | metric absent from XBRL | qualitative / non-standard |

On a `MISMATCH` the Verifier writes a correction into the state and the graph's
conditional edge routes back to the Synthesizer (up to `verify_max_retries`
times). The retry budget lives in the graph edge, not the agent, so the agent
stays a pure function of its input.

---

## Confidence calibration methodology

The Confidence Scorer (`herald/agents/confidence.py`) computes a raw score from
four **structural** signals — never an LLM self-assessment:

```
raw = 0.40 · verification_rate
    + 0.30 · source_coverage
    + 0.20 · retrieval_signal_strength
    + 0.10 · decomposition_completeness
```

The raw score is then mapped through a fitted calibrator.

**Expected Calibration Error (ECE)** measures how far reported confidence
strays from empirical accuracy. Bin predictions by confidence; for each bin
compute `|average_confidence − accuracy|`; take the size-weighted mean
(`herald/evaluation/metrics.py::expected_calibration_error`). ECE `0` is perfect;
the project target is `0.07`.

**Why isotonic regression** (`herald/evaluation/calibrator.py`) over Platt
scaling: Platt assumes the reliability curve is a sigmoid. We have no reason to
believe that. Isotonic regression assumes only monotonicity — higher raw scores
should not map to lower probabilities — and fits the empirical curve directly.
The fitted curve is stored as `(x, y)` threshold arrays so inference is a single
`numpy.interp` with no scikit-learn dependency at serving time. See
[ADR 004](docs/adr/004-calibration-isotonic-regression.md).

**How to read the score:** a reported `0.85` means that, across the calibration
set, answers scored near `0.85` were correct about 85% of the time. It is a
frequency statement with empirical backing, not a vibe.

---

## Production concerns

* **Circuit breaker** (`production/circuit_breaker.py`): a `CLOSED → OPEN →
  HALF_OPEN` state machine trips after consecutive failures or a slow call, so a
  degraded EDGAR/LLM dependency fails fast instead of stalling the pipeline.
* **Tiered cache** (`production/cache.py`): immutable XBRL/embeddings/section
  parses persist in SQLite; LLM syntheses are session-scoped; verification is
  never cached.
* **Rate limiter** (`production/rate_limiter.py`): an async token bucket keeps
  EDGAR requests within SEC's 10 req/s limit.
* **Audit trail** (`production/audit_logger.py`): every query persists a complete
  `AuditRecord` — plan, timings, verification, confidence, tokens, cost — queryable
  from SQLite.
* **Streaming** (`api/streaming.py`): SSE emits each agent's result as it
  completes, so an analyst sees the financial numbers within seconds and can
  cancel a bad decomposition early.
