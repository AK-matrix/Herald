# ADR 002: Cross-encoder re-ranking over score fusion

## Status

Accepted.

## Context

BM25 and dense retrieval each produce false positives that a score-combination
threshold cannot remove:

* BM25 rewards a chunk for containing "Apple" and "gross margin" even when the
  chunk is about a competitor mentioned in passing.
* Dense retrieval rewards a chunk about "profitability drivers" even when it
  belongs to the wrong company.

The two retrievers also produce scores on incompatible scales, so blending them
requires tuning a fragile weight.

## Decision

HERALD merges the BM25 and dense candidate lists with Reciprocal Rank Fusion
(`k=60`), which uses ranks rather than raw scores and needs no tuned weight. It
then re-scores the merged set with a cross-encoder
(`cross-encoder/ms-marco-MiniLM-L-6-v2`) that reads the query and each document
**jointly** and returns the top results (`herald/retrieval/cross_encoder.py`,
`herald/retrieval/hybrid.py`).

## Consequences

* **Positive:** Joint scoring correctly ranks "Apple's gross margin improved due
  to a Services mix shift" above "Competitor X saw margin compression, a tailwind
  Apple noted" — a distinction embedding similarity cannot make.
* **Positive:** On the Tier 2 retrieval ablation, the cross-encoder is the step
  that moves RAGAS from `0.68` to the `0.76` target.
* **Negative:** ~50 ms of local inference per (query, document) pair; mitigated
  by only re-ranking the ~40 fused candidates and running inference in a worker
  thread.
* **Negative:** Adds a model download and a `sentence-transformers` dependency.

## Alternatives considered

* **Weighted score fusion (α·BM25 + β·dense).** Rejected: requires tuning α/β and
  reconciling incompatible score scales; still cannot fix joint-relevance errors.
* **RRF alone, no re-ranking.** Rejected: measured `0.68` versus the `0.76`
  cross-encoder result — leaves accuracy on the table.
* **A hosted reranking API.** Rejected: adds latency, cost, and a network
  dependency for something that runs in ~50 ms locally.
