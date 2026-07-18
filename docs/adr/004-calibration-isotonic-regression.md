# ADR 004: Isotonic regression for confidence calibration

## Status

Accepted.

## Context

Every answer ships with a confidence score. For the score to be useful it must
be *calibrated*: when the system reports `0.85`, answers should be correct about
85% of the time. The raw score is a weighted combination of four structural
signals (verification rate, source coverage, retrieval strength, decomposition
completeness) and has no reason to be a probability on its own.

We need a mapping from raw score to calibrated probability, fit on labelled
benchmark outcomes.

## Decision

Fit the raw-score → probability mapping with **isotonic regression**
(`herald/evaluation/calibrator.py`). Fitting uses scikit-learn's
`IsotonicRegression`; the fitted curve is extracted as `(x, y)` threshold arrays
and stored as JSON, so inference is a single `numpy.interp` with no scikit-learn
dependency at serving time. Calibration quality is measured with Expected
Calibration Error (ECE) on a held-out split.

## Consequences

* **Positive:** Isotonic regression assumes only monotonicity — higher raw
  scores map to no-lower probabilities — and otherwise fits the empirical
  reliability curve exactly, with no distributional assumption.
* **Positive:** Serving is dependency-light and deterministic (interpolation over
  stored thresholds).
* **Negative:** Non-parametric fits need enough labelled data to avoid
  overfitting; with few points the curve can be steppy. Mitigated by fitting on
  the 150-question calibration split and reporting held-out ECE.
* **Negative:** The calibrator must be refit when the scoring signals or their
  weights change.

## Alternatives considered

* **Platt scaling (logistic fit).** Rejected: assumes the reliability curve is a
  sigmoid; we have no basis for that shape, and a mis-specified parametric form
  biases the probabilities.
* **Raw LLM self-reported confidence.** Rejected: uncalibrated and gameable; the
  whole point is to replace intuition with a measured frequency.
* **Temperature scaling.** Rejected: designed for neural-network logits, not a
  hand-weighted signal combination, and still parametric.
