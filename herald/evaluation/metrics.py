"""Evaluation metrics: exact numeric match, ECE, and RAGAS (optional).

Tier 1 questions are scored by exact numeric match within a relative tolerance
(the XBRL ground truth is exact). Tier 2/3 use RAGAS, which is an optional
dependency because it pulls a heavy tree and issues its own LLM calls; callers
check :func:`ragas_available` before requesting it. Expected Calibration Error
quantifies how well confidence scores match empirical accuracy.
"""

from __future__ import annotations

from herald.exceptions import HeraldError


class RagasUnavailableError(HeraldError):
    """Raised when RAGAS metrics are requested but the package is not installed."""


def numeric_match(predicted: float | None, expected: float, *, tolerance: float = 0.01) -> bool:
    """Return whether a predicted value matches the expected within tolerance.

    Args:
        predicted: The value HERALD produced (``None`` if it produced none).
        expected: The XBRL ground-truth value.
        tolerance: Maximum allowed relative difference (default 1%).
    """
    if predicted is None:
        return False
    if expected == 0:
        return abs(predicted) <= tolerance
    return abs(predicted - expected) / abs(expected) <= tolerance


def expected_calibration_error(
    confidences: list[float], outcomes: list[int], *, n_bins: int = 10
) -> float:
    """Compute the Expected Calibration Error over equal-width bins.

    ECE = sum over bins of ``(bin_size / N) * |avg_confidence - accuracy|``.

    Args:
        confidences: Reported confidence for each example, in ``[0, 1]``.
        outcomes: 1 if the example was correct, else 0.
        n_bins: Number of equal-width confidence bins.

    Returns:
        The ECE in ``[0, 1]`` (lower is better).

    Raises:
        ValueError: If inputs are empty or of unequal length.
    """
    if not confidences or len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes must be non-empty and equal length")
    total = len(confidences)
    ece = 0.0
    for index in range(n_bins):
        low = index / n_bins
        high = (index + 1) / n_bins
        members = [
            (c, o)
            for c, o in zip(confidences, outcomes, strict=True)
            if (low < c <= high) or (index == 0 and c <= high)
        ]
        if not members:
            continue
        avg_conf = sum(c for c, _ in members) / len(members)
        accuracy = sum(o for _, o in members) / len(members)
        ece += (len(members) / total) * abs(avg_conf - accuracy)
    return ece


def ragas_available() -> bool:
    """Return whether the optional RAGAS dependency is importable."""
    try:
        import ragas  # noqa: F401
    except ImportError:
        return False
    return True
