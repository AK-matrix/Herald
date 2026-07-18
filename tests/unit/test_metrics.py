"""Unit tests for evaluation metrics."""

from __future__ import annotations

import pytest

from herald.evaluation.metrics import expected_calibration_error, numeric_match


def test_numeric_match_within_tolerance() -> None:
    assert numeric_match(383_285_000_000, 383_285_000_000)
    assert numeric_match(383_000_000_000, 383_285_000_000, tolerance=0.01)  # ~0.07%
    assert not numeric_match(400_000_000_000, 383_285_000_000, tolerance=0.01)


def test_numeric_match_handles_none_and_zero() -> None:
    assert not numeric_match(None, 100.0)
    assert numeric_match(0.0, 0.0)
    assert not numeric_match(1.0, 0.0)


def test_ece_zero_for_perfect_calibration() -> None:
    # Confidence 0.9 with exactly 90% correct -> ECE ~ 0.
    confidences = [0.9] * 10
    outcomes = [1] * 9 + [0]
    assert expected_calibration_error(confidences, outcomes, n_bins=10) == pytest.approx(
        0.0, abs=1e-9
    )


def test_ece_large_for_overconfidence() -> None:
    # Confidence 0.9 but only 50% correct -> ECE ~ 0.4.
    confidences = [0.9] * 10
    outcomes = [1, 0] * 5
    assert expected_calibration_error(confidences, outcomes, n_bins=10) == pytest.approx(
        0.4, abs=1e-9
    )


def test_ece_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="non-empty and equal length"):
        expected_calibration_error([], [])
    with pytest.raises(ValueError, match="equal length"):
        expected_calibration_error([0.5], [1, 0])
