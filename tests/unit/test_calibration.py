"""Unit tests for the isotonic confidence calibrator."""

from __future__ import annotations

from pathlib import Path

import pytest

from herald.evaluation.calibrator import IsotonicCalibrator
from herald.exceptions import CalibrationError


def _monotonic_dataset() -> tuple[list[float], list[int]]:
    # Correctness rises with the raw score; a clean step at 0.5.
    raw = [i / 100 for i in range(100)]
    outcomes = [1 if score > 0.5 else 0 for score in raw]
    return raw, outcomes


def test_calibrate_before_fit_raises() -> None:
    with pytest.raises(CalibrationError, match="before fitting"):
        IsotonicCalibrator().calibrate(0.5)


def test_calibration_is_monotonic() -> None:
    raw, outcomes = _monotonic_dataset()
    calibrator = IsotonicCalibrator()
    calibrator.fit(raw, outcomes)
    assert calibrator.calibrate(0.2) <= calibrator.calibrate(0.5) <= calibrator.calibrate(0.8)
    assert 0.0 <= calibrator.calibrate(0.9) <= 1.0


def test_calibration_reduces_ece() -> None:
    raw, outcomes = _monotonic_dataset()
    calibrator = IsotonicCalibrator()
    calibrator.fit(raw, outcomes)
    # Isotonic fit drives training-set ECE to ~0.
    assert calibrator.measure_ece(raw, outcomes) == pytest.approx(0.0, abs=0.02)


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    raw, outcomes = _monotonic_dataset()
    calibrator = IsotonicCalibrator()
    calibrator.fit(raw, outcomes)
    path = tmp_path / "calibration.json"
    calibrator.save(path)

    loaded = IsotonicCalibrator.load(path)
    assert loaded.fitted
    for probe in (0.1, 0.4, 0.6, 0.95):
        assert loaded.calibrate(probe) == pytest.approx(calibrator.calibrate(probe))


def test_save_unfitted_raises(tmp_path: Path) -> None:
    with pytest.raises(CalibrationError, match="unfitted"):
        IsotonicCalibrator().save(tmp_path / "x.json")
