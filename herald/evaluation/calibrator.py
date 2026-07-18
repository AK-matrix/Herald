"""Isotonic-regression confidence calibration.

Isotonic regression is chosen over Platt scaling because it is non-parametric
and monotone: it makes no assumption about the shape of the reliability curve,
only that higher raw scores should not map to lower probabilities. The fitted
curve is stored as ``(x, y)`` threshold arrays so inference needs only
``numpy.interp`` — no scikit-learn dependency at serving time.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from herald.evaluation.metrics import expected_calibration_error
from herald.exceptions import CalibrationError


class IsotonicCalibrator:
    """Maps raw confidence scores to calibrated probabilities."""

    def __init__(self) -> None:
        self._x: list[float] | None = None
        self._y: list[float] | None = None

    @property
    def fitted(self) -> bool:
        """Whether the calibrator has been fitted."""
        return self._x is not None and self._y is not None

    def fit(self, raw_scores: list[float], outcomes: list[int]) -> None:
        """Fit the isotonic curve on (raw_score, correctness) pairs.

        Args:
            raw_scores: Uncalibrated confidence scores in ``[0, 1]``.
            outcomes: 1 if the corresponding answer was correct, else 0.

        Raises:
            ValueError: If inputs are empty or of unequal length.
        """
        if not raw_scores or len(raw_scores) != len(outcomes):
            raise ValueError("raw_scores and outcomes must be non-empty and equal length")
        model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        model.fit(raw_scores, outcomes)
        self._x = [float(v) for v in model.X_thresholds_]
        self._y = [float(v) for v in model.y_thresholds_]

    def calibrate(self, raw_score: float) -> float:
        """Return the calibrated probability for a raw score.

        Raises:
            CalibrationError: If the calibrator has not been fitted.
        """
        if self._x is None or self._y is None:
            raise CalibrationError("calibrator used before fitting")
        return float(np.interp(raw_score, self._x, self._y))

    def measure_ece(
        self, raw_scores: list[float], outcomes: list[int], *, n_bins: int = 10
    ) -> float:
        """Return the ECE of the calibrated scores against outcomes."""
        calibrated = [self.calibrate(score) for score in raw_scores]
        return expected_calibration_error(calibrated, outcomes, n_bins=n_bins)

    def save(self, path: str | Path) -> None:
        """Persist the fitted curve to JSON.

        Raises:
            CalibrationError: If the calibrator has not been fitted.
        """
        if self._x is None or self._y is None:
            raise CalibrationError("cannot save an unfitted calibrator")
        Path(path).write_text(json.dumps({"x": self._x, "y": self._y}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> IsotonicCalibrator:
        """Load a fitted calibrator from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        calibrator = cls()
        calibrator._x = [float(v) for v in payload["x"]]
        calibrator._y = [float(v) for v in payload["y"]]
        return calibrator
