from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


@dataclass
class CalibrationResult:
    method: str
    calibrator: Any
    brier_before: float
    brier_after: float


def fit_probability_calibrator(
    y_true: np.ndarray,
    y_score: np.ndarray,
    method: str = "auto",
) -> CalibrationResult:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.clip(np.asarray(y_score).astype(float), 1e-6, 1 - 1e-6)
    brier_before = float(np.mean((y_score - y_true) ** 2))
    if method == "auto":
        method = "isotonic" if len(np.unique(y_true)) == 2 and len(y_true) >= 80 else "sigmoid"

    if method == "isotonic":
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4)
        calibrator.fit(y_score, y_true)
        calibrated = np.asarray(calibrator.transform(y_score), dtype=float)
    else:
        calibrator = LogisticRegression(max_iter=400)
        calibrator.fit(y_score.reshape(-1, 1), y_true)
        calibrated = calibrator.predict_proba(y_score.reshape(-1, 1))[:, 1]
        method = "sigmoid"
    brier_after = float(np.mean((calibrated - y_true) ** 2))
    return CalibrationResult(method=method, calibrator=calibrator, brier_before=brier_before, brier_after=brier_after)


def apply_calibrator(calibrator: Any, y_score: np.ndarray) -> np.ndarray:
    scores = np.clip(np.asarray(y_score).astype(float), 1e-6, 1 - 1e-6)
    if hasattr(calibrator, "transform"):
        return np.clip(np.asarray(calibrator.transform(scores), dtype=float), 1e-4, 1 - 1e-4)
    if hasattr(calibrator, "predict_proba"):
        return np.asarray(calibrator.predict_proba(scores.reshape(-1, 1))[:, 1], dtype=float)
    return scores
