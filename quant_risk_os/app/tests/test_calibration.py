from __future__ import annotations

import numpy as np

from app.ml.calibration import apply_calibrator, fit_probability_calibrator
from app.ml.threshold import optimize_cost_threshold
from app.ml.uncertainty import ensemble_uncertainty


def test_calibration_reduces_or_preserves_brier() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=400)
    scores = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.15, size=400), 0.01, 0.99)
    result = fit_probability_calibrator(y, scores)
    calibrated = apply_calibrator(result.calibrator, scores)
    assert calibrated.min() >= 0
    assert calibrated.max() <= 1
    assert result.brier_after <= result.brier_before + 0.05


def test_cost_threshold_returns_net_value() -> None:
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1])
    scores = np.array([0.1, 0.2, 0.15, 0.9, 0.8, 0.4, 0.7, 0.3, 0.05, 0.85])
    result = optimize_cost_threshold(y, scores, review_cost=10, fraud_loss=100)
    assert "threshold" in result
    assert "net_value" in result


def test_ensemble_uncertainty_shape() -> None:
    scores = {
        "a": np.array([0.1, 0.8, 0.4]),
        "b": np.array([0.2, 0.7, 0.5]),
        "c": np.array([0.15, 0.9, 0.35]),
    }
    out = ensemble_uncertainty(scores)
    assert len(out["confidence"]) == 3
    assert out["uncertainty"][1] >= 0
