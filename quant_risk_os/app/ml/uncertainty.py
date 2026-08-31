from __future__ import annotations

from typing import Any

import numpy as np


def ensemble_uncertainty(score_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Disagreement across model families as a simple, interpretable uncertainty signal."""
    stacked = np.column_stack([np.asarray(values, dtype=float) for values in score_dict.values()])
    mean = stacked.mean(axis=1)
    std = stacked.std(axis=1)
    confidence = np.clip(1.0 - (std / 0.35), 0.05, 0.99)
    return {
        "ensemble_mean": mean,
        "uncertainty": std,
        "confidence": confidence,
    }


def probability_interval(score: np.ndarray, uncertainty: np.ndarray, z: float = 1.0) -> dict[str, np.ndarray]:
    score = np.asarray(score, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)
    return {
        "lower": np.clip(score - z * uncertainty, 0.0, 1.0),
        "upper": np.clip(score + z * uncertainty, 0.0, 1.0),
    }


def uncertainty_summary(uncertainty: np.ndarray, confidence: np.ndarray) -> dict[str, Any]:
    return {
        "mean_uncertainty": float(np.mean(uncertainty)),
        "p90_uncertainty": float(np.quantile(uncertainty, 0.9)),
        "mean_confidence": float(np.mean(confidence)),
        "low_confidence_share": float(np.mean(confidence < 0.45)),
    }
