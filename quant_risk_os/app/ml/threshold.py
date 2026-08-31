from __future__ import annotations

from typing import Any

import numpy as np

from app.ml.metrics import cost_based_fraud_evaluation, recall_at_fixed_fpr


def optimize_cost_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    review_cost: float = 12.0,
    fraud_loss: float = 350.0,
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    best: dict[str, Any] | None = None
    for threshold in np.linspace(0.05, 0.95, 37):
        evaluation = cost_based_fraud_evaluation(
            y_true, y_score, threshold=float(threshold), review_cost=review_cost, fraud_loss=fraud_loss
        )
        evaluation["threshold"] = float(threshold)
        if best is None or evaluation["net_value"] > best["net_value"]:
            best = evaluation
    assert best is not None
    best["cost_assumptions"] = {
        "review_cost": review_cost,
        "fraud_loss": fraud_loss,
        "note": "Analyst review cost vs expected missed-fraud loss. Not accounting PnL.",
    }
    return best


def operating_points(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, Any]:
    return {
        "recall_at_1pct_fpr": recall_at_fixed_fpr(y_true, y_score, max_fpr=0.01),
        "recall_at_5pct_fpr": recall_at_fixed_fpr(y_true, y_score, max_fpr=0.05),
        "recall_at_10pct_fpr": recall_at_fixed_fpr(y_true, y_score, max_fpr=0.10),
    }
