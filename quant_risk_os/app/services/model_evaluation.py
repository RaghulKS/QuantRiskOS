from __future__ import annotations

from typing import Any

import numpy as np

from app.ml.metrics import (
    binary_classification_metrics,
    calibration_summary,
    cost_based_fraud_evaluation,
    recall_at_fixed_fpr,
    tune_threshold,
)


def evaluate_fraud_scores(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, Any]:
    threshold_info = tune_threshold(y_true, y_score)
    threshold = threshold_info["threshold"]
    metrics = binary_classification_metrics(y_true, y_score, threshold=threshold)
    metrics["threshold_tuning"] = threshold_info
    metrics["recall_at_5pct_fpr"] = recall_at_fixed_fpr(y_true, y_score, max_fpr=0.05)
    metrics["calibration"] = calibration_summary(y_true, y_score)
    metrics["cost_based"] = cost_based_fraud_evaluation(y_true, y_score, threshold=threshold)
    return metrics

