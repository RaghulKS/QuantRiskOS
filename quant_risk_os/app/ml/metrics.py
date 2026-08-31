from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import pandas as pd


def binary_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold),
        "accuracy": _safe_metric(accuracy_score, y_true, y_pred),
        "precision": _safe_metric(precision_score, y_true, y_pred, zero_division=0),
        "recall": _safe_metric(recall_score, y_true, y_pred, zero_division=0),
        "f1": _safe_metric(f1_score, y_true, y_pred, zero_division=0),
        "roc_auc": _safe_metric(roc_auc_score, y_true, y_score),
        "pr_auc": _safe_metric(average_precision_score, y_true, y_score),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "accuracy": _safe_metric(accuracy_score, y_true, y_pred),
        "precision_macro": _safe_metric(precision_score, y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": _safe_metric(recall_score, y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": _safe_metric(f1_score, y_true, y_pred, average="macro", zero_division=0),
    }


def tune_threshold(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    best = {"threshold": 0.5, "f1": -1.0, "precision": 0.0, "recall": 0.0}
    for threshold in np.linspace(0.05, 0.95, 37):
        y_pred = (y_score >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best["f1"]:
            best = {
                "threshold": float(threshold),
                "f1": float(f1),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            }
    return best


def recall_at_fixed_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.05) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    thresholds = np.unique(np.quantile(y_score, np.linspace(0, 1, 101)))
    best = {"threshold": 1.0, "recall": 0.0, "fpr": 0.0}
    negatives = max(1, int((y_true == 0).sum()))
    positives = max(1, int((y_true == 1).sum()))
    for threshold in thresholds:
        y_pred = (y_score >= threshold).astype(int)
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fpr = fp / negatives
        recall = tp / positives
        if fpr <= max_fpr and recall >= best["recall"]:
            best = {"threshold": float(threshold), "recall": float(recall), "fpr": float(fpr)}
    return best


def calibration_summary(y_true: np.ndarray, y_score: np.ndarray, bins: int = 10) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=False):
        mask = (y_score >= low) & (y_score < high if high < 1 else y_score <= high)
        if not mask.any():
            continue
        rows.append(
            {
                "score_bin": f"{low:.1f}-{high:.1f}",
                "mean_score": float(y_score[mask].mean()),
                "observed_rate": float(y_true[mask].mean()),
                "count": int(mask.sum()),
            }
        )
    brier = float(np.mean((y_score - y_true) ** 2))
    return {"brier_score": brier, "bins": rows}


def cost_based_fraud_evaluation(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    review_cost: float = 12.0,
    fraud_loss: float = 350.0,
) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    reviews = int(y_pred.sum())
    avoided_loss = tp * fraud_loss
    missed_loss = fn * fraud_loss
    total_review_cost = reviews * review_cost
    net_value = avoided_loss - missed_loss - total_review_cost
    return {
        "review_count": float(reviews),
        "true_positive_reviews": float(tp),
        "false_positive_reviews": float(fp),
        "missed_fraud_count": float(fn),
        "avoided_loss": float(avoided_loss),
        "missed_loss": float(missed_loss),
        "review_cost": float(total_review_cost),
        "net_value": float(net_value),
    }


def subgroup_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: np.ndarray,
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    groups = np.asarray(groups).astype(str)
    out: dict[str, Any] = {}
    for group in sorted(set(groups)):
        mask = groups == group
        if mask.sum() < 8 or len(set(y_true[mask])) < 2:
            out[group] = {"rows": int(mask.sum()), "pr_auc": None, "roc_auc": None}
            continue
        out[group] = {
            "rows": int(mask.sum()),
            "pr_auc": _safe_metric(average_precision_score, y_true[mask], y_score[mask]),
            "roc_auc": _safe_metric(roc_auc_score, y_true[mask], y_score[mask]),
            "positive_rate": float(y_true[mask].mean()),
        }
    return out


def temporal_stability(
    y_true: np.ndarray,
    y_score: np.ndarray,
    timestamps: np.ndarray,
    n_buckets: int = 3,
) -> dict[str, Any]:
    order = np.argsort(pd.to_datetime(timestamps).astype(np.int64))
    y_true = np.asarray(y_true).astype(int)[order]
    y_score = np.asarray(y_score).astype(float)[order]
    edges = np.array_split(np.arange(len(y_true)), n_buckets)
    buckets = {}
    for i, idx in enumerate(edges, start=1):
        if len(idx) < 8 or len(set(y_true[idx])) < 2:
            buckets[f"bucket_{i}"] = {"rows": int(len(idx)), "pr_auc": None}
            continue
        buckets[f"bucket_{i}"] = {
            "rows": int(len(idx)),
            "pr_auc": _safe_metric(average_precision_score, y_true[idx], y_score[idx]),
            "roc_auc": _safe_metric(roc_auc_score, y_true[idx], y_score[idx]),
        }
    return buckets


def _safe_metric(func, *args, **kwargs) -> float:
    try:
        value = func(*args, **kwargs)
    except ValueError:
        return 0.0
    if isinstance(value, np.generic):
        return float(value)
    return float(value)

