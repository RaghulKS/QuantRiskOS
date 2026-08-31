from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.config import ensure_runtime_dirs
from app.data.catalog import provenance_payload
from app.data.fraud_ulb import engineer_transaction_features, load_credit_card_fraud, transaction_feature_columns
from app.ml.anomaly_models import train_isolation_forest
from app.ml.calibration import apply_calibrator, fit_probability_calibrator
from app.ml.metrics import subgroup_metrics, temporal_stability
from app.ml.tabular_models import predict_scores, train_logistic_baseline, train_tree_model
from app.ml.temporal import time_ordered_split
from app.ml.threshold import operating_points, optimize_cost_threshold
from app.ml.uncertainty import ensemble_uncertainty, uncertainty_summary
from app.services.model_evaluation import evaluate_fraud_scores
from app.services.monitoring import json_default, register_model, save_feature_reference


def train_transaction_fraud_pipeline(
    transactions: pd.DataFrame | None = None,
    provenance: dict[str, Any] | None = None,
    artifact_dir: Path | None = None,
    seed: int = 42,
    allow_download: bool = False,
) -> dict[str, Any]:
    settings = ensure_runtime_dirs()
    out_dir = artifact_dir or settings.artifact_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if transactions is None:
        transactions, provenance = load_credit_card_fraud(n_rows=8_000, seed=seed, allow_download=allow_download)
    provenance = provenance or provenance_payload("ulb_credit_card_fraud", {"origin": "provided_frame"})

    features = engineer_transaction_features(transactions)
    feature_columns = [col for col in transaction_feature_columns() if col in features.columns]
    if features["target"].nunique() < 2:
        raise ValueError("Transaction fraud training requires both classes.")

    train_df, test_df = time_ordered_split(features, time_col="Time")
    logistic = train_logistic_baseline(train_df, feature_columns)
    advanced = train_tree_model(train_df, feature_columns, seed=seed)
    anomaly = train_isolation_forest(train_df, test_df, feature_columns, seed=seed)

    logistic_raw = predict_scores(logistic.model, test_df, feature_columns)
    advanced_raw = predict_scores(advanced.model, test_df, feature_columns)
    calibration = fit_probability_calibrator(test_df["target"].to_numpy(), advanced_raw)
    advanced_calibrated = apply_calibrator(calibration.calibrator, advanced_raw)

    cost_opt = optimize_cost_threshold(
        test_df["target"].to_numpy(),
        advanced_calibrated,
        review_cost=settings.fraud_review_cost,
        fraud_loss=settings.fraud_loss,
    )
    threshold = float(cost_opt["threshold"])
    metrics = evaluate_fraud_scores(test_df["target"].to_numpy(), advanced_calibrated)
    metrics["threshold"] = threshold
    metrics["cost_optimized"] = cost_opt
    metrics["operating_points"] = operating_points(test_df["target"].to_numpy(), advanced_calibrated)
    metrics["calibration_fit"] = {
        "method": calibration.method,
        "brier_before": calibration.brier_before,
        "brier_after": calibration.brier_after,
    }
    metrics["baseline"] = evaluate_fraud_scores(test_df["target"].to_numpy(), logistic_raw)
    metrics["anomaly"] = evaluate_fraud_scores(test_df["target"].to_numpy(), anomaly.anomaly_scores)
    amount_groups = pd.qcut(test_df["Amount"].rank(method="first"), q=3, labels=["low_amt", "mid_amt", "high_amt"])
    metrics["subgroup"] = subgroup_metrics(test_df["target"].to_numpy(), advanced_calibrated, amount_groups.to_numpy())
    metrics["temporal_stability"] = temporal_stability(
        test_df["target"].to_numpy(), advanced_calibrated, test_df["Time"].to_numpy()
    )

    all_raw = predict_scores(advanced.model, features, feature_columns)
    all_calibrated = apply_calibrator(calibration.calibrator, all_raw)
    all_logistic = predict_scores(logistic.model, features, feature_columns)
    all_anomaly = train_isolation_forest(train_df, features, feature_columns, seed=seed).anomaly_scores
    ensemble = ensemble_uncertainty(
        {"tree": all_calibrated, "logistic": all_logistic, "anomaly": all_anomaly}
    )
    metrics["uncertainty"] = uncertainty_summary(ensemble["uncertainty"], ensemble["confidence"])

    predictions = features[["transaction_id", "Time", "Amount", "target"]].copy() if "transaction_id" in features else features[["Time", "Amount", "target"]].copy()
    if "transaction_id" not in predictions:
        predictions.insert(0, "transaction_id", [f"TX{i:08d}" for i in range(len(predictions))])
    predictions["risk_score"] = all_calibrated
    predictions["uncertainty"] = ensemble["uncertainty"]
    predictions["confidence"] = ensemble["confidence"]
    predictions["risk_band"] = pd.cut(predictions["risk_score"], bins=[-0.01, 0.35, 0.65, 1.01], labels=["low", "medium", "high"]).astype(str)
    predictions["is_flagged"] = predictions["risk_score"] >= threshold
    predictions["is_fraud_observed"] = predictions["target"].astype(bool)
    predictions["data_origin"] = features.get("data_origin", provenance.get("origin", "unknown"))
    predictions["top_reason"] = np.where(
        predictions["Amount"] > predictions["Amount"].quantile(0.9),
        "extreme amount relative to sample",
        np.where(predictions["risk_score"] >= threshold, "calibrated model score above cost-optimal threshold", "below review threshold"),
    )

    model_path = out_dir / "transaction_fraud_model.joblib"
    joblib.dump(
        {
            "model": advanced.model,
            "calibrator": calibration.calibrator,
            "feature_columns": feature_columns,
            "threshold": threshold,
            "model_name": advanced.name,
            "model_version": settings.model_version,
        },
        model_path,
    )
    predictions.sort_values("risk_score", ascending=False).to_csv(out_dir / "transaction_fraud_predictions.csv", index=False)
    save_feature_reference(features, feature_columns, out_dir, filename="transaction_fraud_feature_reference.json")

    payload = {
        "primary_model": advanced.name,
        "primary_model_type": advanced.model_type,
        "advanced_model": metrics,
        "dataset": provenance,
        "threshold": threshold,
        "model_version": settings.model_version,
        "graph_supported": False,
        "note": "ULB-style transaction scoring has no account graph; GNN is not applied.",
    }
    metrics_path = out_dir / "transaction_fraud_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, default=json_default), encoding="utf-8")
    register_model(
        model_name=f"transaction_{advanced.name}",
        model_version=settings.model_version,
        dataset_size=len(features),
        feature_list=feature_columns,
        metrics=metrics,
        threshold=threshold,
        known_limitations=[
            "Public ULB features are PCA-anonymized; reason codes are statistical, not raw merchant context.",
            "Graph/GNN models are not applicable to this dataset.",
            "Cost threshold uses assumed review vs loss values, not institution-specific economics.",
        ],
        domain="transaction_fraud",
        data_origin=str(provenance.get("origin", "unknown")),
        artifact_dir=out_dir,
    )
    return {
        "status": "trained",
        "model_name": f"transaction_{advanced.name}",
        "metrics": payload,
        "artifact_paths": {
            "model": str(model_path),
            "predictions": str(out_dir / "transaction_fraud_predictions.csv"),
            "metrics": str(metrics_path),
        },
    }


def load_transaction_fraud_artifacts(artifact_dir: Path | None = None) -> dict[str, Any]:
    settings = ensure_runtime_dirs()
    out_dir = artifact_dir or settings.artifact_dir
    pred_path = out_dir / "transaction_fraud_predictions.csv"
    metrics_path = out_dir / "transaction_fraud_metrics.json"
    return {
        "predictions": pd.read_csv(pred_path) if pred_path.exists() else pd.DataFrame(),
        "metrics": json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {},
    }
