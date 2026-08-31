from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.config import ensure_runtime_dirs
from app.data.catalog import provenance_payload
from app.database import read_table
from app.ml.anomaly_models import train_isolation_forest
from app.ml.backtester import backtest_microstructure_signal, evaluate_microstructure_risk_skill
from app.ml.calibration import apply_calibrator, fit_probability_calibrator
from app.ml.deep_lob_model import train_lob_classifier
from app.ml.gnn_model import predict_graph_scores, train_graph_risk_model
from app.ml.metrics import subgroup_metrics, temporal_stability
from app.ml.tabular_models import predict_scores, train_logistic_baseline, train_tree_model
from app.ml.threshold import operating_points, optimize_cost_threshold
from app.ml.uncertainty import ensemble_uncertainty, uncertainty_summary
from app.services.explainability import generate_model_card, global_feature_attribution
from app.services.feature_engineering import (
    FRAUD_FEATURE_COLUMNS,
    GRAPH_FEATURES,
    build_fraud_features,
    build_lob_features,
    fit_fraud_feature_context,
)
from app.services.model_evaluation import evaluate_fraud_scores
from app.services.monitoring import json_default, register_model, save_feature_reference


def train_fraud_pipeline(
    transactions: pd.DataFrame | None = None,
    artifact_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    settings = ensure_runtime_dirs()
    out_dir = artifact_dir or settings.artifact_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    transactions = transactions if transactions is not None else read_table("transactions")
    if transactions.empty:
        raise ValueError("No transactions found. Run python scripts/seed_data.py first.")

    tx = transactions.copy()
    tx["timestamp"] = pd.to_datetime(tx["timestamp"])
    last_times = tx.groupby("sender_account_id")["timestamp"].max().sort_values()
    split_idx = max(1, int(len(last_times) * 0.8))
    train_accounts = set(last_times.index[:split_idx].astype(str))
    split_time = last_times.iloc[max(0, split_idx - 1)]
    train_tx = tx[tx["timestamp"] <= split_time]
    context = fit_fraud_feature_context(train_tx)
    features = build_fraud_features(tx, context=context)
    if features["target"].nunique() < 2:
        raise ValueError("Fraud model training requires both positive and negative account labels.")

    feature_columns = [col for col in FRAUD_FEATURE_COLUMNS if col in features.columns]
    train_df = features[features["account_id"].astype(str).isin(train_accounts)].copy()
    test_df = features[~features["account_id"].astype(str).isin(train_accounts)].copy()
    if test_df.empty or train_df.empty:
        split = max(1, int(len(features) * 0.8))
        ordered = features.sort_values("last_transaction")
        train_df, test_df = ordered.iloc[:split].copy(), ordered.iloc[split:].copy()

    logistic = train_logistic_baseline(train_df, feature_columns)
    advanced = train_tree_model(train_df, feature_columns, seed=seed)

    logistic_scores = predict_scores(logistic.model, test_df, feature_columns)
    advanced_raw = predict_scores(advanced.model, test_df, feature_columns)
    calibration = fit_probability_calibrator(test_df["target"].to_numpy(), advanced_raw)
    advanced_scores = apply_calibrator(calibration.calibrator, advanced_raw)
    logistic_metrics = evaluate_fraud_scores(test_df["target"].to_numpy(), logistic_scores)
    advanced_metrics = evaluate_fraud_scores(test_df["target"].to_numpy(), advanced_scores)

    anomaly = train_isolation_forest(train_df, test_df, feature_columns, seed=seed)
    anomaly_metrics = evaluate_fraud_scores(test_df["target"].to_numpy(), anomaly.anomaly_scores)

    tabular_columns = [col for col in feature_columns if col not in GRAPH_FEATURES]
    tabular_model = train_tree_model(train_df, tabular_columns, seed=seed)
    tabular_scores = predict_scores(tabular_model.model, test_df, tabular_columns)
    tabular_metrics = evaluate_fraud_scores(test_df["target"].to_numpy(), tabular_scores)

    graph_model = train_graph_risk_model(train_df, transactions=train_tx, seed=seed)
    graph_test_scores = predict_graph_scores(graph_model, test_df)
    graph_eval = evaluate_fraud_scores(test_df["target"].to_numpy(), graph_test_scores)

    cost_opt = optimize_cost_threshold(
        test_df["target"].to_numpy(),
        advanced_scores,
        review_cost=settings.fraud_review_cost,
        fraud_loss=settings.fraud_loss,
    )
    threshold = float(cost_opt["threshold"])
    advanced_metrics["threshold"] = threshold
    advanced_metrics["cost_optimized"] = cost_opt
    advanced_metrics["operating_points"] = operating_points(test_df["target"].to_numpy(), advanced_scores)
    advanced_metrics["calibration_fit"] = {
        "method": calibration.method,
        "brier_before": calibration.brier_before,
        "brier_after": calibration.brier_after,
    }
    if "amount_mean" in test_df:
        groups = pd.qcut(test_df["amount_mean"].rank(method="first"), q=3, labels=["low", "mid", "high"])
        advanced_metrics["subgroup"] = subgroup_metrics(
            test_df["target"].to_numpy(), advanced_scores, groups.astype(str).to_numpy()
        )
    advanced_metrics["temporal_stability"] = temporal_stability(
        test_df["target"].to_numpy(), advanced_scores, test_df["last_transaction"].to_numpy()
    )

    all_raw = predict_scores(advanced.model, features, feature_columns)
    all_scores = apply_calibrator(calibration.calibrator, all_raw)
    all_logistic = predict_scores(logistic.model, features, feature_columns)
    all_anomaly = train_isolation_forest(train_df, features, feature_columns, seed=seed).anomaly_scores
    all_graph = predict_graph_scores(graph_model, features)
    ensemble = ensemble_uncertainty({"tree": all_scores, "logistic": all_logistic, "anomaly": all_anomaly})
    advanced_metrics["uncertainty"] = uncertainty_summary(ensemble["uncertainty"], ensemble["confidence"])

    predictions = features[["account_id", "target", *feature_columns]].copy()
    predictions["risk_score"] = all_scores
    predictions["graph_score"] = all_graph
    predictions["uncertainty"] = ensemble["uncertainty"]
    predictions["confidence"] = ensemble["confidence"]
    predictions["risk_band"] = pd.cut(
        predictions["risk_score"],
        bins=[-0.01, 0.35, 0.65, 1.01],
        labels=["low", "medium", "high"],
    ).astype(str)
    predictions["is_flagged"] = predictions["risk_score"] >= threshold
    predictions["is_fraud_observed"] = predictions["target"].astype(bool)
    predictions["data_origin"] = "synthetic"
    predictions["top_reason"] = predictions.apply(_top_reason, axis=1)

    importance = global_feature_attribution(
        advanced.model,
        test_df,
        feature_columns,
        test_df["target"],
        out_dir,
    )

    model_path = out_dir / "fraud_model.joblib"
    baseline_path = out_dir / "fraud_logistic_baseline.joblib"
    anomaly_path = out_dir / "fraud_isolation_forest.joblib"
    joblib.dump(
        {
            "model": advanced.model,
            "calibrator": calibration.calibrator,
            "feature_columns": feature_columns,
            "threshold": threshold,
            "model_version": settings.model_version,
        },
        model_path,
    )
    joblib.dump({"model": logistic.model, "feature_columns": feature_columns}, baseline_path)
    joblib.dump({"model": anomaly.model, "feature_columns": feature_columns}, anomaly_path)
    features.to_csv(out_dir / "fraud_features.csv", index=False)
    predictions.sort_values("risk_score", ascending=False).to_csv(out_dir / "fraud_predictions.csv", index=False)
    save_feature_reference(features, feature_columns, out_dir)

    provenance = provenance_payload(
        "synthetic_account_network",
        {"rows": int(len(tx)), "accounts": int(features["account_id"].nunique())},
    )
    metrics = {
        "primary_model": advanced.name,
        "primary_model_type": advanced.model_type,
        "model_version": settings.model_version,
        "advanced_model": advanced_metrics,
        "baseline_model": logistic_metrics,
        "anomaly_model": anomaly_metrics,
        "ablation": {
            "tabular_only": tabular_metrics,
            "tabular_plus_graph": advanced_metrics,
            "graph_only": graph_eval,
            "pr_auc_delta": float(advanced_metrics["pr_auc"] - tabular_metrics["pr_auc"]),
        },
        "graph_model": {
            "model_type": graph_model.model_type,
            "optional_dependency_used": graph_model.optional_dependency_used,
            "note": graph_model.note,
            "holdout": graph_eval,
        },
        "xgboost_used": advanced.optional_dependency_used,
        "dataset_size": int(len(features)),
        "threshold": threshold,
        "feature_importance_top5": importance[:5],
        "dataset": provenance,
        "leakage_controls": [
            "Time-aware account split by last transaction timestamp.",
            "Merchant/location rates and known-fraud graph distance fitted on the training window only.",
        ],
    }
    metrics_path = out_dir / "fraud_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, default=json_default), encoding="utf-8")

    limitations = [
        "Account-network labels are synthetic motifs and will overstate live institution performance.",
        "Graph features use full topology with training-window fraud labels only.",
        "The optional analyst assistant only summarizes computed evidence.",
        "This platform does not execute trades and does not report PnL.",
    ]
    model_card_path = generate_model_card(
        advanced.name,
        settings.model_version,
        advanced_metrics,
        feature_columns,
        out_dir,
        limitations,
    )
    register_model(
        model_name=advanced.name,
        model_version=settings.model_version,
        dataset_size=len(features),
        feature_list=feature_columns,
        metrics=advanced_metrics,
        threshold=threshold,
        known_limitations=limitations,
        domain="transaction_fraud",
        data_origin="synthetic",
        artifact_dir=out_dir,
    )

    from app.services.alerts import build_ranked_alerts

    build_ranked_alerts(artifact_dir=out_dir)

    return {
        "status": "trained",
        "model_name": advanced.name,
        "metrics": metrics,
        "artifact_paths": {
            "model": str(model_path),
            "baseline": str(baseline_path),
            "anomaly": str(anomaly_path),
            "predictions": str(out_dir / "fraud_predictions.csv"),
            "features": str(out_dir / "fraud_features.csv"),
            "metrics": str(metrics_path),
            "model_card": str(model_card_path),
        },
    }


def train_lob_pipeline(
    lob_events: pd.DataFrame | None = None,
    artifact_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    settings = ensure_runtime_dirs()
    out_dir = artifact_dir or settings.artifact_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lob_events = lob_events if lob_events is not None else read_table("limit_order_book_events")
    if lob_events.empty:
        raise ValueError("No limit order book events found. Run python scripts/seed_data.py first.")

    features = build_lob_features(lob_events)
    result = train_lob_classifier(features, out_dir, seed=seed)
    risk_skill = evaluate_microstructure_risk_skill(result.predictions)
    hypothetical = backtest_microstructure_signal(result.predictions)
    metrics = {
        **result.metrics,
        "model_type": result.model_type,
        "risk_skill": risk_skill,
        "backtest": hypothetical,
        "dataset_size": int(len(features)),
        "feature_columns": result.feature_columns,
        "dataset": provenance_payload("synthetic_lob", {"rows": int(len(features))}),
        "disclaimer": "LOB next-move evaluation is a research diagnostic on synthetic books, not executable alpha or PnL.",
    }
    predictions_path = out_dir / "lob_predictions.csv"
    metrics_path = out_dir / "lob_metrics.json"
    result.predictions.to_csv(predictions_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2, default=json_default), encoding="utf-8")
    register_model(
        model_name=result.model_type,
        model_version="v1",
        dataset_size=len(features),
        feature_list=result.feature_columns,
        metrics=result.metrics,
        threshold=None,
        known_limitations=[
            "LOB data is synthetic and should not be interpreted as deployable alpha.",
            "Risk-skill metrics are diagnostics, not executed trading PnL.",
        ],
        domain="market_liquidity",
        data_origin="synthetic",
        artifact_dir=out_dir,
    )
    return {
        "status": "trained",
        "model_name": result.model_type,
        "metrics": metrics,
        "artifact_paths": {
            "model": result.artifact_path,
            "predictions": str(predictions_path),
            "metrics": str(metrics_path),
        },
    }


def load_fraud_artifacts(artifact_dir: Path | None = None) -> dict[str, Any]:
    settings = ensure_runtime_dirs()
    out_dir = artifact_dir or settings.artifact_dir
    predictions_path = out_dir / "fraud_predictions.csv"
    features_path = out_dir / "fraud_features.csv"
    metrics_path = out_dir / "fraud_metrics.json"
    return {
        "predictions": pd.read_csv(predictions_path) if predictions_path.exists() else pd.DataFrame(),
        "features": pd.read_csv(features_path) if features_path.exists() else pd.DataFrame(),
        "metrics": json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {},
    }


def _top_reason(row: pd.Series) -> str:
    if row.get("shared_device_count", 0) >= 3:
        return "shared device fraud-ring exposure"
    if row.get("cycle_indicator", 0) >= 1:
        return "circular transaction flow"
    if row.get("velocity_1h", 0) >= 4:
        return "high transaction velocity"
    if row.get("amount_z_score", 0) >= 1.5:
        return "abnormal amount pattern"
    if row.get("distance_to_known_fraud", 5) <= 1:
        return "near known fraud account"
    return "combined moderate model signals"
