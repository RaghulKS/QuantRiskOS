from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.config import ensure_runtime_dirs
from app.data.catalog import provenance_payload
from app.data.market_public import depth_to_microstructure, load_market_bars, load_order_book_snapshot
from app.ml.anomaly_models import train_isolation_forest
from app.ml.calibration import apply_calibrator, fit_probability_calibrator
from app.ml.market_risk import (
    engineer_market_features,
    market_model_feature_columns,
    stress_scenarios,
    tail_event_summary,
)
from app.ml.tabular_models import predict_scores, train_logistic_baseline, train_tree_model
from app.ml.temporal import rolling_origin_metrics, walk_forward_splits
from app.ml.threshold import optimize_cost_threshold
from app.services.model_evaluation import evaluate_fraud_scores
from app.services.monitoring import json_default, register_model, save_feature_reference


def train_market_pipeline(
    bars: pd.DataFrame | None = None,
    provenance: dict[str, Any] | None = None,
    artifact_dir: Path | None = None,
    symbol: str = "BTCUSDT",
    seed: int = 42,
    allow_download: bool = False,
) -> dict[str, Any]:
    settings = ensure_runtime_dirs()
    out_dir = artifact_dir or settings.artifact_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if bars is None:
        bars, provenance = load_market_bars(symbol=symbol, limit=settings.default_market_bars, allow_download=allow_download)
    provenance = provenance or provenance_payload("binance_public_klines", {"symbol": symbol})

    features = engineer_market_features(bars)
    feature_columns = market_model_feature_columns(features)
    labeled = features.dropna(subset=feature_columns + ["vol_spike_label"]).copy()
    if labeled["vol_spike_label"].nunique() < 2:
        raise ValueError("Market training requires both calm and stress labels.")

    fold_metrics = []
    last_train = last_test = None
    for train_df, test_df in walk_forward_splits(labeled, time_col="timestamp", n_splits=4, min_train=80):
        if train_df["vol_spike_label"].nunique() < 2 or test_df.empty:
            continue
        model = train_tree_model(train_df, feature_columns, target_col="vol_spike_label", seed=seed)
        scores = predict_scores(model.model, test_df, feature_columns)
        fold_metrics.append(evaluate_fraud_scores(test_df["vol_spike_label"].to_numpy(), scores))
        last_train, last_test = train_df, test_df

    if last_train is None or last_test is None:
        raise ValueError("Walk-forward splits produced no usable market folds.")

    tree = train_tree_model(last_train, feature_columns, target_col="vol_spike_label", seed=seed)
    logistic = train_logistic_baseline(last_train, feature_columns, target_col="vol_spike_label")
    tree_scores = predict_scores(tree.model, last_test, feature_columns)
    calibration = fit_probability_calibrator(last_test["vol_spike_label"].to_numpy(), tree_scores)
    calibrated = apply_calibrator(calibration.calibrator, tree_scores)
    anomaly = train_isolation_forest(last_train, last_test, feature_columns, seed=seed)
    holdout = evaluate_fraud_scores(last_test["vol_spike_label"].to_numpy(), calibrated)
    cost_opt = optimize_cost_threshold(
        last_test["vol_spike_label"].to_numpy(),
        calibrated,
        review_cost=8.0,
        fraud_loss=120.0,
    )

    all_scores = apply_calibrator(calibration.calibrator, predict_scores(tree.model, labeled, feature_columns))
    labeled["risk_score"] = all_scores
    labeled["liquidity_stress_score"] = labeled["liquidity_stress_label"].astype(float)
    labeled["abnormal_condition"] = labeled["abnormal_condition"].astype(int)
    latest = labeled.iloc[-1]
    snapshot, depth_meta = load_order_book_snapshot(symbol=symbol, allow_download=allow_download)
    microstructure = depth_to_microstructure(snapshot)
    scenarios = stress_scenarios(latest)

    tail = tail_event_summary(labeled.assign(score=all_scores), "score", "tail_loss_label")
    keep_cols = [
        col
        for col in [
            "timestamp",
            "symbol",
            "close",
            "realized_vol_24",
            "high_low_spread",
            "amihud_illiquidity",
            "vol_state",
            "liquidity_state",
            "vol_spike_label",
            "liquidity_stress_label",
            "tail_loss_label",
            "abnormal_condition",
            "risk_score",
            "data_origin",
        ]
        if col in labeled.columns
    ]
    predictions = labeled[keep_cols].copy()
    predictions["confidence"] = (2 * (predictions["risk_score"] - 0.5).abs()).clip(0.05, 0.99)
    predictions["risk_band"] = pd.cut(
        predictions["risk_score"], bins=[-0.01, 0.35, 0.65, 1.01], labels=["low", "medium", "high"]
    ).astype(str)

    model_path = out_dir / "market_risk_model.joblib"
    joblib.dump(
        {
            "model": tree.model,
            "calibrator": calibration.calibrator,
            "feature_columns": feature_columns,
            "threshold": float(cost_opt["threshold"]),
            "model_name": tree.name,
            "model_version": settings.model_version,
            "symbol": symbol,
        },
        model_path,
    )
    predictions.to_csv(out_dir / "market_predictions.csv", index=False)
    save_feature_reference(labeled, feature_columns, out_dir, filename="market_feature_reference.json")

    dashboard = {
        "symbol": symbol,
        "as_of": str(latest["timestamp"]),
        "close": float(latest["close"]),
        "volatility_state": int(latest["vol_state"]),
        "liquidity_state": int(latest["liquidity_state"]),
        "realized_vol_24": float(latest["realized_vol_24"]),
        "high_low_spread": float(latest["high_low_spread"]),
        "amihud_illiquidity": float(latest["amihud_illiquidity"]),
        "short_horizon_vol_spike_prob": float(latest["risk_score"]) if "risk_score" in latest else float(all_scores[-1]),
        "abnormal_condition": bool(latest["abnormal_condition"]),
        "microstructure": microstructure,
        "depth_provenance": depth_meta,
        "stress_scenarios": scenarios,
        "does_not_execute_trades": True,
    }
    (out_dir / "market_dashboard.json").write_text(json.dumps(dashboard, indent=2, default=json_default), encoding="utf-8")

    metrics = {
        "primary_model": tree.name,
        "model_version": settings.model_version,
        "walk_forward": rolling_origin_metrics(
            [{k: v for k, v in fold.items() if isinstance(v, (int, float))} for fold in fold_metrics]
        ),
        "holdout": holdout,
        "baseline": evaluate_fraud_scores(
            last_test["vol_spike_label"].to_numpy(), predict_scores(logistic.model, last_test, feature_columns)
        ),
        "anomaly": evaluate_fraud_scores(last_test["vol_spike_label"].to_numpy(), anomaly.anomaly_scores),
        "calibration_fit": {
            "method": calibration.method,
            "brier_before": calibration.brier_before,
            "brier_after": calibration.brier_after,
        },
        "cost_optimized": cost_opt,
        "tail_events": tail,
        "dataset": provenance,
        "feature_columns": feature_columns,
        "disclaimer": "Market outputs are risk diagnostics and scenario stress, not trading signals or PnL.",
    }
    metrics_path = out_dir / "market_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, default=json_default), encoding="utf-8")
    register_model(
        model_name=f"market_vol_spike_{tree.name}",
        model_version=settings.model_version,
        dataset_size=len(labeled),
        feature_list=feature_columns,
        metrics=holdout,
        threshold=float(cost_opt["threshold"]),
        known_limitations=[
            "Short-horizon vol-spike labels are constructed from subsequent realized volatility.",
            "Platform does not execute trades and does not claim PnL.",
            "Public crypto klines are not a substitute for licensed venue data.",
        ],
        domain="market_liquidity",
        data_origin=str(provenance.get("origin", "unknown")),
        artifact_dir=out_dir,
    )
    return {
        "status": "trained",
        "model_name": f"market_vol_spike_{tree.name}",
        "metrics": metrics,
        "artifact_paths": {
            "model": str(model_path),
            "predictions": str(out_dir / "market_predictions.csv"),
            "metrics": str(metrics_path),
            "dashboard": str(out_dir / "market_dashboard.json"),
        },
    }


def load_market_artifacts(artifact_dir: Path | None = None) -> dict[str, Any]:
    settings = ensure_runtime_dirs()
    out_dir = artifact_dir or settings.artifact_dir
    pred_path = out_dir / "market_predictions.csv"
    metrics_path = out_dir / "market_metrics.json"
    dash_path = out_dir / "market_dashboard.json"
    return {
        "predictions": pd.read_csv(pred_path) if pred_path.exists() else pd.DataFrame(),
        "metrics": json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {},
        "dashboard": json.loads(dash_path.read_text(encoding="utf-8")) if dash_path.exists() else {},
    }
