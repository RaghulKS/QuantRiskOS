from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.config import get_settings
from app.database import read_table
from app.schemas import AccountRiskDetail, DriftResponse, RiskAccount
from app.services.feature_engineering import FRAUD_FEATURE_COLUMNS, build_fraud_features
from app.services.graph_builder import graph_evidence_for_account
from app.services.model_training import load_fraud_artifacts
from app.services.monitoring import load_registry, run_drift_checks

router = APIRouter(tags=["risk"])


@router.get("/risk/accounts", response_model=list[RiskAccount])
def top_risk_accounts(limit: int = Query(default=25, ge=1, le=250)) -> list[RiskAccount]:
    predictions, _ = _predictions_and_features()
    if predictions.empty:
        return []
    rows = predictions.sort_values("risk_score", ascending=False).head(limit)
    return [
        RiskAccount(
            account_id=str(row.account_id),
            risk_score=float(row.risk_score),
            risk_band=str(row.risk_band),
            is_fraud_observed=bool(row.is_fraud_observed) if "is_fraud_observed" in rows else None,
            top_reason=str(row.top_reason) if "top_reason" in rows else None,
        )
        for row in rows.itertuples(index=False)
    ]


@router.get("/risk/account/{account_id}", response_model=AccountRiskDetail)
def account_risk(account_id: str) -> AccountRiskDetail:
    predictions, features = _predictions_and_features()
    if predictions.empty or features.empty:
        raise HTTPException(status_code=404, detail="No risk data available. Train or seed data first.")
    pred = predictions.loc[predictions["account_id"] == account_id]
    feat = features.loc[features["account_id"] == account_id]
    if pred.empty or feat.empty:
        raise HTTPException(status_code=404, detail=f"Account {account_id} not found.")
    transactions = read_table("transactions")
    settings = get_settings()
    row = feat.iloc[0]
    return AccountRiskDetail(
        account_id=account_id,
        risk_score=float(pred["risk_score"].iloc[0]),
        threshold=settings.risk_threshold,
        risk_band=str(pred["risk_band"].iloc[0]),
        features={col: float(row[col]) for col in FRAUD_FEATURE_COLUMNS if col in row},
        graph_evidence=graph_evidence_for_account(transactions, account_id),
    )


@router.get("/metrics/models")
def model_metrics() -> dict[str, Any]:
    artifacts = load_fraud_artifacts()
    registry = load_registry()
    metrics = {"registry": registry, "fraud": artifacts["metrics"]}
    settings = get_settings()
    lob_metrics_path = settings.artifact_dir / "lob_metrics.json"
    if lob_metrics_path.exists():
        import json

        metrics["lob"] = json.loads(lob_metrics_path.read_text(encoding="utf-8"))
    return metrics


@router.get("/monitoring/drift", response_model=DriftResponse)
def monitoring_drift() -> DriftResponse:
    predictions, _ = _predictions_and_features()
    result = run_drift_checks(predictions if not predictions.empty else None)
    return DriftResponse(status=result["status"], checks=result["checks"])


def _predictions_and_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    artifacts = load_fraud_artifacts()
    predictions = artifacts["predictions"]
    features = artifacts["features"]
    if not predictions.empty and not features.empty:
        return predictions, features

    transactions = read_table("transactions")
    if transactions.empty:
        return pd.DataFrame(), pd.DataFrame()

    features = build_fraud_features(transactions)
    score = _heuristic_risk_score(features)
    predictions = features[["account_id", "target", *[col for col in FRAUD_FEATURE_COLUMNS if col in features]]].copy()
    predictions["risk_score"] = score
    predictions["risk_band"] = pd.cut(
        predictions["risk_score"], bins=[-0.01, 0.35, 0.65, 1.01], labels=["low", "medium", "high"]
    ).astype(str)
    predictions["is_fraud_observed"] = predictions["target"].astype(bool)
    predictions["top_reason"] = "heuristic score before model training"
    return predictions, features


def _heuristic_risk_score(features: pd.DataFrame) -> np.ndarray:
    columns = [
        "velocity_1h",
        "amount_z_score",
        "account_age_risk",
        "location_risk",
        "merchant_risk_score",
        "shared_device_count",
        "pagerank",
        "cycle_indicator",
    ]
    values = features[[col for col in columns if col in features]].astype(float).copy()
    if values.empty:
        return np.zeros(len(features))
    normalized = (values - values.min()) / (values.max() - values.min() + 1e-9)
    return normalized.mean(axis=1).clip(0, 1).to_numpy()

