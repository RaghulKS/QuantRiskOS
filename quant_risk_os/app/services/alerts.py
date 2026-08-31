from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from app.config import ensure_runtime_dirs
from app.services.monitoring import load_registry


def build_ranked_alerts(limit: int = 50, artifact_dir: Path | None = None) -> list[dict[str, Any]]:
    settings = ensure_runtime_dirs()
    out_dir = artifact_dir or settings.artifact_dir
    registry = load_registry(out_dir)
    latest_version = settings.model_version
    if registry:
        latest_version = str(registry[-1].get("model_version", latest_version))

    alerts: list[dict[str, Any]] = []
    alerts.extend(_account_alerts(out_dir, latest_version, limit))
    alerts.extend(_transaction_alerts(out_dir, latest_version, max(10, limit // 3)))
    alerts.extend(_market_alerts(out_dir, latest_version, 15))
    alerts.sort(key=lambda item: item["risk_score"], reverse=True)
    payload = alerts[:limit]
    (out_dir / "alerts.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_alerts(artifact_dir: Path | None = None, limit: int = 50) -> list[dict[str, Any]]:
    settings = ensure_runtime_dirs()
    path = (artifact_dir or settings.artifact_dir) / "alerts.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))[:limit]
    return build_ranked_alerts(limit=limit, artifact_dir=artifact_dir)


def _read(out_dir: Path, name: str) -> pd.DataFrame:
    path = out_dir / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _account_alerts(out_dir: Path, version: str, limit: int) -> list[dict[str, Any]]:
    pred = _read(out_dir, "fraud_predictions.csv")
    if pred.empty or "account_id" not in pred:
        return []
    rows = pred.sort_values("risk_score", ascending=False).head(limit)
    alerts = []
    for row in rows.itertuples(index=False):
        alerts.append(
            {
                "alert_id": f"fraud-{row.account_id}",
                "domain": "transaction_fraud",
                "entity_id": str(row.account_id),
                "entity_type": "account",
                "risk_score": float(row.risk_score),
                "risk_band": str(getattr(row, "risk_band", "high")),
                "confidence": float(getattr(row, "confidence", 0.7)),
                "model_version": version,
                "data_origin": str(getattr(row, "data_origin", "synthetic")),
                "reason": str(getattr(row, "top_reason", "elevated account risk")),
                "evidence": {
                    "is_fraud_observed": bool(getattr(row, "is_fraud_observed", False)),
                    "graph_available": True,
                },
            }
        )
    return alerts


def _transaction_alerts(out_dir: Path, version: str, limit: int) -> list[dict[str, Any]]:
    pred = _read(out_dir, "transaction_fraud_predictions.csv")
    if pred.empty or "transaction_id" not in pred:
        return []
    rows = pred.sort_values("risk_score", ascending=False).head(limit)
    alerts = []
    for row in rows.itertuples(index=False):
        alerts.append(
            {
                "alert_id": f"ulb-{row.transaction_id}",
                "domain": "transaction_fraud",
                "entity_id": str(row.transaction_id),
                "entity_type": "transaction",
                "risk_score": float(row.risk_score),
                "risk_band": str(getattr(row, "risk_band", "high")),
                "confidence": float(getattr(row, "confidence", 0.6)),
                "model_version": version,
                "data_origin": str(getattr(row, "data_origin", "real_public")),
                "reason": str(getattr(row, "top_reason", "calibrated transaction score")),
                "evidence": {
                    "amount": float(getattr(row, "Amount", 0.0)),
                    "graph_available": False,
                },
            }
        )
    return alerts


def _market_alerts(out_dir: Path, version: str, limit: int) -> list[dict[str, Any]]:
    pred = _read(out_dir, "market_predictions.csv")
    if pred.empty or "risk_score" not in pred:
        return []
    rows = pred.sort_values("risk_score", ascending=False).head(limit)
    alerts = []
    for row in rows.itertuples(index=False):
        if float(row.risk_score) < 0.55 and int(getattr(row, "abnormal_condition", 0)) == 0:
            continue
        alerts.append(
            {
                "alert_id": f"mkt-{getattr(row, 'symbol', 'UNK')}-{row.timestamp}",
                "domain": "market_liquidity",
                "entity_id": f"{getattr(row, 'symbol', 'UNK')}@{row.timestamp}",
                "entity_type": "market_bar",
                "risk_score": float(row.risk_score),
                "risk_band": str(getattr(row, "risk_band", "medium")),
                "confidence": float(getattr(row, "confidence", 0.5)),
                "model_version": version,
                "data_origin": str(getattr(row, "data_origin", "real_public")),
                "reason": "elevated short-horizon volatility/liquidity stress probability",
                "evidence": {
                    "realized_vol_24": float(getattr(row, "realized_vol_24", 0.0)),
                    "high_low_spread": float(getattr(row, "high_low_spread", 0.0)),
                    "abnormal_condition": bool(getattr(row, "abnormal_condition", 0)),
                },
            }
        )
    return alerts
