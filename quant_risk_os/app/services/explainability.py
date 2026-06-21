from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from app.ml.tabular_models import feature_importance
from app.services.graph_builder import graph_evidence_for_account
from app.services.monitoring import json_default

try:
    import shap

    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False


def global_feature_attribution(
    model: Any,
    sample_df: pd.DataFrame,
    feature_columns: list[str],
    target: pd.Series | None,
    artifact_dir: Path,
) -> list[dict[str, float | str]]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if SHAP_AVAILABLE:
        values = _try_shap_importance(model, sample_df, feature_columns)
        if values:
            _save_importance(values, artifact_dir)
            return values

    values = _permutation_or_model_importance(model, sample_df, feature_columns, target)
    _save_importance(values, artifact_dir)
    return values


def reason_codes_for_account(feature_row: pd.Series) -> list[str]:
    reasons: list[str] = []
    if feature_row.get("velocity_1h", 0) >= 4:
        reasons.append(f"transaction velocity reached {feature_row['velocity_1h']:.1f} transfers in an hour")
    if feature_row.get("shared_device_count", 0) >= 3:
        reasons.append(f"shared device exposure linked {feature_row['shared_device_count']:.0f} accounts")
    if feature_row.get("distance_to_known_fraud", 5) <= 1:
        reasons.append("account is directly connected to a known fraud node")
    if feature_row.get("cycle_indicator", 0) >= 1:
        reasons.append("recent transfer graph contains circular flow evidence")
    if feature_row.get("amount_z_score", 0) >= 1.5:
        reasons.append(f"average amount is {feature_row['amount_z_score']:.1f} standard deviations above normal")
    if feature_row.get("merchant_risk_score", 0) >= 0.2:
        reasons.append("merchant exposure is concentrated in historically risky merchants")
    if feature_row.get("location_risk", 0) >= 0.2:
        reasons.append("transaction locations have elevated observed fraud rates")
    if not reasons:
        reasons.append("risk score is driven by a combination of moderate behavioral and graph signals")
    return reasons[:5]


def explain_account(
    account_id: str,
    features: pd.DataFrame,
    predictions: pd.DataFrame,
    transactions: pd.DataFrame,
    importance: list[dict[str, float | str]] | None = None,
) -> dict[str, Any]:
    feature_match = features.loc[features["account_id"] == account_id]
    if feature_match.empty:
        raise KeyError(f"Account {account_id} was not found in feature data.")
    row = feature_match.iloc[0]
    pred_match = predictions.loc[predictions["account_id"] == account_id]
    risk_score = float(pred_match["risk_score"].iloc[0]) if not pred_match.empty else 0.0
    evidence = graph_evidence_for_account(transactions, account_id)
    reasons = reason_codes_for_account(row)
    importance = importance or []
    top_features = []
    for item in importance[:5]:
        name = str(item["feature"])
        if name in row:
            top_features.append(
                {
                    "feature": name,
                    "importance": float(item.get("importance", 0.0)),
                    "value": float(row[name]),
                }
            )
    narrative = build_natural_language_explanation(account_id, risk_score, reasons, top_features, evidence)
    return {
        "account_id": account_id,
        "risk_score": risk_score,
        "reason_codes": reasons,
        "top_features": top_features,
        "graph_evidence": evidence,
        "narrative": narrative,
    }


def build_natural_language_explanation(
    account_id: str,
    risk_score: float,
    reasons: list[str],
    top_features: list[dict[str, Any]],
    graph_evidence: dict[str, Any],
) -> str:
    feature_names = ", ".join(str(item["feature"]) for item in top_features[:4]) or "the engineered risk features"
    reason_text = "; ".join(reasons[:4])
    suspicious_neighbors = graph_evidence.get("suspicious_neighbor_count", 0)
    return (
        f"Account {account_id} received a risk score of {risk_score:.3f}. "
        f"It was flagged because {reason_text}. "
        f"The graph evidence includes {suspicious_neighbors} suspicious neighboring accounts and "
        f"a component size of {graph_evidence.get('component_size', 0)}. "
        f"The top contributing computed features were {feature_names}."
    )


def generate_model_card(
    model_name: str,
    model_version: str,
    metrics: dict[str, Any],
    feature_columns: list[str],
    artifact_dir: Path,
    limitations: list[str],
) -> Path:
    lines = [
        f"# Model Card: {model_name} {model_version}",
        "",
        "## Intended Use",
        "Synthetic demonstration of financial fraud and suspicious-network risk ranking.",
        "",
        "## Features",
        ", ".join(feature_columns),
        "",
        "## Metrics",
    ]
    for key, value in metrics.items():
        if isinstance(value, (int, float, str)):
            lines.append(f"- {key}: {value}")
    lines.extend(["", "## Known Limitations"])
    lines.extend(f"- {item}" for item in limitations)
    path = artifact_dir / f"{model_name}_{model_version}_model_card.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def load_importance(artifact_dir: Path) -> list[dict[str, float | str]]:
    path = artifact_dir / "fraud_feature_importance.joblib"
    if not path.exists():
        return []
    return joblib.load(path)


def _try_shap_importance(
    model: Any, sample_df: pd.DataFrame, feature_columns: list[str]
) -> list[dict[str, float | str]]:
    if shap is None:
        return []
    try:
        sample = sample_df[feature_columns].sample(min(len(sample_df), 250), random_state=42)
        explainer = shap.Explainer(lambda x: model.predict_proba(pd.DataFrame(x, columns=feature_columns))[:, 1], sample)
        values = explainer(sample)
        mean_abs = np.abs(values.values).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]
        return [
            {"feature": feature_columns[i], "importance": float(mean_abs[i]), "method": "shap"}
            for i in order[:20]
        ]
    except Exception:
        return []


def _permutation_or_model_importance(
    model: Any,
    sample_df: pd.DataFrame,
    feature_columns: list[str],
    target: pd.Series | None,
) -> list[dict[str, float | str]]:
    if target is not None and len(set(target.astype(int))) > 1 and len(sample_df) > 20:
        try:
            result = permutation_importance(
                model,
                sample_df[feature_columns],
                target.astype(int),
                n_repeats=5,
                random_state=42,
                scoring="average_precision",
            )
            order = np.argsort(result.importances_mean)[::-1]
            return [
                {
                    "feature": feature_columns[i],
                    "importance": float(result.importances_mean[i]),
                    "method": "permutation",
                }
                for i in order[:20]
            ]
        except Exception:
            pass
    base = feature_importance(model, feature_columns)
    for item in base:
        item["method"] = "model_native"
    return base


def _save_importance(values: list[dict[str, Any]], artifact_dir: Path) -> None:
    joblib.dump(values, artifact_dir / "fraud_feature_importance.joblib")
    (artifact_dir / "fraud_feature_importance.json").write_text(
        __import__("json").dumps(values, indent=2, default=json_default), encoding="utf-8"
    )

