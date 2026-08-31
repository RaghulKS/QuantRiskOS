from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.config import ensure_runtime_dirs

try:
    import mlflow

    MLFLOW_AVAILABLE = True
except Exception:
    mlflow = None
    MLFLOW_AVAILABLE = False


def json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def load_registry(artifact_dir: Path | None = None) -> list[dict[str, Any]]:
    settings = ensure_runtime_dirs()
    path = (artifact_dir or settings.artifact_dir) / "model_registry.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def register_model(
    model_name: str,
    model_version: str,
    dataset_size: int,
    feature_list: list[str],
    metrics: dict[str, Any],
    threshold: float | None,
    known_limitations: list[str],
    approval_status: str = "pending_model_risk_review",
    artifact_dir: Path | None = None,
    domain: str = "unspecified",
    data_origin: str = "unknown",
) -> dict[str, Any]:
    settings = ensure_runtime_dirs()
    out_dir = artifact_dir or settings.artifact_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = load_registry(out_dir)
    record = {
        "model_name": model_name,
        "model_version": model_version,
        "domain": domain,
        "data_origin": data_origin,
        "training_date": datetime.now(UTC).isoformat(),
        "dataset_size": int(dataset_size),
        "feature_list": feature_list,
        "metrics": metrics,
        "threshold": threshold,
        "known_limitations": known_limitations,
        "drift_status": "not_checked",
        "approval_status": approval_status,
        "registry_backend": "mlflow" if MLFLOW_AVAILABLE else "local_json",
    }
    registry = [item for item in registry if not (item["model_name"] == model_name and item["model_version"] == model_version)]
    registry.append(record)
    (out_dir / "model_registry.json").write_text(
        json.dumps(registry, indent=2, default=json_default), encoding="utf-8"
    )
    _try_log_mlflow(record)
    return record


def save_feature_reference(
    features: pd.DataFrame,
    feature_columns: list[str],
    artifact_dir: Path,
    filename: str = "fraud_feature_reference.json",
) -> Path:
    numeric = features[feature_columns]
    quantiles = numeric.quantile([0.1, 0.5, 0.9], numeric_only=True).to_dict()
    reference = {
        "created_at": datetime.now(UTC).isoformat(),
        "feature_columns": feature_columns,
        "means": numeric.mean(numeric_only=True).to_dict(),
        "stds": numeric.std(numeric_only=True).replace(0, 1).to_dict(),
        "missing_rates": numeric.isna().mean().to_dict(),
        "quantiles": quantiles,
    }
    path = artifact_dir / filename
    path.write_text(json.dumps(reference, indent=2, default=json_default), encoding="utf-8")
    return path


def run_drift_checks(
    current_features: pd.DataFrame | None = None,
    artifact_dir: Path | None = None,
    score_column: str = "risk_score",
) -> dict[str, Any]:
    settings = ensure_runtime_dirs()
    out_dir = artifact_dir or settings.artifact_dir
    reference_path = out_dir / "fraud_feature_reference.json"
    prediction_path = out_dir / "fraud_predictions.csv"
    if current_features is None and prediction_path.exists():
        current_features = pd.read_csv(prediction_path)
    if current_features is None or current_features.empty:
        return {"status": "no_current_data", "checks": {}}
    if not reference_path.exists():
        return {"status": "no_reference", "checks": {"rows": len(current_features)}}

    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    feature_columns = [col for col in reference["feature_columns"] if col in current_features.columns]
    mean_shift = {}
    missing_shift = {}
    alerts = []
    for col in feature_columns:
        ref_mean = float(reference["means"].get(col, 0.0))
        ref_std = max(float(reference["stds"].get(col, 1.0)), 1e-6)
        cur_mean = float(current_features[col].mean())
        z_shift = abs(cur_mean - ref_mean) / ref_std
        mean_shift[col] = z_shift
        if z_shift > 3.0:
            alerts.append(f"{col} mean shifted by {z_shift:.2f} reference standard deviations")

        ref_missing = float(reference["missing_rates"].get(col, 0.0))
        cur_missing = float(current_features[col].isna().mean())
        missing_shift[col] = cur_missing - ref_missing
        if cur_missing - ref_missing > 0.05:
            alerts.append(f"{col} missing rate increased by {(cur_missing - ref_missing):.1%}")

    score_shift = {}
    if score_column in current_features:
        scores = current_features[score_column].astype(float)
        score_shift = {
            "mean_score": float(scores.mean()),
            "p95_score": float(scores.quantile(0.95)),
            "alert_volume_65pct": int((scores >= 0.65).sum()),
        }
        if score_shift["p95_score"] > 0.9:
            alerts.append("Prediction score distribution has a very high p95.")

    psi_by_feature = {}
    for col in feature_columns:
        psi = population_stability_index(
            current_features[col].astype(float).to_numpy(),
            expected_mean=float(reference["means"].get(col, 0.0)),
            expected_std=max(float(reference["stds"].get(col, 1.0)), 1e-6),
        )
        psi_by_feature[col] = psi
        if psi > 0.25:
            alerts.append(f"{col} PSI {psi:.2f} exceeds 0.25 (material shift)")

    status = "alert" if alerts else "stable"
    return {
        "status": status,
        "checks": {
            "rows": int(len(current_features)),
            "mean_shift_z": mean_shift,
            "missing_value_shift": missing_shift,
            "psi": psi_by_feature,
            "prediction_score_distribution": score_shift,
            "alerts": alerts,
            "model_version": get_model_version(out_dir),
        },
    }


def population_stability_index(
    current: np.ndarray,
    expected_mean: float,
    expected_std: float,
    bins: int = 10,
) -> float:
    """Approximate PSI against a Gaussian reference fitted at training time."""
    current = np.asarray(current, dtype=float)
    current = current[np.isfinite(current)]
    if current.size < 10:
        return 0.0
    edges = expected_mean + expected_std * np.linspace(-3, 3, bins + 1)
    expected = np.diff(np.clip(_norm_cdf((edges - expected_mean) / expected_std), 0, 1))
    expected = np.clip(expected, 1e-4, None)
    expected = expected / expected.sum()
    actual_counts, _ = np.histogram(current, bins=edges)
    actual = actual_counts.astype(float) + 1e-4
    actual = actual / actual.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(np.sqrt(2 / np.pi) * np.asarray(x, dtype=float)))


def get_model_version(artifact_dir: Path) -> str:
    registry = load_registry(artifact_dir)
    if not registry:
        return "unregistered"
    return str(registry[-1].get("model_version", "unregistered"))


def _try_log_mlflow(record: dict[str, Any]) -> None:
    if not MLFLOW_AVAILABLE or mlflow is None:
        return
    try:
        mlflow.set_experiment("QuantRiskOS")
        with mlflow.start_run(run_name=f"{record['model_name']}_{record['model_version']}"):
            mlflow.log_params(
                {
                    "model_name": record["model_name"],
                    "model_version": record["model_version"],
                    "dataset_size": record["dataset_size"],
                    "approval_status": record["approval_status"],
                }
            )
            for key, value in record["metrics"].items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(key, value)
    except Exception:
        return

