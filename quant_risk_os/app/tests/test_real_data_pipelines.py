from __future__ import annotations

from app.data.catalog import list_catalog
from app.data.fraud_ulb import load_credit_card_fraud, transaction_feature_columns
from app.data.market_public import load_market_bars
from app.ml.market_risk import engineer_market_features
from app.services.fraud_transaction_pipeline import train_transaction_fraud_pipeline
from app.services.market_pipeline import train_market_pipeline


def test_catalog_labels_real_and_synthetic() -> None:
    records = {item["dataset_id"]: item for item in list_catalog()}
    assert records["ulb_credit_card_fraud"]["origin"] == "real_public"
    assert records["synthetic_account_network"]["origin"] == "synthetic"
    assert records["ulb_credit_card_fraud"]["graph_supported"] is False
    assert records["synthetic_account_network"]["graph_supported"] is True


def test_transaction_fraud_pipeline_on_schema_dataset(tmp_path) -> None:
    frame, meta = load_credit_card_fraud(n_rows=1200, allow_download=False, seed=3)
    assert set(transaction_feature_columns()) <= set(
        ["V1"] + transaction_feature_columns()
    )
    assert "Class" in frame.columns
    result = train_transaction_fraud_pipeline(
        transactions=frame, provenance=meta, artifact_dir=tmp_path, allow_download=False
    )
    assert result["status"] == "trained"
    assert "advanced_model" in result["metrics"]
    assert result["metrics"]["graph_supported"] is False
    assert (tmp_path / "transaction_fraud_predictions.csv").exists()
    assert "calibration_fit" in result["metrics"]["advanced_model"]
    assert "cost_optimized" in result["metrics"]["advanced_model"]


def test_market_pipeline_walk_forward(tmp_path) -> None:
    bars, meta = load_market_bars(symbol="BTCUSDT", limit=260, allow_download=False)
    features = engineer_market_features(bars)
    assert "realized_vol_24" in features.columns
    assert "vol_spike_label" in features.columns
    result = train_market_pipeline(
        bars=bars, provenance=meta, artifact_dir=tmp_path, allow_download=False
    )
    assert result["status"] == "trained"
    assert "walk_forward" in result["metrics"]
    assert "tail_events" in result["metrics"]
    assert result["metrics"]["disclaimer"]
    assert (tmp_path / "market_dashboard.json").exists()
