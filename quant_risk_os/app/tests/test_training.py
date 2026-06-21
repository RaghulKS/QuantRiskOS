from __future__ import annotations

from app.services.data_generator import SyntheticDataConfig, generate_synthetic_datasets
from app.services.model_training import train_fraud_pipeline, train_lob_pipeline


def test_training_pipelines_create_metrics(tmp_path) -> None:
    data = generate_synthetic_datasets(
        SyntheticDataConfig(
            n_transactions=1_800,
            n_customers=180,
            n_accounts=280,
            n_merchants=70,
            n_devices=220,
            n_lob_events=900,
            seed=444,
        )
    )
    fraud = train_fraud_pipeline(data["transactions"], artifact_dir=tmp_path)
    assert fraud["status"] == "trained"
    assert "advanced_model" in fraud["metrics"]
    assert (tmp_path / "fraud_predictions.csv").exists()

    lob = train_lob_pipeline(data["limit_order_book_events"], artifact_dir=tmp_path)
    assert lob["status"] == "trained"
    assert "backtest" in lob["metrics"]

