from __future__ import annotations

from app.services.data_generator import SyntheticDataConfig, generate_synthetic_datasets
from app.services.feature_engineering import build_fraud_features, build_lob_features


def test_fraud_features_include_graph_and_behavioral_columns() -> None:
    data = generate_synthetic_datasets(
        SyntheticDataConfig(
            n_transactions=1_000,
            n_customers=120,
            n_accounts=220,
            n_merchants=50,
            n_devices=160,
            n_lob_events=500,
            seed=222,
        )
    )
    features = build_fraud_features(data["transactions"])
    assert "velocity_1h" in features.columns
    assert "pagerank" in features.columns
    assert "shared_device_count" in features.columns
    assert features["target"].isin([0, 1]).all()


def test_lob_features_include_microstructure_columns() -> None:
    data = generate_synthetic_datasets(
        SyntheticDataConfig(
            n_transactions=500,
            n_customers=80,
            n_accounts=120,
            n_merchants=30,
            n_devices=100,
            n_lob_events=600,
            seed=333,
        )
    )
    features = build_lob_features(data["limit_order_book_events"])
    assert "microprice" in features.columns
    assert "rolling_volatility" in features.columns
    assert "future_return_20" in features.columns
    assert features["next_move_label"].notna().all()

