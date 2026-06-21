from __future__ import annotations

from app.services.data_generator import SyntheticDataConfig, generate_synthetic_datasets


def test_generate_synthetic_datasets_contains_required_tables() -> None:
    data = generate_synthetic_datasets(
        SyntheticDataConfig(
            n_transactions=1_200,
            n_customers=150,
            n_accounts=240,
            n_merchants=60,
            n_devices=180,
            n_lob_events=700,
            seed=123,
        )
    )
    assert set(data) >= {
        "customers",
        "accounts",
        "merchants",
        "devices",
        "transactions",
        "limit_order_book_events",
        "fraud_labels",
        "case_outcomes",
    }
    assert len(data["transactions"]) == 1_200
    assert data["transactions"]["is_fraud"].sum() > 0
    assert {"down", "flat", "up"} & set(data["limit_order_book_events"]["next_move_label"])

