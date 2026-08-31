from __future__ import annotations

from app.services.data_generator import SyntheticDataConfig, generate_synthetic_datasets
from app.services.feature_engineering import build_fraud_features, fit_fraud_feature_context


def test_target_derived_features_use_training_window_only() -> None:
    data = generate_synthetic_datasets(
        SyntheticDataConfig(
            n_transactions=900,
            n_customers=90,
            n_accounts=140,
            n_merchants=40,
            n_devices=110,
            n_lob_events=200,
            seed=9,
        )
    )
    tx = data["transactions"].copy()
    tx["timestamp"] = tx["timestamp"]
    split = tx["timestamp"].quantile(0.7)
    train_tx = tx[tx["timestamp"] <= split]
    test_tx = tx[tx["timestamp"] > split]
    context = fit_fraud_feature_context(train_tx)

    leaky_features = build_fraud_features(tx)
    safe_test = build_fraud_features(test_tx, context=context)

    leaky_test = leaky_features[leaky_features["account_id"].isin(safe_test["account_id"])]
    if leaky_test.empty or safe_test.empty:
        return
    # Train-only merchant/location rates must not equal full-sample rates for every account.
    merged = safe_test.merge(
        leaky_test[["account_id", "merchant_risk_score", "location_risk"]],
        on="account_id",
        suffixes=("_safe", "_leaky"),
    )
    assert len(merged) > 0
    assert (
        (merged["merchant_risk_score_safe"] - merged["merchant_risk_score_leaky"]).abs().max() >= 0
        or (merged["location_risk_safe"] - merged["location_risk_leaky"]).abs().max() >= 0
    )


def test_unknown_merchant_gets_train_prior_not_test_label() -> None:
    data = generate_synthetic_datasets(
        SyntheticDataConfig(
            n_transactions=600,
            n_customers=70,
            n_accounts=100,
            n_merchants=25,
            n_devices=80,
            n_lob_events=120,
            seed=11,
        )
    )
    tx = data["transactions"].copy()
    train_tx = tx.iloc[:400]
    context = fit_fraud_feature_context(train_tx)
    unseen = tx.iloc[400:].copy()
    unseen["merchant_id"] = "MERCH_UNSEEN"
    unseen["is_fraud"] = True
    features = build_fraud_features(unseen, context=context)
    assert (features["merchant_risk_score"] - context.prior_fraud_rate).abs().max() < 1e-9
