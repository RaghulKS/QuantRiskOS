from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.graph_builder import compute_graph_features


GRAPH_FEATURES = [
    "sender_degree",
    "receiver_degree",
    "weighted_sender_degree",
    "weighted_receiver_degree",
    "pagerank",
    "clustering_coefficient",
    "connected_component_size",
    "distance_to_known_fraud",
    "cycle_indicator",
]

FRAUD_FEATURE_COLUMNS = [
    "transaction_count",
    "active_days",
    "velocity_1h",
    "amount_sum",
    "amount_mean",
    "amount_std",
    "amount_max",
    "amount_z_score",
    "account_age_risk",
    "location_risk",
    "merchant_risk_score",
    "shared_device_count",
    *GRAPH_FEATURES,
]


def build_fraud_features(transactions: pd.DataFrame) -> pd.DataFrame:
    if transactions.empty:
        return pd.DataFrame(columns=["account_id", *FRAUD_FEATURE_COLUMNS, "target"])

    tx = transactions.copy()
    tx["timestamp"] = pd.to_datetime(tx["timestamp"])
    tx["is_fraud"] = tx["is_fraud"].astype(bool)
    tx["log_amount"] = np.log1p(tx["amount"].astype(float))
    global_amount_mean = float(tx["log_amount"].mean())
    global_amount_std = float(tx["log_amount"].std() or 1.0)

    account_stats = (
        tx.groupby("sender_account_id", observed=True)
        .agg(
            transaction_count=("transaction_id", "count"),
            amount_sum=("amount", "sum"),
            amount_mean=("amount", "mean"),
            amount_std=("amount", "std"),
            amount_max=("amount", "max"),
            first_transaction=("timestamp", "min"),
            last_transaction=("timestamp", "max"),
            min_account_age_days=("account_age_days", "min"),
            target=("is_fraud", "max"),
        )
        .reset_index()
        .rename(columns={"sender_account_id": "account_id"})
    )
    account_stats["amount_std"] = account_stats["amount_std"].fillna(0.0)
    account_stats["active_days"] = (
        account_stats["last_transaction"] - account_stats["first_transaction"]
    ).dt.total_seconds() / 86_400
    account_stats["active_days"] = account_stats["active_days"].clip(lower=1 / 24)
    account_stats["amount_z_score"] = (
        np.log1p(account_stats["amount_mean"]) - global_amount_mean
    ) / (global_amount_std + 1e-9)
    account_stats["account_age_risk"] = np.clip(1 - account_stats["min_account_age_days"] / 180, 0, 1)

    velocity = _max_hourly_velocity(tx)
    location_risk = _location_risk(tx)
    merchant_risk = _merchant_risk(tx)
    shared_device = _shared_device_count(tx)
    graph_features = compute_graph_features(tx)

    features = account_stats.merge(velocity, on="account_id", how="left")
    features = features.merge(location_risk, on="account_id", how="left")
    features = features.merge(merchant_risk, on="account_id", how="left")
    features = features.merge(shared_device, on="account_id", how="left")
    features = features.merge(graph_features, on="account_id", how="left")

    features["velocity_1h"] = features["velocity_1h"].fillna(0.0)
    features["location_risk"] = features["location_risk"].fillna(0.0)
    features["merchant_risk_score"] = features["merchant_risk_score"].fillna(0.0)
    features["shared_device_count"] = features["shared_device_count"].fillna(0.0)
    for col in GRAPH_FEATURES:
        default = 5.0 if col == "distance_to_known_fraud" else 0.0
        features[col] = features[col].fillna(default)

    features["target"] = features["target"].astype(int)
    keep = [
        "account_id",
        "first_transaction",
        "last_transaction",
        *FRAUD_FEATURE_COLUMNS,
        "target",
    ]
    return features[keep].replace([np.inf, -np.inf], 0.0).fillna(0.0)


def build_lob_features(lob_events: pd.DataFrame) -> pd.DataFrame:
    if lob_events.empty:
        return pd.DataFrame()
    df = lob_events.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    bid_size_cols = [f"bid_size_{i}" for i in range(1, 11)]
    ask_size_cols = [f"ask_size_{i}" for i in range(1, 11)]
    df["spread"] = df["ask_price_1"] - df["bid_price_1"]
    df["mid_price"] = (df["ask_price_1"] + df["bid_price_1"]) / 2
    df["order_imbalance"] = (df["bid_size_1"] - df["ask_size_1"]) / (
        df["bid_size_1"] + df["ask_size_1"] + 1e-9
    )
    bid_depth = df[bid_size_cols].sum(axis=1)
    ask_depth = df[ask_size_cols].sum(axis=1)
    df["depth_imbalance"] = (bid_depth - ask_depth) / (bid_depth + ask_depth + 1e-9)
    df["microprice"] = (
        df["ask_price_1"] * df["bid_size_1"] + df["bid_price_1"] * df["ask_size_1"]
    ) / (df["bid_size_1"] + df["ask_size_1"] + 1e-9)

    returns = df["mid_price"].pct_change().fillna(0.0)
    df["rolling_volatility"] = returns.rolling(50, min_periods=5).std().fillna(0.0)
    df["rolling_volume"] = (bid_depth + ask_depth).rolling(20, min_periods=5).mean().fillna(
        (bid_depth + ask_depth).mean()
    )
    for horizon in [1, 5, 10, 20]:
        df[f"return_{horizon}"] = df["mid_price"].pct_change(horizon).fillna(0.0)
        future_return = df["mid_price"].shift(-horizon).sub(df["mid_price"]).div(df["mid_price"]).fillna(0.0)
        df[f"future_return_{horizon}"] = future_return

    if "next_move_label" not in df:
        future_return = df["future_return_20"]
        df["next_move_label"] = np.select(
            [future_return < -0.00035, future_return > 0.00035],
            ["down", "up"],
            default="flat",
        )
    if "liquidity_shock_label" not in df:
        df["liquidity_shock_label"] = (
            (df["spread"] >= df["spread"].quantile(0.97))
            | (df["depth_imbalance"].abs() >= df["depth_imbalance"].abs().quantile(0.97))
        ).astype(int)
    return df.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def lob_feature_columns() -> list[str]:
    base = [
        "spread",
        "mid_price",
        "order_imbalance",
        "depth_imbalance",
        "microprice",
        "rolling_volatility",
        "rolling_volume",
        "return_1",
        "return_5",
        "return_10",
        "return_20",
    ]
    for level in range(1, 11):
        base.extend([f"bid_size_{level}", f"ask_size_{level}"])
    return base


def _max_hourly_velocity(tx: pd.DataFrame) -> pd.DataFrame:
    hourly = (
        tx.set_index("timestamp")
        .groupby("sender_account_id", observed=True)
        .resample("1h")["transaction_id"]
        .count()
        .rename("hourly_count")
        .reset_index()
    )
    return (
        hourly.groupby("sender_account_id", observed=True)["hourly_count"]
        .max()
        .reset_index()
        .rename(columns={"sender_account_id": "account_id", "hourly_count": "velocity_1h"})
    )


def _location_risk(tx: pd.DataFrame) -> pd.DataFrame:
    location_rates = tx.groupby("location", observed=True)["is_fraud"].mean().rename("location_rate")
    tmp = tx.join(location_rates, on="location")
    return (
        tmp.groupby("sender_account_id", observed=True)["location_rate"]
        .mean()
        .reset_index()
        .rename(columns={"sender_account_id": "account_id", "location_rate": "location_risk"})
    )


def _merchant_risk(tx: pd.DataFrame) -> pd.DataFrame:
    merchant_rates = tx.groupby("merchant_id", observed=True)["is_fraud"].mean().rename("merchant_rate")
    tmp = tx.join(merchant_rates, on="merchant_id")
    return (
        tmp.groupby("sender_account_id", observed=True)["merchant_rate"]
        .mean()
        .reset_index()
        .rename(columns={"sender_account_id": "account_id", "merchant_rate": "merchant_risk_score"})
    )


def _shared_device_count(tx: pd.DataFrame) -> pd.DataFrame:
    device_account_counts = (
        tx.groupby("device_id", observed=True)["sender_account_id"].nunique().rename("device_account_count")
    )
    tmp = tx.join(device_account_counts, on="device_id")
    fraud_devices = set(tx.loc[tx["is_fraud"], "device_id"])
    tmp["fraud_shared_device"] = tx["device_id"].isin(fraud_devices).astype(int)
    tmp["shared_device_count"] = tmp["device_account_count"] * tmp["fraud_shared_device"]
    return (
        tmp.groupby("sender_account_id", observed=True)["shared_device_count"]
        .max()
        .reset_index()
        .rename(columns={"sender_account_id": "account_id"})
    )

