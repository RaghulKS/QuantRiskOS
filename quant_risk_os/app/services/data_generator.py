from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.services.lob_simulator import simulate_limit_order_book


@dataclass(frozen=True)
class SyntheticDataConfig:
    n_transactions: int = 50_000
    n_customers: int = 5_000
    n_accounts: int = 7_500
    n_merchants: int = 700
    n_devices: int = 4_000
    n_lob_events: int = 20_000
    seed: int = 42


RISKY_LOCATIONS = ["KYIV", "LAGOS", "PANAMA_CITY", "DUBAI_FREEZONE", "OFFSHORE_HUB"]
NORMAL_LOCATIONS = ["NYC", "LONDON", "TORONTO", "SINGAPORE", "FRANKFURT", "CHICAGO", "TOKYO"]
MERCHANT_CATEGORIES = [
    "grocery",
    "electronics",
    "crypto_exchange",
    "luxury_goods",
    "travel",
    "marketplace",
    "gaming",
    "money_services",
    "shell_vendor",
]


def _ids(prefix: str, n: int) -> np.ndarray:
    return np.array([f"{prefix}{i:06d}" for i in range(1, n + 1)])


def _choice(rng: np.random.Generator, values: list[str] | np.ndarray, n: int, p=None) -> np.ndarray:
    return rng.choice(np.asarray(values), size=n, replace=True, p=p)


def generate_synthetic_datasets(config: SyntheticDataConfig | None = None) -> dict[str, pd.DataFrame]:
    cfg = config or SyntheticDataConfig()
    rng = np.random.default_rng(cfg.seed)

    customer_ids = _ids("C", cfg.n_customers)
    account_ids = _ids("A", cfg.n_accounts)
    merchant_ids = _ids("M", cfg.n_merchants)
    device_ids = _ids("D", cfg.n_devices)

    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "created_at": pd.Timestamp("2023-01-01")
            + pd.to_timedelta(rng.integers(0, 700, cfg.n_customers), unit="D"),
            "segment": _choice(rng, ["retail", "small_business", "wealth", "corporate"], cfg.n_customers),
            "home_location": _choice(rng, NORMAL_LOCATIONS, cfg.n_customers),
            "risk_tier": _choice(rng, ["low", "medium", "high"], cfg.n_customers, p=[0.72, 0.22, 0.06]),
        }
    )

    account_opened = pd.Timestamp("2023-01-01") + pd.to_timedelta(
        rng.integers(0, 850, cfg.n_accounts), unit="D"
    )
    accounts = pd.DataFrame(
        {
            "account_id": account_ids,
            "customer_id": _choice(rng, customer_ids, cfg.n_accounts),
            "opened_at": account_opened,
            "account_type": _choice(
                rng, ["checking", "savings", "brokerage", "merchant_settlement"], cfg.n_accounts
            ),
            "status": _choice(rng, ["active", "active", "active", "review"], cfg.n_accounts),
            "base_risk_score": np.clip(rng.beta(1.4, 8.0, cfg.n_accounts), 0.0, 1.0),
        }
    )

    merchant_risk = rng.beta(1.3, 8.0, cfg.n_merchants)
    high_risk_merchants = rng.choice(
        cfg.n_merchants, size=min(cfg.n_merchants, max(1, cfg.n_merchants // 18)), replace=False
    )
    merchant_risk[high_risk_merchants] = np.clip(
        merchant_risk[high_risk_merchants] + rng.uniform(0.35, 0.65, len(high_risk_merchants)),
        0,
        1,
    )
    merchants = pd.DataFrame(
        {
            "merchant_id": merchant_ids,
            "category": _choice(rng, MERCHANT_CATEGORIES, cfg.n_merchants),
            "location": _choice(
                rng, NORMAL_LOCATIONS + RISKY_LOCATIONS, cfg.n_merchants, p=[0.12] * 7 + [0.032] * 5
            ),
            "base_risk": merchant_risk,
        }
    )

    devices = pd.DataFrame(
        {
            "device_id": device_ids,
            "device_type": _choice(rng, ["ios", "android", "desktop", "api_key", "pos"], cfg.n_devices),
            "first_seen_at": pd.Timestamp("2023-01-01")
            + pd.to_timedelta(rng.integers(0, 900, cfg.n_devices), unit="D"),
            "risk_score": np.clip(rng.beta(1.2, 10.0, cfg.n_devices), 0.0, 1.0),
        }
    )

    ring_accounts = rng.choice(account_ids, size=min(cfg.n_accounts, max(6, cfg.n_accounts // 45)), replace=False)
    mule_accounts = rng.choice(account_ids, size=min(cfg.n_accounts, max(6, cfg.n_accounts // 35)), replace=False)
    burst_accounts = rng.choice(account_ids, size=min(cfg.n_accounts, max(6, cfg.n_accounts // 50)), replace=False)
    laundering_merchants = merchants.nlargest(min(cfg.n_merchants, max(3, cfg.n_merchants // 25)), "base_risk")[
        "merchant_id"
    ].to_numpy()
    shared_ring_devices = rng.choice(
        device_ids, size=min(cfg.n_devices, max(3, cfg.n_devices // 80)), replace=False
    )

    timestamps = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        np.sort(rng.integers(0, 90 * 24 * 3600, cfg.n_transactions)), unit="s"
    )
    sender = _choice(rng, account_ids, cfg.n_transactions)
    receiver = _choice(rng, account_ids, cfg.n_transactions)
    same = sender == receiver
    receiver[same] = _choice(rng, account_ids, int(same.sum()))
    merchant = _choice(rng, merchant_ids, cfg.n_transactions)
    device = _choice(rng, device_ids, cfg.n_transactions)

    ring_mask = rng.random(cfg.n_transactions) < 0.045
    sender[ring_mask] = _choice(rng, ring_accounts, int(ring_mask.sum()))
    receiver[ring_mask] = _choice(rng, mule_accounts, int(ring_mask.sum()))
    device[ring_mask] = _choice(rng, shared_ring_devices, int(ring_mask.sum()))

    laundering_mask = rng.random(cfg.n_transactions) < 0.035
    merchant[laundering_mask] = _choice(rng, laundering_merchants, int(laundering_mask.sum()))

    burst_mask = rng.random(cfg.n_transactions) < 0.025
    sender[burst_mask] = _choice(rng, burst_accounts, int(burst_mask.sum()))

    amount = rng.lognormal(mean=4.2, sigma=1.15, size=cfg.n_transactions).round(2)
    amount[ring_mask] *= rng.uniform(2.0, 8.0, int(ring_mask.sum()))
    amount[laundering_mask] *= rng.uniform(4.0, 14.0, int(laundering_mask.sum()))
    amount[burst_mask] *= rng.uniform(0.4, 2.5, int(burst_mask.sum()))

    locations = _choice(rng, NORMAL_LOCATIONS + RISKY_LOCATIONS, cfg.n_transactions, p=[0.125] * 7 + [0.025] * 5)
    risky_location_mask = rng.random(cfg.n_transactions) < 0.035
    locations[risky_location_mask] = _choice(rng, RISKY_LOCATIONS, int(risky_location_mask.sum()))

    channel = _choice(
        rng,
        ["card_present", "card_not_present", "wire", "ach", "crypto_rail", "api"],
        cfg.n_transactions,
        p=[0.30, 0.24, 0.14, 0.18, 0.05, 0.09],
    )
    opened_map = dict(zip(accounts["account_id"], accounts["opened_at"], strict=False))
    account_age_days = np.array(
        [max(0, int((ts - opened_map.get(acc, ts)).days)) for ts, acc in zip(timestamps, sender, strict=False)]
    )

    merchant_risk_map = dict(zip(merchants["merchant_id"], merchants["base_risk"], strict=False))
    device_risk_map = dict(zip(devices["device_id"], devices["risk_score"], strict=False))
    account_base_risk = dict(zip(accounts["account_id"], accounts["base_risk_score"], strict=False))

    amount_z = (np.log1p(amount) - np.log1p(amount).mean()) / (np.log1p(amount).std() + 1e-9)
    raw_risk = (
        0.006
        + np.array([account_base_risk.get(a, 0.1) for a in sender]) * 0.06
        + np.array([merchant_risk_map.get(m, 0.1) for m in merchant]) * 0.18
        + np.array([device_risk_map.get(d, 0.1) for d in device]) * 0.12
        + np.isin(sender, ring_accounts) * 0.28
        + np.isin(sender, burst_accounts) * 0.14
        + np.isin(merchant, laundering_merchants) * 0.22
        + np.isin(device, shared_ring_devices) * 0.18
        + np.isin(locations, RISKY_LOCATIONS) * 0.13
        + (channel == "crypto_rail") * 0.12
        + (account_age_days < 30) * 0.12
        + (amount_z > 2.0) * 0.18
    )
    fraud_probability = np.clip(raw_risk, 0.002, 0.92)
    is_fraud = rng.random(cfg.n_transactions) < fraud_probability

    pattern = np.full(cfg.n_transactions, "legitimate", dtype=object)
    pattern[np.isin(sender, ring_accounts) & is_fraud] = "shared_device_fraud_ring"
    pattern[np.isin(merchant, laundering_merchants) & is_fraud] = "merchant_laundering_cluster"
    pattern[(account_age_days < 30) & is_fraud] = "new_account_burst"
    pattern[(amount_z > 2.4) & is_fraud] = "abnormal_amount"
    pattern[np.isin(locations, RISKY_LOCATIONS) & is_fraud] = "risky_location"
    pattern[np.isin(sender, burst_accounts) & is_fraud] = "high_velocity_account"

    transactions = pd.DataFrame(
        {
            "transaction_id": np.array([f"T{i:09d}" for i in range(1, cfg.n_transactions + 1)]),
            "timestamp": timestamps,
            "sender_account_id": sender,
            "receiver_account_id": receiver,
            "merchant_id": merchant,
            "device_id": device,
            "amount": amount,
            "currency": "USD",
            "location": locations,
            "channel": channel,
            "account_age_days": account_age_days,
            "is_fraud": is_fraud.astype(bool),
            "pattern": pattern,
        }
    )

    transactions = _inject_circular_chains(transactions, ring_accounts, rng)
    labels = pd.DataFrame(
        {
            "label_id": [f"L{i:09d}" for i in range(1, len(transactions) + 1)],
            "transaction_id": transactions["transaction_id"],
            "account_id": transactions["sender_account_id"],
            "is_fraud": transactions["is_fraud"].astype(bool),
            "pattern": transactions["pattern"],
            "label_confidence": np.where(transactions["is_fraud"], rng.uniform(0.75, 0.99, len(transactions)), 0.98),
        }
    )

    flagged_accounts = (
        transactions.loc[transactions["is_fraud"], "sender_account_id"].drop_duplicates().head(500).to_numpy()
    )
    cases = pd.DataFrame(
        {
            "case_id": [f"CASE{i:06d}" for i in range(1, len(flagged_accounts) + 1)],
            "account_id": flagged_accounts,
            "opened_at": pd.Timestamp("2025-04-01")
            + pd.to_timedelta(rng.integers(0, 20, len(flagged_accounts)), unit="D"),
            "status": _choice(rng, ["open", "escalated", "closed"], len(flagged_accounts), p=[0.45, 0.35, 0.20]),
            "analyst_decision": _choice(
                rng,
                ["pending_review", "suspicious_activity_report", "false_positive", "account_restriction"],
                len(flagged_accounts),
            ),
            "loss_amount": rng.lognormal(mean=5.2, sigma=1.0, size=len(flagged_accounts)).round(2),
            "notes": "Synthetic case generated from known fraud pattern.",
        }
    )

    lob_events = simulate_limit_order_book(cfg.n_lob_events, seed=cfg.seed + 101)
    return {
        "customers": customers,
        "accounts": accounts,
        "merchants": merchants,
        "devices": devices,
        "transactions": transactions,
        "limit_order_book_events": lob_events,
        "fraud_labels": labels,
        "case_outcomes": cases,
    }


def seed_database(
    config: SyntheticDataConfig | None = None,
    reset: bool = True,
) -> dict[str, int]:
    from app.database import init_db, write_dataframe

    datasets = generate_synthetic_datasets(config)
    init_db(drop_existing=reset)
    rows: dict[str, int] = {}
    for table_name, df in datasets.items():
        rows[table_name] = write_dataframe(df, table_name, if_exists="append")
    return rows


def _inject_circular_chains(
    transactions: pd.DataFrame, ring_accounts: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    if len(transactions) < 100 or len(ring_accounts) < 6:
        return transactions

    tx = transactions.copy()
    n_chains = max(3, min(150, len(tx) // 500))
    replace_indices = rng.choice(tx.index.to_numpy(), size=n_chains * 3, replace=False)
    for chain_no in range(n_chains):
        accounts = rng.choice(ring_accounts, size=3, replace=False)
        indices = replace_indices[chain_no * 3 : chain_no * 3 + 3]
        edges = [(accounts[0], accounts[1]), (accounts[1], accounts[2]), (accounts[2], accounts[0])]
        for idx, (sender, receiver) in zip(indices, edges, strict=False):
            tx.loc[idx, "sender_account_id"] = sender
            tx.loc[idx, "receiver_account_id"] = receiver
            tx.loc[idx, "is_fraud"] = True
            tx.loc[idx, "pattern"] = "circular_transaction_chain"
            tx.loc[idx, "amount"] = float(tx.loc[idx, "amount"]) * rng.uniform(2.5, 8.0)
    return tx
