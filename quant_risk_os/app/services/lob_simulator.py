from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_limit_order_book(
    n_events: int = 20_000,
    seed: int = 42,
    symbol: str = "QRISK",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2025-01-01 09:30:00", periods=n_events, freq="s")

    volatility_regime = rng.choice([0.6, 1.0, 1.8], size=n_events, p=[0.55, 0.35, 0.10])
    returns = rng.normal(0, 0.00035 * volatility_regime)
    shock_idx = rng.choice(n_events, size=max(8, n_events // 250), replace=False)
    returns[shock_idx] += rng.normal(0, 0.004, len(shock_idx))
    mid = 100 * np.exp(np.cumsum(returns))

    base_spread = rng.choice([0.01, 0.02, 0.03, 0.05], size=n_events, p=[0.35, 0.35, 0.20, 0.10])
    spread = base_spread * (1 + volatility_regime * rng.random(n_events) * 0.6)
    spread[shock_idx] *= rng.uniform(3.0, 8.0, len(shock_idx))

    rows: dict[str, np.ndarray | list[str] | pd.DatetimeIndex] = {
        "event_id": np.array([f"LOB{i:08d}" for i in range(n_events)]),
        "timestamp": timestamps,
        "symbol": np.array([symbol] * n_events),
    }

    for level in range(1, 11):
        level_offset = spread / 2 + (level - 1) * rng.uniform(0.006, 0.018, n_events)
        bid_price = mid - level_offset
        ask_price = mid + level_offset
        bid_size = rng.lognormal(mean=5.0 - level * 0.035, sigma=0.55, size=n_events)
        ask_size = rng.lognormal(mean=5.0 - level * 0.035, sigma=0.55, size=n_events)

        if level <= 3:
            bid_size[shock_idx] *= rng.uniform(0.2, 0.7, len(shock_idx))
            ask_size[shock_idx] *= rng.uniform(0.2, 0.7, len(shock_idx))

        rows[f"bid_price_{level}"] = bid_price
        rows[f"bid_size_{level}"] = bid_size
        rows[f"ask_price_{level}"] = ask_price
        rows[f"ask_size_{level}"] = ask_size

    df = pd.DataFrame(rows)
    best_bid = df["bid_price_1"]
    best_ask = df["ask_price_1"]
    bid_size_1 = df["bid_size_1"]
    ask_size_1 = df["ask_size_1"]
    total_bid_depth = df[[f"bid_size_{i}" for i in range(1, 11)]].sum(axis=1)
    total_ask_depth = df[[f"ask_size_{i}" for i in range(1, 11)]].sum(axis=1)

    df["spread"] = best_ask - best_bid
    df["mid_price"] = (best_bid + best_ask) / 2
    df["order_imbalance"] = (bid_size_1 - ask_size_1) / (bid_size_1 + ask_size_1 + 1e-9)
    df["depth_imbalance"] = (total_bid_depth - total_ask_depth) / (
        total_bid_depth + total_ask_depth + 1e-9
    )
    df["microprice"] = (best_ask * bid_size_1 + best_bid * ask_size_1) / (
        bid_size_1 + ask_size_1 + 1e-9
    )
    df["short_horizon_return"] = df["mid_price"].pct_change(20).fillna(0.0)
    df["realized_volatility"] = (
        df["mid_price"].pct_change().rolling(50, min_periods=5).std().fillna(0.0)
    )

    future_return = df["mid_price"].shift(-20).sub(df["mid_price"]).div(df["mid_price"]).fillna(0.0)
    df["next_move_label"] = np.select(
        [future_return < -0.00035, future_return > 0.00035],
        ["down", "up"],
        default="flat",
    )
    shock_threshold = df["spread"].quantile(0.97)
    depth_threshold = df["depth_imbalance"].abs().quantile(0.97)
    df["liquidity_shock_label"] = (
        (df["spread"] >= shock_threshold) | (df["depth_imbalance"].abs() >= depth_threshold)
    ).astype(int)
    return df

