from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.ml.temporal import add_lag_features


MARKET_FEATURE_COLUMNS = [
    "return_1",
    "return_3",
    "return_6",
    "realized_vol_12",
    "realized_vol_24",
    "parkinson_vol_12",
    "high_low_spread",
    "amihud_illiquidity",
    "volume_z",
    "range_z",
    "liquidity_state",
    "vol_state",
]


def engineer_market_features(bars: pd.DataFrame, horizon: int = 6) -> pd.DataFrame:
    df = bars.copy().sort_values("timestamp").reset_index(drop=True)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float).replace(0, np.nan)

    df["return_1"] = close.pct_change().fillna(0.0)
    df["return_3"] = close.pct_change(3).fillna(0.0)
    df["return_6"] = close.pct_change(6).fillna(0.0)
    df["realized_vol_12"] = df["return_1"].rolling(12, min_periods=4).std().fillna(0.0)
    df["realized_vol_24"] = df["return_1"].rolling(24, min_periods=6).std().fillna(0.0)
    hl_log = np.log((high / low).clip(lower=1e-9))
    df["parkinson_vol_12"] = (hl_log.rolling(12, min_periods=4).std().fillna(0.0))
    df["high_low_spread"] = ((high - low) / close.replace(0, np.nan)).fillna(0.0)
    abs_ret = df["return_1"].abs()
    df["amihud_illiquidity"] = (abs_ret / volume).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df["volume_z"] = _zscore(volume.fillna(volume.median()))
    df["range_z"] = _zscore(df["high_low_spread"])
    df["vol_state"] = _tercile_state(df["realized_vol_24"])
    df["liquidity_state"] = _tercile_state(df["amihud_illiquidity"])

    future_vol = df["return_1"].shift(-horizon).rolling(horizon, min_periods=2).std()
    df["future_vol"] = future_vol.bfill().fillna(df["realized_vol_12"])
    vol_threshold = float(df["future_vol"].quantile(0.80))
    df["vol_spike_label"] = (df["future_vol"] >= vol_threshold).astype(int)

    future_range = df["high_low_spread"].shift(-1)
    stress_threshold = float(df["high_low_spread"].quantile(0.90))
    df["liquidity_stress_label"] = (future_range.fillna(0.0) >= stress_threshold).astype(int)

    future_return = close.shift(-horizon) / close - 1
    df["future_return"] = future_return.fillna(0.0)
    var_q = float(df["future_return"].quantile(0.10))
    df["tail_loss_label"] = (df["future_return"] <= var_q).astype(int)
    df["abnormal_condition"] = (
        (df["vol_state"] == 2) | (df["liquidity_state"] == 2) | (df["range_z"] >= 2.0)
    ).astype(int)

    df = add_lag_features(df, ["return_1", "realized_vol_12", "amihud_illiquidity", "volume_z"], lags=(1, 3, 6))
    return df.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def market_model_feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = list(MARKET_FEATURE_COLUMNS)
    columns.extend([col for col in frame.columns if col.endswith("_lag1") or col.endswith("_lag3") or col.endswith("_lag6")])
    return [col for col in columns if col in frame.columns]


def stress_scenarios(latest: pd.Series) -> list[dict[str, Any]]:
    """Counterfactual market states for analyst review — not simulated trading PnL."""
    base_vol = float(latest.get("realized_vol_24", 0.01) or 0.01)
    base_spread = float(latest.get("high_low_spread", 0.002) or 0.002)
    base_illiq = float(latest.get("amihud_illiquidity", 0.0) or 0.0)
    scenarios = [
        ("baseline", 1.0, 1.0, 1.0),
        ("vol_shock_2x", 2.0, 1.3, 1.4),
        ("liquidity_drought", 1.4, 2.5, 3.0),
        ("flash_stress", 3.0, 3.5, 4.0),
    ]
    rows = []
    for name, vol_mult, spread_mult, illiq_mult in scenarios:
        stressed_vol = base_vol * vol_mult
        stressed_spread = base_spread * spread_mult
        stressed_illiq = base_illiq * illiq_mult
        risk_index = float(np.clip(0.25 * vol_mult + 0.4 * spread_mult + 0.35 * illiq_mult, 0, 6) / 6)
        rows.append(
            {
                "scenario": name,
                "stressed_realized_vol": stressed_vol,
                "stressed_spread": stressed_spread,
                "stressed_illiquidity": stressed_illiq,
                "risk_index": risk_index,
                "interpretation": _scenario_note(name),
            }
        )
    return rows


def tail_event_summary(frame: pd.DataFrame, score_col: str, label_col: str) -> dict[str, Any]:
    if frame.empty or score_col not in frame or label_col not in frame:
        return {"tail_positive_rate": 0.0, "mean_score_on_tail": 0.0, "mean_score_on_body": 0.0}
    tail = frame[label_col].astype(int) == 1
    return {
        "tail_positive_rate": float(tail.mean()),
        "mean_score_on_tail": float(frame.loc[tail, score_col].mean()) if tail.any() else 0.0,
        "mean_score_on_body": float(frame.loc[~tail, score_col].mean()) if (~tail).any() else 0.0,
        "score_lift_on_tail": float(
            frame.loc[tail, score_col].mean() - frame.loc[~tail, score_col].mean()
        )
        if tail.any() and (~tail).any()
        else 0.0,
    }


def _zscore(series: pd.Series) -> pd.Series:
    std = float(series.std() or 1.0)
    return (series - series.mean()) / (std + 1e-9)


def _tercile_state(series: pd.Series) -> pd.Series:
    ranked = series.rank(method="first")
    try:
        return pd.qcut(ranked, q=3, labels=[0, 1, 2]).astype(int)
    except ValueError:
        return pd.Series(np.zeros(len(series), dtype=int), index=series.index)


def _scenario_note(name: str) -> str:
    return {
        "baseline": "Current estimated volatility and liquidity state.",
        "vol_shock_2x": "Realized volatility doubles; typical of a risk-off session.",
        "liquidity_drought": "Spreads widen and Amihud illiquidity rises; depth assumed thinner.",
        "flash_stress": "Joint volatility and liquidity shock used as a conservative analyst case.",
    }[name]
