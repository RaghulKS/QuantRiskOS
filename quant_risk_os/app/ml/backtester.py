from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def backtest_microstructure_signal(
    lob_features: pd.DataFrame,
    prediction_col: str = "predicted_next_move",
    cost_bps: float = 0.35,
    slippage_bps: float = 0.20,
) -> dict[str, Any]:
    if lob_features.empty or prediction_col not in lob_features:
        return {
            "total_return": 0.0,
            "annualized_sharpe": 0.0,
            "max_drawdown": 0.0,
            "hit_rate": 0.0,
            "turnover": 0.0,
        }

    df = lob_features.copy()
    signal = df[prediction_col].map({"up": 1.0, "flat": 0.0, "down": -1.0}).fillna(0.0)
    forward_return = df.get("future_return_20", df["mid_price"].pct_change().shift(-1)).fillna(0.0)
    turnover = signal.diff().abs().fillna(signal.abs())
    cost = turnover * ((cost_bps + slippage_bps) / 10_000)
    strategy_return = signal.shift(1).fillna(0.0) * forward_return - cost
    equity = (1 + strategy_return).cumprod()
    drawdown = equity / equity.cummax() - 1

    per_second_sharpe_scale = np.sqrt(252 * 6.5 * 60 * 60)
    sharpe = (
        float(strategy_return.mean() / (strategy_return.std() + 1e-12) * per_second_sharpe_scale)
        if len(strategy_return) > 2
        else 0.0
    )
    hit_mask = signal.shift(1).fillna(0.0) != 0
    hit_rate = float(((strategy_return > 0) & hit_mask).sum() / max(1, hit_mask.sum()))
    return {
        "total_return": float(equity.iloc[-1] - 1),
        "annualized_sharpe": sharpe,
        "max_drawdown": float(drawdown.min()),
        "hit_rate": hit_rate,
        "turnover": float(turnover.mean()),
        "mean_period_return": float(strategy_return.mean()),
    }

