from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def evaluate_microstructure_risk_skill(
    lob_features: pd.DataFrame,
    prediction_col: str = "predicted_next_move",
) -> dict[str, Any]:
    """Directional and shock-detection skill on LOB labels. Not trading PnL."""
    if lob_features.empty or prediction_col not in lob_features:
        return {
            "directional_hit_rate": 0.0,
            "shock_recall": 0.0,
            "n_eval": 0.0,
            "disclaimer": "Not executed PnL. Research diagnostic only.",
        }

    df = lob_features.copy()
    predicted = df[prediction_col].astype(str)
    actual = df.get("next_move_label", pd.Series(["flat"] * len(df))).astype(str)
    directional = float((predicted == actual).mean())
    shock_col = "liquidity_shock_label" if "liquidity_shock_label" in df else None
    shock_recall = 0.0
    if shock_col:
        predicted_stress = predicted.ne("flat")
        true_stress = df[shock_col].astype(int) == 1
        shock_recall = float(((predicted_stress & true_stress).sum()) / max(1, int(true_stress.sum())))
    return {
        "directional_hit_rate": directional,
        "shock_recall": shock_recall,
        "n_eval": float(len(df)),
        "disclaimer": "Not executed PnL. Research diagnostic only.",
    }


def backtest_microstructure_signal(
    lob_features: pd.DataFrame,
    prediction_col: str = "predicted_next_move",
    cost_bps: float = 0.35,
    slippage_bps: float = 0.20,
) -> dict[str, Any]:
    """Hypothetical costed path kept for regression tests. Not platform PnL."""
    skill = evaluate_microstructure_risk_skill(lob_features, prediction_col=prediction_col)
    if lob_features.empty or prediction_col not in lob_features:
        return {
            **skill,
            "total_return": 0.0,
            "annualized_sharpe": 0.0,
            "max_drawdown": 0.0,
            "hit_rate": 0.0,
            "turnover": 0.0,
            "hypothetical": True,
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
        **skill,
        "total_return": float(equity.iloc[-1] - 1),
        "annualized_sharpe": sharpe,
        "max_drawdown": float(drawdown.min()),
        "hit_rate": hit_rate,
        "turnover": float(turnover.mean()),
        "mean_period_return": float(strategy_return.mean()),
        "hypothetical": True,
        "disclaimer": "Hypothetical costed path for research only. The platform does not execute trades.",
    }
