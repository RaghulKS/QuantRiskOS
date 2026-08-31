from __future__ import annotations

from typing import Any, Iterator

import numpy as np
import pandas as pd


def time_ordered_split(
    frame: pd.DataFrame,
    time_col: str,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = frame.sort_values(time_col).reset_index(drop=True)
    split_idx = max(1, int(len(ordered) * (1 - test_size)))
    if split_idx >= len(ordered):
        split_idx = max(1, len(ordered) - 1)
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def walk_forward_splits(
    frame: pd.DataFrame,
    time_col: str,
    n_splits: int = 4,
    min_train: int = 80,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    ordered = frame.sort_values(time_col).reset_index(drop=True)
    n = len(ordered)
    if n < min_train + 20 or n_splits < 2:
        split_idx = max(min_train, int(n * 0.7))
        yield ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()
        return
    fold_size = max(10, n // (n_splits + 1))
    for i in range(1, n_splits + 1):
        train_end = min_train + i * fold_size
        test_end = min(n, train_end + fold_size)
        if train_end >= n - 5:
            break
        yield ordered.iloc[:train_end].copy(), ordered.iloc[train_end:test_end].copy()


def add_lag_features(
    frame: pd.DataFrame,
    columns: list[str],
    lags: tuple[int, ...] = (1, 3, 6),
) -> pd.DataFrame:
    df = frame.copy()
    for col in columns:
        if col not in df.columns:
            continue
        for lag in lags:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def rolling_origin_metrics(fold_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    if not fold_metrics:
        return {"folds": 0}
    numeric_keys = [key for key, value in fold_metrics[0].items() if isinstance(value, (int, float))]
    summary = {"folds": len(fold_metrics)}
    for key in numeric_keys:
        values = np.array([fold[key] for fold in fold_metrics], dtype=float)
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std())
    summary["fold_details"] = fold_metrics
    return summary
