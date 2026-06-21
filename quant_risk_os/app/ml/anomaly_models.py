from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class AnomalyFitResult:
    model: Any
    feature_columns: list[str]
    anomaly_scores: np.ndarray


def train_isolation_forest(
    train_df: pd.DataFrame,
    score_df: pd.DataFrame,
    feature_columns: list[str],
    seed: int = 42,
) -> AnomalyFitResult:
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=180,
                    contamination="auto",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(train_df[feature_columns])
    raw_scores = -model.decision_function(score_df[feature_columns])
    anomaly_scores = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-9)
    return AnomalyFitResult(model=model, feature_columns=feature_columns, anomaly_scores=anomaly_scores)

