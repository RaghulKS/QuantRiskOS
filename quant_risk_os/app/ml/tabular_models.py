from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except Exception:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False


@dataclass
class ModelFitResult:
    name: str
    model: Any
    model_type: str
    feature_columns: list[str]
    optional_dependency_used: bool = False


def time_aware_train_test_split(
    features: pd.DataFrame,
    time_col: str = "last_transaction",
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = features.sort_values(time_col).reset_index(drop=True)
    split_idx = max(1, int(len(ordered) * (1 - test_size)))
    if split_idx >= len(ordered):
        split_idx = max(1, len(ordered) - 1)
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def train_logistic_baseline(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    target_col: str = "target",
) -> ModelFitResult:
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=800, class_weight="balanced", solver="lbfgs"),
            ),
        ]
    )
    model.fit(train_df[feature_columns], train_df[target_col].astype(int))
    return ModelFitResult("fraud_logistic_baseline", model, "logistic_regression", feature_columns)


def train_tree_model(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    target_col: str = "target",
    seed: int = 42,
) -> ModelFitResult:
    if XGBOOST_AVAILABLE:
        scale_pos_weight = _scale_pos_weight(train_df[target_col])
        model = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=180,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=seed,
                        n_jobs=2,
                        scale_pos_weight=scale_pos_weight,
                    ),
                ),
            ]
        )
        model.fit(train_df[feature_columns], train_df[target_col].astype(int))
        return ModelFitResult("fraud_xgboost", model, "xgboost", feature_columns, True)

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=220,
                    max_depth=12,
                    min_samples_leaf=8,
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(train_df[feature_columns], train_df[target_col].astype(int))
    return ModelFitResult("fraud_random_forest", model, "random_forest", feature_columns)


def predict_scores(model: Any, data: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(data[feature_columns])[:, 1], dtype=float)
    scores = np.asarray(model.decision_function(data[feature_columns]), dtype=float)
    return 1 / (1 + np.exp(-scores))


def feature_importance(model: Any, feature_columns: list[str]) -> list[dict[str, float | str]]:
    classifier = model.named_steps.get("classifier") if hasattr(model, "named_steps") else model
    if hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        values = np.abs(classifier.coef_[0])
    else:
        values = np.zeros(len(feature_columns))
    order = np.argsort(values)[::-1]
    return [
        {"feature": feature_columns[i], "importance": float(values[i])}
        for i in order[: min(20, len(order))]
    ]


def _scale_pos_weight(target: pd.Series) -> float:
    positives = max(1, int(target.sum()))
    negatives = max(1, int((target == 0).sum()))
    return float(negatives / positives)

