from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from app.ml.metrics import multiclass_metrics
from app.services.feature_engineering import lob_feature_columns

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None
    TORCH_AVAILABLE = False


@dataclass
class LobTrainingResult:
    model_type: str
    metrics: dict[str, Any]
    predictions: pd.DataFrame
    artifact_path: str
    feature_columns: list[str]


if TORCH_AVAILABLE:

    class DeepLOBNet(nn.Module):
        def __init__(self, n_features: int, n_classes: int = 3):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(n_features, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(32, 32, kernel_size=3, padding=1),
                nn.ReLU(),
            )
            self.lstm = nn.LSTM(input_size=32, hidden_size=32, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(32, n_classes))

        def forward(self, x):
            x = x.transpose(1, 2)
            x = self.conv(x)
            x = x.transpose(1, 2)
            _, (hidden, _) = self.lstm(x)
            return self.head(hidden[-1])

else:

    class DeepLOBNet:  # type: ignore[no-redef]
        pass


def train_lob_classifier(
    lob_features: pd.DataFrame,
    artifact_dir: Path,
    seed: int = 42,
    lookback: int = 20,
    max_torch_samples: int = 8_000,
) -> LobTrainingResult:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    feature_columns = [col for col in lob_feature_columns() if col in lob_features.columns]
    df = lob_features.dropna(subset=feature_columns + ["next_move_label"]).reset_index(drop=True)
    if len(df) < lookback + 50:
        raise ValueError("At least lookback + 50 LOB events are required to train the LOB model.")

    if TORCH_AVAILABLE:
        return _train_torch_lob(df, feature_columns, artifact_dir, seed, lookback, max_torch_samples)
    return _train_sklearn_lob(df, feature_columns, artifact_dir, seed)


def _train_sklearn_lob(
    df: pd.DataFrame,
    feature_columns: list[str],
    artifact_dir: Path,
    seed: int,
) -> LobTrainingResult:
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:].copy()
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=180,
                    max_depth=10,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(train_df[feature_columns], train_df["next_move_label"])
    predictions = model.predict(test_df[feature_columns])
    test_df["predicted_next_move"] = predictions
    metrics = multiclass_metrics(test_df["next_move_label"].to_numpy(), predictions)
    metrics["optional_dependency_used"] = False
    metrics["fallback_reason"] = "PyTorch was not available; used RandomForestClassifier."
    artifact_path = artifact_dir / "lob_model.joblib"
    joblib.dump({"model": model, "feature_columns": feature_columns}, artifact_path)
    return LobTrainingResult("sklearn_random_forest_lob", metrics, test_df, str(artifact_path), feature_columns)


def _train_torch_lob(
    df: pd.DataFrame,
    feature_columns: list[str],
    artifact_dir: Path,
    seed: int,
    lookback: int,
    max_samples: int,
) -> LobTrainingResult:
    assert torch is not None and nn is not None and DataLoader is not None and TensorDataset is not None
    torch.manual_seed(seed)
    np.random.seed(seed)
    encoder = LabelEncoder()
    labels = encoder.fit_transform(df["next_move_label"])

    values = df[feature_columns].to_numpy(dtype=np.float32)
    scaler = StandardScaler()
    values = scaler.fit_transform(values).astype(np.float32)
    X, y, row_indices = _make_sequences(values, labels, lookback)
    if len(X) > max_samples:
        X = X[-max_samples:]
        y = y[-max_samples:]
        row_indices = row_indices[-max_samples:]
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long)),
        batch_size=128,
        shuffle=True,
    )
    model = DeepLOBNet(n_features=len(feature_columns), n_classes=len(encoder.classes_))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(3):
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test))
        pred_idx = logits.argmax(dim=1).numpy()
    predictions = encoder.inverse_transform(pred_idx)
    true_labels = encoder.inverse_transform(y_test)
    metrics = multiclass_metrics(true_labels, predictions)
    metrics["optional_dependency_used"] = True
    metrics["lookback"] = lookback

    test_rows = df.iloc[row_indices[split_idx:]].copy()
    test_rows["predicted_next_move"] = predictions
    artifact_path = artifact_dir / "lob_torch_model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_columns": feature_columns,
            "label_classes": encoder.classes_.tolist(),
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "lookback": lookback,
        },
        artifact_path,
    )
    return LobTrainingResult("deep_lob_conv_lstm", metrics, test_rows, str(artifact_path), feature_columns)


def _make_sequences(
    values: np.ndarray, labels: np.ndarray, lookback: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sequences = []
    sequence_labels = []
    row_indices = []
    for idx in range(lookback, len(values)):
        sequences.append(values[idx - lookback : idx])
        sequence_labels.append(labels[idx])
        row_indices.append(idx)
    return np.asarray(sequences, dtype=np.float32), np.asarray(sequence_labels), np.asarray(row_indices)

