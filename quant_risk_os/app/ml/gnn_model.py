from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from app.services.feature_engineering import GRAPH_FEATURES

try:
    import torch
    from torch import nn
    from torch_geometric.data import Data
    from torch_geometric.nn import SAGEConv

    PYG_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    Data = None
    SAGEConv = None
    PYG_AVAILABLE = False


@dataclass
class GraphModelResult:
    model: Any
    model_type: str
    feature_columns: list[str]
    optional_dependency_used: bool
    note: str


if PYG_AVAILABLE:

    class GraphSAGEClassifier(nn.Module):
        def __init__(self, n_features: int, hidden_size: int = 32):
            super().__init__()
            self.conv1 = SAGEConv(n_features, hidden_size)
            self.conv2 = SAGEConv(hidden_size, hidden_size)
            self.head = nn.Linear(hidden_size, 2)

        def forward(self, x, edge_index):
            x = self.conv1(x, edge_index).relu()
            x = self.conv2(x, edge_index).relu()
            return self.head(x)

else:

    class GraphSAGEClassifier:  # type: ignore[no-redef]
        pass


def train_graph_risk_model(
    features: pd.DataFrame,
    transactions: pd.DataFrame | None = None,
    seed: int = 42,
) -> GraphModelResult:
    graph_columns = [col for col in GRAPH_FEATURES if col in features.columns]
    if not graph_columns:
        raise ValueError("No graph features are available for graph model training.")

    if PYG_AVAILABLE and transactions is not None and not transactions.empty:
        try:
            return _train_pyg_graphsage(features, transactions, graph_columns, seed)
        except Exception as exc:
            note = (
                "PyTorch Geometric was available but GraphSAGE training failed; "
                f"using NetworkX feature fallback instead. Failure: {exc}"
            )
            return _train_networkx_fallback(features, graph_columns, seed, note)

    note = "PyTorch Geometric is unavailable; using NetworkX graph features with a random forest fallback."
    return _train_networkx_fallback(features, graph_columns, seed, note)


def _train_networkx_fallback(
    features: pd.DataFrame,
    graph_columns: list[str],
    seed: int,
    note: str,
) -> GraphModelResult:
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=8,
                    min_samples_leaf=6,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(features[graph_columns], features["target"].astype(int))
    return GraphModelResult(
        model=model,
        model_type="networkx_node_embedding_fallback",
        feature_columns=graph_columns,
        optional_dependency_used=False,
        note=note,
    )


def _train_pyg_graphsage(
    features: pd.DataFrame,
    transactions: pd.DataFrame,
    graph_columns: list[str],
    seed: int,
) -> GraphModelResult:
    assert torch is not None and Data is not None and GraphSAGEClassifier is not None
    torch.manual_seed(seed)
    node_ids = features["account_id"].astype(str).tolist()
    node_index = {account_id: idx for idx, account_id in enumerate(node_ids)}
    edge_rows = transactions[
        transactions["sender_account_id"].isin(node_index)
        & transactions["receiver_account_id"].isin(node_index)
    ][["sender_account_id", "receiver_account_id"]]
    if edge_rows.empty:
        raise ValueError("No transaction edges are available among training accounts.")

    source = edge_rows["sender_account_id"].map(node_index).to_numpy()
    target = edge_rows["receiver_account_id"].map(node_index).to_numpy()
    edge_index = torch.tensor([source, target], dtype=torch.long)
    reverse_edge_index = torch.tensor([target, source], dtype=torch.long)
    edge_index = torch.cat([edge_index, reverse_edge_index], dim=1)
    x = torch.tensor(features[graph_columns].fillna(0.0).to_numpy(), dtype=torch.float32)
    y = torch.tensor(features["target"].astype(int).to_numpy(), dtype=torch.long)
    data = Data(x=x, edge_index=edge_index, y=y)

    model = GraphSAGEClassifier(n_features=len(graph_columns))
    class_counts = torch.bincount(y, minlength=2).float()
    class_weights = class_counts.sum() / torch.clamp(class_counts, min=1.0)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    model.train()
    for _ in range(45):
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = loss_fn(logits, data.y)
        loss.backward()
        optimizer.step()

    return GraphModelResult(
        model={"model": model, "data": data, "node_index": node_index},
        model_type="pyg_graphsage",
        feature_columns=graph_columns,
        optional_dependency_used=True,
        note="Trained a PyTorch Geometric GraphSAGE classifier on graph-derived node features.",
    )


def predict_graph_scores(result: GraphModelResult, features: pd.DataFrame) -> np.ndarray:
    columns = [col for col in result.feature_columns if col in features.columns]
    if not columns:
        return np.zeros(len(features), dtype=float)
    model = result.model
    if result.model_type == "pyg_graphsage" and isinstance(model, dict) and PYG_AVAILABLE and torch is not None:
        net = model["model"]
        data = model["data"]
        net.eval()
        with torch.no_grad():
            logits = net(data.x, data.edge_index)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        node_index = model["node_index"]
        scores = np.zeros(len(features), dtype=float)
        for i, account_id in enumerate(features["account_id"].astype(str)):
            idx = node_index.get(account_id)
            if idx is not None:
                scores[i] = float(probs[idx])
        return scores
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(features[columns])[:, 1], dtype=float)
    return np.zeros(len(features), dtype=float)
