from __future__ import annotations

from typing import Any


DATASET_CATALOG: dict[str, dict[str, Any]] = {
    "ulb_credit_card_fraud": {
        "domain": "transaction_fraud",
        "origin": "real_public",
        "name": "ULB Credit Card Fraud (European cardholders)",
        "description": (
            "Anonymized real card transactions from European cardholders over two days. "
            "PCA-transformed features V1–V28 plus Time and Amount. Highly imbalanced."
        ),
        "license": "Open Database / research redistribution via OpenML and public mirrors",
        "graph_supported": False,
        "notes": [
            "No account, merchant, or device identifiers — graph/GNN models are not applicable.",
            "Used for transaction-level fraud scoring, calibration, and cost-sensitive thresholds.",
        ],
        "references": [
            "https://www.openml.org/d/1597",
            "Dal Pozzolo et al., Calibrating Probability with Undersampling for Unbalanced Classification",
        ],
    },
    "synthetic_account_network": {
        "domain": "transaction_fraud",
        "origin": "synthetic",
        "name": "QuantRiskOS synthetic account-network transactions",
        "description": (
            "In-process synthetic transfers with labeled fraud motifs (rings, cycles, velocity, "
            "shared devices). Exists so graph analytics have a genuine account-to-account graph."
        ),
        "license": "Generated in-repo (MIT)",
        "graph_supported": True,
        "notes": [
            "Synthetic labels encode known motifs and will overstate real-world lift.",
            "GNN/GraphSAGE is only trained on this graph-capable dataset, never on ULB.",
        ],
        "references": ["quant_risk_os/app/services/data_generator.py"],
    },
    "binance_public_klines": {
        "domain": "market_liquidity",
        "origin": "real_public",
        "name": "Binance public OHLCV klines",
        "description": (
            "Public cryptocurrency candlesticks from the Binance REST API (no API key for klines). "
            "Used for volatility, liquidity-state, and short-horizon risk forecasting."
        ),
        "license": "Exchange public market data; redistribution for research. Not investment advice.",
        "graph_supported": False,
        "notes": [
            "This platform does not execute trades and does not report live PnL.",
            "Order-book depth uses public snapshots; full historical L2 is not bundled.",
        ],
        "references": ["https://api.binance.com/api/v3/klines"],
    },
    "binance_public_depth": {
        "domain": "market_liquidity",
        "origin": "real_public",
        "name": "Binance public order-book depth snapshot",
        "description": "Live L2 depth snapshot used for spread, depth, and imbalance features.",
        "license": "Exchange public market data",
        "graph_supported": False,
        "notes": ["Snapshots are point-in-time; historical replay uses synthetic LOB when depth history is unavailable."],
        "references": ["https://api.binance.com/api/v3/depth"],
    },
    "synthetic_lob": {
        "domain": "market_liquidity",
        "origin": "synthetic",
        "name": "Synthetic 10-level limit order book",
        "description": "In-process 10-level book used to exercise DeepLOB-style sequence models when full historical depth is unavailable.",
        "license": "Generated in-repo (MIT)",
        "graph_supported": False,
        "notes": ["Not exchange data. Next-move labels are constructed from simulated mid-price paths."],
        "references": ["quant_risk_os/app/services/lob_simulator.py"],
    },
}


def get_dataset_record(dataset_id: str) -> dict[str, Any]:
    if dataset_id not in DATASET_CATALOG:
        raise KeyError(f"Unknown dataset '{dataset_id}'. Known: {sorted(DATASET_CATALOG)}")
    return {"dataset_id": dataset_id, **DATASET_CATALOG[dataset_id]}


def list_catalog() -> list[dict[str, Any]]:
    return [get_dataset_record(dataset_id) for dataset_id in DATASET_CATALOG]


def provenance_payload(dataset_id: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    record = get_dataset_record(dataset_id)
    if extra:
        record = {**record, **extra}
    return record
