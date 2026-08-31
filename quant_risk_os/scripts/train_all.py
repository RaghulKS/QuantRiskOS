from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database import count_rows
from app.services.data_generator import SyntheticDataConfig, seed_database
from app.services.fraud_transaction_pipeline import train_transaction_fraud_pipeline
from app.services.market_pipeline import train_market_pipeline
from app.services.model_training import train_fraud_pipeline, train_lob_pipeline


def main() -> None:
    if count_rows("transactions") == 0:
        print("No data found; generating a compact demo dataset first.")
        seed_database(SyntheticDataConfig(n_transactions=15_000, n_lob_events=8_000), reset=True)

    fraud = train_fraud_pipeline()
    print(f"Account-network fraud model trained: {fraud['model_name']}")

    tx_fraud = train_transaction_fraud_pipeline(allow_download=False)
    print(f"Transaction fraud model trained: {tx_fraud['model_name']}")

    lob = train_lob_pipeline()
    print(f"LOB model trained: {lob['model_name']}")

    market = train_market_pipeline(allow_download=True)
    print(f"Market risk model trained: {market['model_name']}")

    from app.services.alerts import build_ranked_alerts

    build_ranked_alerts()
    print("Artifacts written. This platform does not execute trades.")
    print("Optional: python scripts/benchmark_report.py")


if __name__ == "__main__":
    main()
