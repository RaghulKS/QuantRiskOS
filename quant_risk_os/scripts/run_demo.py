from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.data_generator import SyntheticDataConfig, seed_database
from app.services.fraud_transaction_pipeline import train_transaction_fraud_pipeline
from app.services.market_pipeline import train_market_pipeline
from app.services.model_training import train_fraud_pipeline, train_lob_pipeline


def main() -> None:
    settings = get_settings()
    print("Generating demo data...")
    seed_database(SyntheticDataConfig(n_transactions=8_000, n_lob_events=4_000, seed=7), reset=True)
    print("Training account-network fraud pipeline...")
    fraud = train_fraud_pipeline()
    print("Training transaction-level fraud pipeline...")
    tx_fraud = train_transaction_fraud_pipeline(allow_download=False)
    print("Training LOB pipeline...")
    lob = train_lob_pipeline()
    print("Training market risk pipeline...")
    market = train_market_pipeline(allow_download=False)
    print("Demo complete. No trades were executed.")
    print(f"Fraud model: {fraud['model_name']}")
    print(f"Transaction model: {tx_fraud['model_name']}")
    print(f"LOB model: {lob['model_name']}")
    print(f"Market model: {market['model_name']}")
    print(f"Artifacts: {settings.artifact_dir.resolve()}")
    print("Start the API with: uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()
