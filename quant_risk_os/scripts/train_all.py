from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database import count_rows
from app.services.data_generator import SyntheticDataConfig, seed_database
from app.services.model_training import train_fraud_pipeline, train_lob_pipeline


def main() -> None:
    if count_rows("transactions") == 0:
        print("No data found; generating a compact demo dataset first.")
        seed_database(SyntheticDataConfig(n_transactions=15_000, n_lob_events=8_000), reset=True)

    fraud = train_fraud_pipeline()
    print(f"Fraud model trained: {fraud['model_name']}")
    print(f"Fraud artifacts: {fraud['artifact_paths']}")

    lob = train_lob_pipeline()
    print(f"LOB model trained: {lob['model_name']}")
    print(f"LOB artifacts: {lob['artifact_paths']}")


if __name__ == "__main__":
    main()

