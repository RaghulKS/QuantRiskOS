from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.data_generator import SyntheticDataConfig, seed_database


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Seed QuantRiskOS synthetic demo data.")
    parser.add_argument("--transactions", type=int, default=settings.default_transaction_count)
    parser.add_argument("--lob-events", type=int, default=settings.default_lob_event_count)
    parser.add_argument("--customers", type=int, default=None)
    parser.add_argument("--accounts", type=int, default=None)
    parser.add_argument("--merchants", type=int, default=None)
    parser.add_argument("--devices", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--append", action="store_true", help="Append data instead of resetting tables.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = SyntheticDataConfig(
        n_transactions=args.transactions,
        n_customers=args.customers or max(250, args.transactions // 10),
        n_accounts=args.accounts or max(400, args.transactions // 7),
        n_merchants=args.merchants or max(80, args.transactions // 75),
        n_devices=args.devices or max(250, args.transactions // 12),
        n_lob_events=args.lob_events,
        seed=args.seed,
    )
    rows = seed_database(cfg, reset=not args.append)
    print("Seeded QuantRiskOS synthetic data:")
    for table, count in rows.items():
        print(f"  {table}: {count}")


if __name__ == "__main__":
    main()

