from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data.fraud_ulb import load_credit_card_fraud
from app.data.market_public import load_market_bars
from app.database import write_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest public fraud and market datasets.")
    parser.add_argument("--fraud-rows", type=int, default=8000)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--bars", type=int, default=500)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    allow = not args.offline

    frame, fraud_meta = load_credit_card_fraud(n_rows=args.fraud_rows, allow_download=allow)
    print("Fraud dataset:", fraud_meta["origin"], fraud_meta["rows"], "rows")
    cache = PROJECT_ROOT / "data" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache / "creditcard_active.csv", index=False)

    bars, market_meta = load_market_bars(symbol=args.symbol, limit=args.bars, allow_download=allow)
    print("Market dataset:", market_meta["origin"], market_meta["rows"], "bars", args.symbol)
    stored = bars.copy()
    stored["bar_id"] = [f"{args.symbol}-{i:06d}" for i in range(len(stored))]
    ts = stored["timestamp"]
    if getattr(ts.dt, "tz", None) is not None:
        stored["timestamp"] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    write_dataframe(stored, "market_bars", if_exists="replace")
    print("Ingest complete. Train with scripts/train_all.py")


if __name__ == "__main__":
    main()
