from __future__ import annotations

from fastapi import APIRouter, Query

import pandas as pd

from app.config import get_settings
from app.data.catalog import list_catalog
from app.data.fraud_ulb import load_credit_card_fraud
from app.data.market_public import load_market_bars
from app.database import write_dataframe
from app.schemas import GenerateDataResponse, IngestResponse
from app.services.data_generator import SyntheticDataConfig, seed_database

router = APIRouter(prefix="/data", tags=["data"])


@router.post("/generate", response_model=GenerateDataResponse)
def generate_data(
    transactions: int | None = Query(default=None, ge=1),
    lob_events: int | None = Query(default=None, ge=1),
    reset: bool = Query(default=True),
    seed: int = Query(default=42),
) -> GenerateDataResponse:
    settings = get_settings()
    tx_count = transactions or settings.default_transaction_count
    lob_count = lob_events or settings.default_lob_event_count
    cfg = SyntheticDataConfig(
        n_transactions=tx_count,
        n_customers=max(250, tx_count // 10),
        n_accounts=max(400, tx_count // 7),
        n_merchants=max(80, tx_count // 75),
        n_devices=max(250, tx_count // 12),
        n_lob_events=lob_count,
        seed=seed,
    )
    rows = seed_database(cfg, reset=reset)
    return GenerateDataResponse(status="generated", rows=rows)


@router.get("/catalog")
def data_catalog() -> dict[str, list[dict]]:
    return {"datasets": list_catalog()}


@router.post("/ingest/fraud", response_model=IngestResponse)
def ingest_fraud(n_rows: int = Query(default=8000, ge=200, le=50_000), allow_download: bool = True) -> IngestResponse:
    frame, meta = load_credit_card_fraud(n_rows=n_rows, allow_download=allow_download)
    cache = get_settings().data_cache_dir
    cache.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache / "creditcard_active.csv", index=False)
    return IngestResponse(
        status="ingested",
        dataset_id=str(meta["dataset_id"]),
        origin=str(meta["origin"]),
        rows=int(len(frame)),
        details=meta,
    )


@router.post("/ingest/market", response_model=IngestResponse)
def ingest_market(
    symbol: str = Query(default="BTCUSDT"),
    limit: int = Query(default=500, ge=100, le=1000),
    allow_download: bool = True,
) -> IngestResponse:
    bars, meta = load_market_bars(symbol=symbol, limit=limit, allow_download=allow_download)
    stored = bars.copy()
    stored["bar_id"] = [f"{symbol}-{i:06d}" for i in range(len(stored))]
    stored["timestamp"] = pd.to_datetime(stored["timestamp"], utc=True)
    if getattr(stored["timestamp"].dt, "tz", None) is not None:
        stored["timestamp"] = stored["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    write_dataframe(stored, "market_bars", if_exists="replace")
    return IngestResponse(
        status="ingested",
        dataset_id=str(meta["dataset_id"]),
        origin=str(meta["origin"]),
        rows=int(len(bars)),
        details=meta,
    )
