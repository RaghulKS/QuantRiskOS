from __future__ import annotations

from fastapi import APIRouter, Query

from app.config import get_settings
from app.schemas import GenerateDataResponse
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
