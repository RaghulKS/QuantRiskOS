from __future__ import annotations

from fastapi import APIRouter

from app.config import get_settings
from app.database import count_rows
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        database="sqlite" if settings.is_sqlite else "postgresql",
        transactions=count_rows("transactions"),
        lob_events=count_rows("limit_order_book_events"),
        market_bars=count_rows("market_bars"),
        model_version=settings.model_version,
    )

