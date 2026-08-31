from __future__ import annotations

from fastapi import APIRouter, Query

from app.schemas import AlertItem
from app.services.alerts import load_alerts

router = APIRouter(prefix="/alerts", tags=["alerts"])


@router.get("", response_model=list[AlertItem])
def ranked_alerts(limit: int = Query(default=40, ge=1, le=250)) -> list[AlertItem]:
    return [AlertItem(**item) for item in load_alerts(limit=limit)]
