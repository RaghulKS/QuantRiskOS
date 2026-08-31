from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.data.catalog import list_catalog
from app.services.market_pipeline import load_market_artifacts
from app.services.monitoring import load_registry

router = APIRouter(tags=["market"])


@router.get("/market/state")
def market_state() -> dict[str, Any]:
    artifacts = load_market_artifacts()
    dashboard = artifacts["dashboard"]
    if not dashboard:
        return {
            "status": "untrained",
            "does_not_execute_trades": True,
            "note": "POST /train/market after ingesting public klines.",
        }
    return {"status": "ok", "does_not_execute_trades": True, **dashboard}


@router.get("/market/metrics")
def market_metrics() -> dict[str, Any]:
    return load_market_artifacts()["metrics"]


@router.get("/registry")
def model_registry() -> dict[str, Any]:
    return {"models": load_registry(), "datasets": list_catalog()}
