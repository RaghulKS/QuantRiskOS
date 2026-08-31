from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.schemas import TrainResponse
from app.services.fraud_transaction_pipeline import train_transaction_fraud_pipeline
from app.services.market_pipeline import train_market_pipeline
from app.services.model_training import train_fraud_pipeline, train_lob_pipeline

router = APIRouter(prefix="/train", tags=["training"])


@router.post("/fraud", response_model=TrainResponse)
def train_fraud() -> TrainResponse:
    try:
        result = train_fraud_pipeline()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TrainResponse(**result)


@router.post("/fraud/transactions", response_model=TrainResponse)
def train_transaction_fraud(allow_download: bool = Query(default=False)) -> TrainResponse:
    try:
        result = train_transaction_fraud_pipeline(allow_download=allow_download)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TrainResponse(**result)


@router.post("/lob", response_model=TrainResponse)
def train_lob() -> TrainResponse:
    try:
        result = train_lob_pipeline()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TrainResponse(**result)


@router.post("/market", response_model=TrainResponse)
def train_market(symbol: str = Query(default="BTCUSDT"), allow_download: bool = Query(default=False)) -> TrainResponse:
    try:
        result = train_market_pipeline(symbol=symbol, allow_download=allow_download)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TrainResponse(**result)
