from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas import TrainResponse
from app.services.model_training import train_fraud_pipeline, train_lob_pipeline

router = APIRouter(prefix="/train", tags=["training"])


@router.post("/fraud", response_model=TrainResponse)
def train_fraud() -> TrainResponse:
    try:
        result = train_fraud_pipeline()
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

