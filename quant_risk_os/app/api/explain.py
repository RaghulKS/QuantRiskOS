from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.database import read_table
from app.schemas import ExplanationResponse
from app.services.explainability import explain_account, load_importance
from app.services.model_training import load_fraud_artifacts

router = APIRouter(prefix="/explain", tags=["explainability"])


@router.get("/account/{account_id}", response_model=ExplanationResponse)
def explain_account_endpoint(account_id: str) -> ExplanationResponse:
    artifacts = load_fraud_artifacts()
    if artifacts["features"].empty or artifacts["predictions"].empty:
        raise HTTPException(status_code=404, detail="No trained risk artifacts found. Run /train/fraud first.")
    try:
        explanation = explain_account(
            account_id,
            artifacts["features"],
            artifacts["predictions"],
            read_table("transactions"),
            load_importance(get_settings().artifact_dir),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ExplanationResponse(**explanation)

