from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.database import read_table
from app.services.explainability import load_importance
from app.services.model_training import load_fraud_artifacts
from app.services.report_generator import generate_account_report

router = APIRouter(prefix="/reports", tags=["reports"])


@router.get("/account/{account_id}")
def account_report(account_id: str) -> dict[str, str]:
    settings = get_settings()
    artifacts = load_fraud_artifacts(settings.artifact_dir)
    if artifacts["features"].empty or artifacts["predictions"].empty:
        raise HTTPException(status_code=404, detail="No trained risk artifacts found. Run /train/fraud first.")
    try:
        path = generate_account_report(
            account_id=account_id,
            features=artifacts["features"],
            predictions=artifacts["predictions"],
            transactions=read_table("transactions"),
            metrics=artifacts["metrics"],
            importance=load_importance(settings.artifact_dir),
            report_dir=settings.report_dir,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"account_id": account_id, "report_path": str(path), "format": "markdown"}

