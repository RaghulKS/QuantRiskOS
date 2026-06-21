from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class GenerateDataResponse(BaseModel):
    status: str
    rows: dict[str, int]


class TrainResponse(BaseModel):
    status: str
    model_name: str
    metrics: dict[str, Any]
    artifact_paths: dict[str, str] = Field(default_factory=dict)


class RiskAccount(BaseModel):
    account_id: str
    risk_score: float
    risk_band: str
    is_fraud_observed: bool | None = None
    top_reason: str | None = None


class AccountRiskDetail(BaseModel):
    account_id: str
    risk_score: float
    threshold: float
    risk_band: str
    features: dict[str, float]
    graph_evidence: dict[str, Any]


class ExplanationResponse(BaseModel):
    account_id: str
    risk_score: float
    reason_codes: list[str]
    top_features: list[dict[str, float | str]]
    graph_evidence: dict[str, Any]
    narrative: str


class DriftResponse(BaseModel):
    status: str
    checks: dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    database: str
    transactions: int
    lob_events: int

