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
    confidence: float | None = None
    model_version: str | None = None
    data_origin: str | None = None


class ExplanationResponse(BaseModel):
    account_id: str
    risk_score: float
    reason_codes: list[str]
    top_features: list[dict[str, float | str]]
    graph_evidence: dict[str, Any]
    narrative: str


class AccountHistoryItem(BaseModel):
    transaction_id: str
    timestamp: str
    amount: float
    merchant_id: str | None = None
    location: str | None = None
    channel: str | None = None
    is_fraud: bool = False


class AccountRiskDetail(BaseModel):
    account_id: str
    risk_score: float
    threshold: float
    risk_band: str
    confidence: float | None = None
    model_version: str | None = None
    data_origin: str | None = None
    features: dict[str, float]
    graph_evidence: dict[str, Any]
    history: list[AccountHistoryItem] = Field(default_factory=list)


class DriftResponse(BaseModel):
    status: str
    checks: dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    database: str
    transactions: int
    lob_events: int
    market_bars: int = 0
    model_version: str = "v2"
    domains: list[str] = Field(default_factory=lambda: ["transaction_fraud", "market_liquidity"])


class AlertItem(BaseModel):
    alert_id: str
    domain: str
    entity_id: str
    entity_type: str
    risk_score: float
    risk_band: str
    confidence: float
    model_version: str
    data_origin: str
    reason: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    status: str
    dataset_id: str
    origin: str
    rows: int
    details: dict[str, Any] = Field(default_factory=dict)

