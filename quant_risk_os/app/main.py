from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import alerts, data, explain, health, market, reports, risk, train
from app.database import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db(drop_existing=False)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="QuantRiskOS",
        description=(
            "Financial ML platform for transaction/fraud risk and market/liquidity risk: "
            "anomaly detection, temporal validation, graph analytics, calibrated scores, "
            "and model governance. Does not execute trades or report live PnL."
        ),
        version="2.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(data.router)
    app.include_router(train.router)
    app.include_router(risk.router)
    app.include_router(explain.router)
    app.include_router(reports.router)
    app.include_router(alerts.router)
    app.include_router(market.router)
    return app


app = create_app()
