from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import data, explain, health, reports, risk, train
from app.database import init_db


def create_app() -> FastAPI:
    app = FastAPI(
        title="QuantRiskOS",
        description="Institutional-style financial ML risk, microstructure, and governance platform.",
        version="0.1.0",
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

    @app.on_event("startup")
    def _startup() -> None:
        init_db(drop_existing=False)

    return app


app = create_app()

