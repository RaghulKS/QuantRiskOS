from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_health_and_catalog_endpoints() -> None:
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert "transaction_fraud" in payload["domains"]

    catalog = client.get("/data/catalog")
    assert catalog.status_code == 200
    datasets = catalog.json()["datasets"]
    assert any(item["dataset_id"] == "ulb_credit_card_fraud" for item in datasets)
    assert any(item["origin"] == "synthetic" for item in datasets)


def test_alerts_and_market_untrained_are_safe() -> None:
    client = TestClient(app)
    alerts = client.get("/alerts")
    assert alerts.status_code == 200
    market = client.get("/market/state")
    assert market.status_code == 200
    assert market.json()["does_not_execute_trades"] is True
