# QuantRiskOS

Full-stack financial ML service for **transaction/fraud risk** and **market/liquidity risk**.

The application lives in this directory. Root `README.md` is the project overview.

## Run

```bash
pip install -r requirements.txt
python scripts/seed_data.py --transactions 15000 --lob-events 8000
python scripts/ingest_real_data.py --offline
python scripts/train_all.py
uvicorn app.main:app --reload
```

Frontend: `cd frontend && npm install && npm run dev`

Tests: `pytest app/tests -q`

Docker (this folder): `docker compose -f docker_compose.yml up --build`

## Artifacts

Written to `artifacts/`:

- `fraud_metrics.json` / `fraud_predictions.csv` — account-network models
- `transaction_fraud_metrics.json` — ULB-style transaction models
- `market_metrics.json` / `market_dashboard.json` — vol/liquidity risk
- `lob_metrics.json` — synthetic book diagnostic
- `model_registry.json` — versions, origin, limitations
- `alerts.json` — ranked cross-domain alerts
- `benchmark_report.md` — `python scripts/benchmark_report.py`

All prediction files include `data_origin`. The platform does not execute trades.
