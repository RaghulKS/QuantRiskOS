<div align="center">

# QuantRiskOS

**Financial ML for fraud risk, market/liquidity stress, anomaly detection, and model governance**

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61DAFB.svg)](https://reactjs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Calibrated probability of abnormal *financial behavior* — not a trading bot, not a PnL engine, and not investment advice.

</div>

QuantRiskOS is a full-stack research platform with two coherent risk domains:

1. **Transaction / fraud risk** — detect abnormal payment behavior early, rank alerts, and attach evidence a risk analyst can investigate.
2. **Market / liquidity risk** — quantify deteriorating volatility and liquidity state, score abnormal market conditions, and run stress scenarios.

The previous synthetic fraud + limit-order-book scaffold is preserved where it is useful (account graphs, 10-level book sequence models). Public datasets are now first-class, and every artifact is labeled **real_public** or **synthetic**.

## What this is

| Capability | Status |
|---|---|
| Interpretable baselines (logistic) | Yes |
| Gradient boosting (XGBoost) with RF fallback | Yes |
| Isolation Forest anomaly scores | Yes |
| Temporal / lag features and time-aware splits | Yes |
| Graph features (PageRank, cycles, fraud distance) | Yes, on the **graph-capable** dataset |
| GraphSAGE GNN | Only when PyG is installed **and** the dataset has an account graph |
| Probability calibration + uncertainty | Yes |
| Cost-sensitive threshold optimization | Yes |
| Walk-forward market validation | Yes |
| Ranked alerts, explanations, registry, drift (incl. PSI) | Yes |
| Trade execution / live PnL | **No. Never claimed.** |

## Data (real vs synthetic)

See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

| Dataset | Domain | Origin | Graph? |
|---|---|---|---|
| ULB Credit Card Fraud (OpenML / public mirrors) | Transaction fraud | **real_public** | No — GNN is not applied |
| QuantRiskOS account-network generator | Transaction fraud | **synthetic** | Yes — rings, cycles, shared devices |
| Binance public klines + depth snapshots | Market / liquidity | **real_public** | No |
| Synthetic 10-level LOB | Market microstructure diagnostic | **synthetic** | No |

If a public download is blocked, loaders fall back to a schema-compatible generator and set `data_origin=synthetic_schema_compatible`. CI uses that path so tests do not depend on the network.

## Architecture

```text
Public + synthetic pipelines (explicit provenance)
        |
        v
Feature engineering (leakage-safe train-window statistics)
        |
        +-- Domain A: transaction/fraud
        |     logistic | XGBoost/RF | IsolationForest | graph/GNN
        |     calibration | cost threshold | subgroup & temporal stability
        |
        +-- Domain B: market/liquidity
              vol/liquidity state | spread/depth/imbalance
              walk-forward vol-spike model | stress scenarios
        |
        v
Artifacts + JSON model registry + drift/PSI
        |
        v
FastAPI  +  React analyst console (alerts, evidence, market state, governance)
```

## Quick start

```bash
cd quant_risk_os
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/seed_data.py --transactions 15000 --lob-events 8000
python scripts/ingest_real_data.py --offline
python scripts/train_all.py
python scripts/benchmark_report.py

uvicorn app.main:app --reload --port 8000
```

Dashboard:

```bash
cd quant_risk_os/frontend
npm install
npm run dev
```

Docker (API + Postgres):

```bash
docker compose up --build
```

## Validation

**Fraud:** ROC-AUC, PR-AUC, recall at 1/5/10% FPR, cost-sensitive net value, Brier/calibration bins, subgroup (amount) and temporal-bucket stability.

**Market:** expanding-window walk-forward, calibration, tail-event score lift, stress-test outputs. Short-horizon labels are *constructed* from subsequent realized volatility — documented, not hidden.

Leakage controls: time-ordered splits; merchant/location rates and known-fraud graph distance fitted on the training window only.

## API surface

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | DB + row counts + model version |
| GET | `/data/catalog` | Provenance catalog |
| POST | `/data/generate` | Synthetic account network + LOB |
| POST | `/data/ingest/fraud` | ULB-style public fraud file |
| POST | `/data/ingest/market` | Binance klines |
| POST | `/train/fraud` | Account-graph fraud models |
| POST | `/train/fraud/transactions` | Transaction-level public benchmark |
| POST | `/train/lob` | Synthetic LOB sequence model |
| POST | `/train/market` | Market vol/liquidity risk |
| GET | `/risk/accounts` | Ranked account alerts |
| GET | `/risk/account/{id}` | Features, graph, history |
| GET | `/alerts` | Cross-domain ranked alerts |
| GET | `/market/state` | Vol/liquidity dashboard |
| GET | `/registry` | Model registry + datasets |
| GET | `/monitoring/drift` | Feature/score/PSI drift |
| GET | `/explain/account/{id}` | Reason codes + attribution |

## Compliance

Research software. Not investment, trading, credit, or compliance advice. Public market data is used under exchange terms for research. Do not deploy without independent model-risk review, data licensing, and operational controls.

## License

MIT. See `LICENSE`.
