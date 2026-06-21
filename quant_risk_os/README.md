# QuantRiskOS

QuantRiskOS is a production-style financial machine learning platform for institutional risk research. It combines synthetic market microstructure forecasting, graph-based suspicious network detection, and model governance into one runnable full-stack project.

This is not a stock price predictor. The core modeling work is about short-horizon limit order book behavior, fraud network risk, feature attribution, monitoring, and auditability. The optional analyst assistant only summarizes computed model outputs, metrics, SHAP/permutation values, and graph evidence. It does not make predictions.

## Architecture

```text
Synthetic data generators
  |-- customers/accounts/merchants/devices/transactions/fraud labels/cases
  |-- synthetic 10-level limit order book events
        |
        v
FastAPI + SQLAlchemy service layer
  |-- SQLite fallback by default
  |-- PostgreSQL via DATABASE_URL
        |
        v
Feature engineering
  |-- fraud velocity, amount, device, merchant, graph, location features
  |-- LOB spread, microprice, imbalance, volatility, future movement labels
        |
        v
ML pipelines
  |-- logistic regression baseline
  |-- random forest or XGBoost fraud model
  |-- isolation forest anomaly model
  |-- DeepLOB-inspired Conv1D + LSTM when PyTorch is available
  |-- NetworkX graph-risk fallback when PyTorch Geometric is unavailable
        |
        v
Artifacts and governance
  |-- model metrics, thresholds, predictions, registry metadata
  |-- drift checks and markdown audit reports
        |
        v
React dashboard + analyst summary layer
```

## Features

- Generates realistic synthetic transaction and limit order book datasets.
- Encodes fraud patterns such as rapid fund movement, shared-device fraud rings, merchant laundering clusters, high-velocity accounts, new-account bursts, circular flows, risky locations, and abnormal amounts.
- Builds account-level graph features with NetworkX, including PageRank, clustering, component size, fraud distance, shared-device counts, and cycle indicators.
- Trains fraud baseline and advanced models with time-aware splits.
- Trains a LOB next-move classifier using a DeepLOB-inspired model when PyTorch is present, with a scikit-learn fallback.
- Evaluates accuracy, precision, recall, F1, ROC AUC, PR AUC, confusion matrix, recall at fixed FPR, calibration, threshold tuning, fraud cost, ablation, and microstructure backtests.
- Produces feature importance, SHAP when available, permutation fallback, reason codes, graph evidence, model cards, and case reports.
- Tracks local model registry metadata when MLflow is unavailable.
- Serves a FastAPI API and a simple React dashboard.

## Tech Stack

Python, FastAPI, SQLAlchemy, pandas, numpy, scikit-learn, NetworkX, PostgreSQL or SQLite, optional XGBoost, optional PyTorch, optional PyTorch Geometric, optional SHAP, optional MLflow, React, Docker, and pytest.

## Setup

```bash
cd quant_risk_os
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

SQLite is used automatically when `DATABASE_URL` is not set. To use PostgreSQL, copy `.env.example` and set `DATABASE_URL`.

```bash
copy .env.example .env
```

## Run Locally

Generate demo data:

```bash
python scripts/seed_data.py --transactions 50000 --lob-events 20000
```

Train all models:

```bash
python scripts/train_all.py
```

Start the API:

```bash
uvicorn app.main:app --reload
```

Run the API and PostgreSQL with Docker:

```bash
docker compose -f docker_compose.yml up --build
```

Start the dashboard:

```bash
cd frontend
npm install
npm run dev
```

If a locked-down Windows shell blocks Vite's dev dependency optimizer, use the production preview path:

```bash
npm run build
npm run preview
```

## API Examples

```bash
curl http://127.0.0.1:8000/health
curl -X POST "http://127.0.0.1:8000/data/generate?transactions=50000&lob_events=20000"
curl -X POST http://127.0.0.1:8000/train/fraud
curl -X POST http://127.0.0.1:8000/train/lob
curl http://127.0.0.1:8000/risk/accounts
curl http://127.0.0.1:8000/explain/account/A000001
curl http://127.0.0.1:8000/metrics/models
curl http://127.0.0.1:8000/monitoring/drift
curl http://127.0.0.1:8000/reports/account/A000001
```

## Modeling Methodology

Fraud risk is framed as account-level suspicious activity detection. Transaction histories are transformed into velocity, amount, merchant, location, device, and graph features. The pipeline compares a logistic regression baseline with a stronger tree model and an isolation forest anomaly score. Graph features are ablated to show whether network evidence improves detection.

Market microstructure forecasting is framed as a short-horizon LOB next-move classification task. Synthetic 10-level books produce spread, depth, imbalance, microprice, realized volatility, liquidity shock, and forward movement labels. A DeepLOB-inspired neural architecture is used when PyTorch is installed; otherwise, a scikit-learn model trains on engineered LOB features.

## Evaluation Methodology

The fraud pipeline uses time-aware account splits based on each account's last transaction timestamp. Metrics include ROC AUC, PR AUC, F1, calibration, threshold tuning, recall at fixed false-positive rate, confusion matrix, cost-weighted fraud evaluation, and tabular-only versus tabular-plus-graph ablation.

The LOB pipeline evaluates next-move classification metrics and runs a simple signal backtest with transaction costs and slippage to avoid presenting accuracy as trading performance.

## Artifacts

Generated artifacts are written to `artifacts/`:

- `fraud_model.joblib`
- `fraud_predictions.csv`
- `fraud_metrics.json`
- `lob_model.joblib` or `lob_torch_model.pt`
- `lob_metrics.json`
- `model_registry.json`
- `reports/account_<id>.md`

## Dashboard

The dashboard shows summary cards, top flagged accounts, model metric comparisons, graph evidence, explanations, drift monitoring, and report export links. It uses mocked fallback data if the FastAPI service is not running, and live API data when available.

Screenshot placeholders:

- `docs/screenshots/dashboard.png`
- `docs/screenshots/account-risk.png`
- `docs/screenshots/model-governance.png`

## Resume Bullet

Built QuantRiskOS, a full-stack institutional risk ML platform combining synthetic limit order book forecasting, graph-based fraud detection, model explainability, drift monitoring, audit reports, FastAPI services, and a React dashboard.

## Future Improvements

- Add a real feature store and streaming ingestion.
- Replace synthetic data with privacy-safe sampled institution data.
- Add full PyTorch Geometric graph neural network training for heterogeneous transaction graphs.
- Integrate MLflow model promotion gates in CI.
- Add model risk management approval workflows and richer analyst work queues.
