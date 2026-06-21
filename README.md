<div align="center">

# 🌊 QuantRiskOS

**A Production-Style Financial Machine Learning Platform for Institutional Risk Research**

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg?style=flat&logo=FastAPI&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18.x-61DAFB.svg?style=flat&logo=React&logoColor=black)](https://reactjs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

*Synthetic market microstructure forecasting, graph-based suspicious network detection, and model governance—integrated into a unified, full-stack environment.*

[Features](#-features) • [Architecture](#-architecture) • [Tech Stack](#-tech-stack) • [Quick Start](#-quick-start) • [Compliance](#-compliance-notice)

</div>

---

> **Note**: The core modeling focuses rigorously on short-horizon Limit Order Book (LOB) behavior, fraud network topologies, feature attribution, monitoring, and auditability. The optional Analyst Assistant summarizes model outputs—such as metrics, SHAP values, and graph evidence—without making independent predictions.

## 🚀 Features

### 🏦 Fraud & Anomaly Detection
- **Synthetic Transactions**: Generates realistic synthetic transaction and LOB datasets.
- **Pattern Recognition**: Encodes complex fraud patterns (rapid fund movement, shared-device rings, merchant laundering, high-velocity accounts, circular flows).
- **NetworkX Graph Features**: Builds account-level topologies. Extracts PageRank, component sizes, fraud distances, and cycle indicators.
- **Robust Baselines**: Leverages Isolation Forests, Random Forests, XGBoost, and Logistic Regression with time-aware splitting.

### 📈 Microstructure Forecasting
- **DeepLOB Integration**: Classifies next-move limit order book behaviors using deep learning approaches (Conv1D + LSTM) where PyTorch is available, gracefully degrading to scikit-learn backups.
- **Performance Evaluation**: Comprehensive metrics spanning PR AUC, ROC AUC, precision/recall envelopes, and class calibration metrics.

### 🔍 Interpretability & Governance
- **Explainable AI (XAI)**: Native SHAP integration and permutation importance fallbacks.
- **Artifact Registry**: Tracks comprehensive metrics, thresholds, model cards, and case reports. Tracks local metadata implicitly.
- **React Dashboard**: End-to-end user interface providing analysts with summary layers and risk tables.

## 🏗 Architecture

QuantRiskOS is built as a complete, independent stack:

```mermaid
flowchart TD
    A[Synthetic Data Generators] -->|Fraud Labels / LOB Events| B(FastAPI + SQLAlchemy Service Layer)
    B --> C[Feature Engineering Pipeline]
    C -->|Network / Spatial / Spread / Imbalance| D{ML Pipelines}
    D -->|Logistic Regression / XGBoost| E[Baseline Models]
    D -->|DeepLOB / NetworkX| F[Advanced Models]
    E --> G[(Artifacts & Governance)]
    F --> G
    G -->|Metrics, Model Cards, Drift Checks| H[React Dashboard + Analyst Summary]
```

## 🛠 Tech Stack

- **Backend / Data Science**: Python 3.9+, FastAPI, SQLAlchemy, Pandas, NumPy, scikit-learn, NetworkX. *(Optional: XGBoost, PyTorch, PyTorch Geometric, SHAP, MLflow)*
- **Frontend**: React, Vite
- **Infrastructure**: Docker & Docker Compose, PostgreSQL (or SQLite fallback)

## 🚦 Quick Start

### 1. Environment Setup

Clone the repository and build the virtual environment:

```bash
git clone https://github.com/yourusername/QuantRiskOS.git
cd QuantRiskOS/quant_risk_os

python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r requirements.txt
```

> **Database Setup**: SQLite is configured by default. To scale up to PostgreSQL, copy `.env.example` to `.env` and set `DATABASE_URL`.

### 2. Generate Data & Train Models

Populate the database with a synthetic dataset of limit order events and transaction histories:

```bash
python scripts/seed_data.py --transactions 50000 --lob-events 20000
```

Train all the baseline and advanced models dynamically mapping top features:

```bash
python scripts/train_all.py
```

### 3. Start the Ecosystem

Start up the API server:

```bash
uvicorn app.main:app --reload --port 8000
```

*(Optional)* Start the entire backend ecosystem using Docker Compose:
```bash
cd ..
docker-compose up --build
```

Launch the Analyst Dashboard:

```bash
cd ../quant_risk_os/frontend  # or wherever frontend is located
npm install
npm run dev
```

Visit the dashboard at `http://localhost:5173`.

## 📜 Compliance Notice

This repository serves strictly as a **software scaffold** and **research example**. It does **not** provide investment, trading, or financial advice. Adopting these models for genuine market implementations mandates intensive checks addressing data licensing, exchange policies, regulatory compliance, risk calibration, and strict operational controls.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/yourusername/QuantRiskOS/issues). 

## ⚖️ License

Distributed under the MIT License. See `LICENSE` for more information.

