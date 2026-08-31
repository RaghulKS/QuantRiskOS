# Methodology

## Domain A — transaction / fraud risk

Account-level pipeline (synthetic graph dataset):

1. Split accounts by last-transaction time.
2. Fit merchant/location rates and known-fraud node sets on the **training window only**.
3. Engineer velocity, amount, device, and NetworkX graph features.
4. Fit logistic baseline, tree/boosting model, Isolation Forest, and optional GraphSAGE.
5. Calibrate tree scores (isotonic/sigmoid), optimize threshold on assumed review cost vs missed-fraud loss.
6. Report ROC-AUC, PR-AUC, recall at fixed FPR, Brier, subgroup and temporal stability, graph ablation.

Transaction-level pipeline (ULB public benchmark):

1. Time-ordered split on `Time`.
2. Tabular + anomaly models only. GNN is disabled because the dataset has no entity graph.
3. Same calibration, cost threshold, and subgroup (amount tercile) reporting.

## Domain B — market / liquidity risk

1. Load public OHLCV (Binance klines when reachable).
2. Features at time *t* use only information available at *t* (lags, rolling vol, illiquidity).
3. Labels: subsequent realized-vol spike, liquidity-stress (wide range), left-tail return indicator.
4. Expanding-window walk-forward evaluation.
5. Stress scenarios rescale current vol/spread/illiquidity; they are **not** simulated trading PnL.
6. LOB sequence model remains a synthetic diagnostic.

## What is not modeled

- Order routing or execution
- Portfolio PnL or paper-trading track records
- Regulatory SAR filing
- Live exchange connectivity beyond public REST snapshots
