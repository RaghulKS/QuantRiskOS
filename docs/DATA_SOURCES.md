# Data sources

Every frame QuantRiskOS writes includes `data_origin` and `dataset_id`. The catalog is served at `GET /data/catalog`.

## Transaction / fraud

### ULB Credit Card Fraud — `real_public`

- Anonymized European card transactions (PCA features V1–V28, Time, Amount, Class).
- Standard public benchmark; no account/merchant/device IDs, so **no graph and no GNN**.
- Mirrors attempted at ingest: TensorFlow public CSV, OpenML `1597`.
- Cached under `data/cache/creditcard.csv` when download succeeds.

### Account-network generator — `synthetic`

- In-process transfers with labeled motifs (shared-device rings, circular flows, velocity bursts).
- Exists because real public card data cannot support entity-graph analytics.
- GraphSAGE is trained **only** on this dataset.

## Market / liquidity

### Binance public klines and depth — `real_public`

- REST ` /api/v3/klines` and `/api/v3/depth` (no API key for these public endpoints).
- Used for realized/Parkinson volatility, Amihud-style illiquidity, high-low spread, imbalance, and short-horizon vol-spike labels.
- Depth is a **snapshot**, not a full historical L2 replay.

### Synthetic 10-level LOB — `synthetic`

- Used to exercise DeepLOB-style sequence models when historical depth is unavailable.
- Next-move labels are constructed from simulated mid-price paths.

## Fallback

If a download fails (CI, air-gapped laptop), loaders emit `synthetic_schema_compatible` data with the same columns and refuse to silently relabel it as real.
