from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.config import ensure_runtime_dirs
from app.data.catalog import provenance_payload

ULB_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]
ULB_MIRRORS = [
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
    "https://www.openml.org/data/get_csv/1673544/phpKo8OWT",
]


def load_credit_card_fraud(
    n_rows: int | None = 8_000,
    seed: int = 42,
    allow_download: bool = True,
    cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the ULB credit-card fraud benchmark, or a clearly labeled fallback.

    Prefer order: local cache → public download → schema-compatible synthetic sample.
    The returned frame always includes `data_origin` and `dataset_id`.
    """
    settings = ensure_runtime_dirs()
    cache = cache_dir or settings.data_cache_dir
    cache.mkdir(parents=True, exist_ok=True)
    cache_path = cache / "creditcard.csv"
    sample_path = Path(__file__).resolve().parent / "samples" / "creditcard_sample.csv"

    frame: pd.DataFrame | None = None
    origin = "real_public"
    source = "cache"

    if cache_path.exists():
        frame = _read_ulb_csv(cache_path)
        source = str(cache_path)
    elif sample_path.exists():
        frame = _read_ulb_csv(sample_path)
        source = str(sample_path)
        origin = str(frame["data_origin"].iloc[0]) if "data_origin" in frame.columns else "real_public_sample"
    elif allow_download:
        frame = _download_ulb(cache_path)
        if frame is not None:
            source = "download:" + ULB_MIRRORS[0]

    if frame is None:
        frame = _synthetic_ulb_schema(n_rows=max(2_000, n_rows or 2_000), seed=seed)
        origin = "synthetic_schema_compatible"
        source = "in_memory_generator"

    frame = _normalize_ulb(frame)
    if n_rows is not None and len(frame) > n_rows:
        frame = _stratified_sample(frame, n_rows, seed)
    frame["dataset_id"] = "ulb_credit_card_fraud"
    frame["data_origin"] = origin
    frame["transaction_id"] = [f"ULB{i:08d}" for i in range(len(frame))]

    meta = provenance_payload(
        "ulb_credit_card_fraud",
        {
            "origin": origin,
            "source": source,
            "rows": int(len(frame)),
            "fraud_rate": float(frame["Class"].mean()),
            "graph_supported": False,
        },
    )
    return frame.reset_index(drop=True), meta


def engineer_transaction_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df["Time"] = pd.to_numeric(df["Time"], errors="coerce").fillna(0.0)
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(0.0)
    df["log_amount"] = np.log1p(df["Amount"].clip(lower=0.0))
    df["hour_of_day"] = (df["Time"] / 3600.0) % 24.0
    df["amount_z"] = (df["log_amount"] - df["log_amount"].mean()) / (df["log_amount"].std() + 1e-9)
    df["target"] = df["Class"].astype(int)
    keep = [
        col
        for col in [
            "transaction_id",
            "data_origin",
            "dataset_id",
            *ULB_COLUMNS,
            "log_amount",
            "hour_of_day",
            "amount_z",
            "target",
        ]
        if col in df.columns
    ]
    out = df[keep].copy()
    numeric = out.select_dtypes(include=[np.number]).columns
    out[numeric] = out[numeric].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out


def transaction_feature_columns() -> list[str]:
    return [f"V{i}" for i in range(1, 29)] + ["log_amount", "hour_of_day", "Amount", "amount_z"]


def _normalize_ulb(frame: pd.DataFrame) -> pd.DataFrame:
    rename = {col: col.strip() for col in frame.columns}
    df = frame.rename(columns=rename)
    if "Class" not in df.columns:
        for candidate in ("class", "is_fraud", "target"):
            if candidate in df.columns:
                df = df.rename(columns={candidate: "Class"})
                break
    missing = [col for col in ULB_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"ULB frame missing columns: {missing}")
    return df[ULB_COLUMNS].copy()


def _read_ulb_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def _download_ulb(cache_path: Path) -> pd.DataFrame | None:
    try:
        import urllib.request
    except Exception:
        return None
    for url in ULB_MIRRORS:
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                raw = response.read()
            df = pd.read_csv(io.BytesIO(raw))
            cache_path.write_bytes(raw)
            return df
        except Exception:
            continue
    return None


def _stratified_sample(frame: pd.DataFrame, n_rows: int, seed: int) -> pd.DataFrame:
    fraud = frame.loc[frame["Class"].astype(int) == 1]
    legit = frame.loc[frame["Class"].astype(int) == 0]
    n_fraud = min(len(fraud), max(40, int(n_rows * 0.08)))
    n_legit = min(len(legit), n_rows - n_fraud)
    sampled = pd.concat(
        [
            fraud.sample(n=n_fraud, random_state=seed) if n_fraud else fraud,
            legit.sample(n=n_legit, random_state=seed) if n_legit else legit,
        ],
        ignore_index=True,
    )
    return sampled.sort_values("Time").reset_index(drop=True)


def _synthetic_ulb_schema(n_rows: int, seed: int) -> pd.DataFrame:
    """Schema-compatible fallback used only when the public file cannot be fetched.

    Not a substitute for the ULB benchmark. Explicitly labeled synthetic.
    """
    rng = np.random.default_rng(seed)
    time = np.sort(rng.uniform(0, 172_800, size=n_rows))
    pca = rng.normal(0, 1, size=(n_rows, 28))
    amount = rng.lognormal(mean=3.2, sigma=1.1, size=n_rows)
    fraud = rng.random(n_rows) < 0.035
    pca[fraud, 0:4] += rng.normal(2.2, 0.6, size=(int(fraud.sum()), 4))
    amount[fraud] *= rng.uniform(1.5, 6.0, size=int(fraud.sum()))
    data = {"Time": time, "Amount": amount, "Class": fraud.astype(int)}
    for i in range(28):
        data[f"V{i + 1}"] = pca[:, i]
    return pd.DataFrame(data)
