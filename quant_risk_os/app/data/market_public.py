from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.config import ensure_runtime_dirs
from app.data.catalog import provenance_payload

BINANCE_KLINES = "https://api.binance.com/api/v3/klines"
BINANCE_DEPTH = "https://api.binance.com/api/v3/depth"
DEFAULT_SYMBOLS = ("BTCUSDT", "ETHUSDT")


def load_market_bars(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    limit: int = 500,
    allow_download: bool = True,
    cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    settings = ensure_runtime_dirs()
    cache = cache_dir or settings.data_cache_dir
    cache.mkdir(parents=True, exist_ok=True)
    cache_path = cache / f"{symbol}_{interval}_klines.csv"
    sample_path = Path(__file__).resolve().parent / "samples" / f"{symbol.lower()}_{interval}_sample.csv"

    frame: pd.DataFrame | None = None
    origin = "real_public"
    source = "cache"

    if cache_path.exists():
        frame = pd.read_csv(cache_path)
        source = str(cache_path)
    elif allow_download:
        frame = _download_binance_klines(symbol, interval, limit)
        if frame is not None:
            frame.to_csv(cache_path, index=False)
            source = BINANCE_KLINES
    if frame is None and sample_path.exists():
        frame = pd.read_csv(sample_path)
        origin = str(frame.get("data_origin", pd.Series(["real_public_sample"])).iloc[0])
        source = str(sample_path)
    if frame is None:
        frame = _synthetic_ohlcv(symbol, n_rows=max(limit, 240), seed=abs(hash(symbol)) % 10_000)
        origin = "synthetic_schema_compatible"
        source = "in_memory_generator"

    frame = _normalize_bars(frame, symbol=symbol, origin=origin)
    meta = provenance_payload(
        "binance_public_klines",
        {
            "origin": origin,
            "source": source,
            "symbol": symbol,
            "interval": interval,
            "rows": int(len(frame)),
        },
    )
    return frame.reset_index(drop=True), meta


def load_order_book_snapshot(
    symbol: str = "BTCUSDT",
    depth_limit: int = 20,
    allow_download: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = None
    origin = "real_public"
    source = BINANCE_DEPTH
    if allow_download:
        raw = _download_binance_depth(symbol, depth_limit)
    if raw is None:
        raw = _synthetic_depth(symbol, depth_limit)
        origin = "synthetic_schema_compatible"
        source = "in_memory_generator"

    rows = []
    for level, (price, qty) in enumerate(raw.get("bids", []), start=1):
        rows.append({"side": "bid", "level": level, "price": float(price), "size": float(qty)})
    for level, (price, qty) in enumerate(raw.get("asks", []), start=1):
        rows.append({"side": "ask", "level": level, "price": float(price), "size": float(qty)})
    frame = pd.DataFrame(rows)
    frame["symbol"] = symbol
    frame["data_origin"] = origin
    meta = provenance_payload(
        "binance_public_depth",
        {
            "origin": origin,
            "source": source,
            "symbol": symbol,
            "levels": int(len(frame) // 2),
            "last_update_id": raw.get("lastUpdateId"),
        },
    )
    return frame, meta


def depth_to_microstructure(snapshot: pd.DataFrame) -> dict[str, float]:
    if snapshot.empty:
        return {
            "best_bid": 0.0,
            "best_ask": 0.0,
            "spread": 0.0,
            "mid_price": 0.0,
            "order_imbalance": 0.0,
            "depth_imbalance": 0.0,
            "bid_depth": 0.0,
            "ask_depth": 0.0,
        }
    bids = snapshot.loc[snapshot["side"] == "bid"].sort_values("level")
    asks = snapshot.loc[snapshot["side"] == "ask"].sort_values("level")
    best_bid = float(bids["price"].iloc[0]) if not bids.empty else 0.0
    best_ask = float(asks["price"].iloc[0]) if not asks.empty else 0.0
    bid_depth = float(bids["size"].sum())
    ask_depth = float(asks["size"].sum())
    bid_l1 = float(bids["size"].iloc[0]) if not bids.empty else 0.0
    ask_l1 = float(asks["size"].iloc[0]) if not asks.empty else 0.0
    mid = (best_bid + best_ask) / 2 if best_bid and best_ask else 0.0
    return {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread": max(0.0, best_ask - best_bid),
        "mid_price": mid,
        "order_imbalance": (bid_l1 - ask_l1) / (bid_l1 + ask_l1 + 1e-9),
        "depth_imbalance": (bid_depth - ask_depth) / (bid_depth + ask_depth + 1e-9),
        "bid_depth": bid_depth,
        "ask_depth": ask_depth,
    }


def _normalize_bars(frame: pd.DataFrame, symbol: str, origin: str) -> pd.DataFrame:
    df = frame.copy()
    rename = {
        "Open time": "timestamp",
        "open_time": "timestamp",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    if "timestamp" not in df.columns:
        raise ValueError("Market bars require a timestamp column.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    for col in ("open", "high", "low", "close", "volume"):
        if col not in df.columns:
            raise ValueError(f"Market bars missing {col}.")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp", "close"]).sort_values("timestamp")
    df["symbol"] = symbol
    df["venue"] = "binance_spot"
    df["data_origin"] = origin
    df["dataset_id"] = "binance_public_klines"
    return df[["timestamp", "symbol", "venue", "open", "high", "low", "close", "volume", "data_origin", "dataset_id"]]


def _download_binance_klines(symbol: str, interval: str, limit: int) -> pd.DataFrame | None:
    try:
        import urllib.parse
        import urllib.request
    except Exception:
        return None
    params = urllib.parse.urlencode({"symbol": symbol, "interval": interval, "limit": int(min(limit, 1000))})
    url = f"{BINANCE_KLINES}?{params}"
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, list) or not payload:
        return None
    rows = []
    for item in payload:
        rows.append(
            {
                "timestamp": pd.to_datetime(int(item[0]), unit="ms", utc=True),
                "open": float(item[1]),
                "high": float(item[2]),
                "low": float(item[3]),
                "close": float(item[4]),
                "volume": float(item[5]),
            }
        )
    return pd.DataFrame(rows)


def _download_binance_depth(symbol: str, depth_limit: int) -> dict[str, Any] | None:
    try:
        import urllib.parse
        import urllib.request
    except Exception:
        return None
    params = urllib.parse.urlencode({"symbol": symbol, "limit": int(min(depth_limit, 100))})
    url = f"{BINANCE_DEPTH}?{params}"
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return None


def _synthetic_ohlcv(symbol: str, n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2024-01-01", tz="UTC")
    timestamps = pd.date_range(start, periods=n_rows, freq="h")
    returns = rng.normal(0.0001, 0.012, size=n_rows)
    close = 40_000 * np.exp(np.cumsum(returns)) if "BTC" in symbol else 2_500 * np.exp(np.cumsum(returns))
    high = close * (1 + rng.uniform(0.0005, 0.008, size=n_rows))
    low = close * (1 - rng.uniform(0.0005, 0.008, size=n_rows))
    open_px = np.roll(close, 1)
    open_px[0] = close[0]
    volume = rng.lognormal(6.5, 0.4, size=n_rows)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def _synthetic_depth(symbol: str, depth_limit: int) -> dict[str, Any]:
    mid = 67_500.0 if "BTC" in symbol else 3_400.0
    bids = [[mid - i * 0.5, max(0.1, 4.0 / i)] for i in range(1, depth_limit + 1)]
    asks = [[mid + i * 0.5, max(0.1, 3.6 / i)] for i in range(1, depth_limit + 1)]
    return {"lastUpdateId": 0, "bids": bids, "asks": asks}
