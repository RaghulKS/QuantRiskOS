"""Public dataset loaders with explicit real vs synthetic provenance."""

from app.data.catalog import DATASET_CATALOG, get_dataset_record
from app.data.fraud_ulb import load_credit_card_fraud
from app.data.market_public import load_market_bars, load_order_book_snapshot

__all__ = [
    "DATASET_CATALOG",
    "get_dataset_record",
    "load_credit_card_fraud",
    "load_market_bars",
    "load_order_book_snapshot",
]
