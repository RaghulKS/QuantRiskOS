from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Customer(Base):
    __tablename__ = "customers"

    customer_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    segment: Mapped[str] = mapped_column(String(32))
    home_location: Mapped[str] = mapped_column(String(64))
    risk_tier: Mapped[str] = mapped_column(String(16))


class Account(Base):
    __tablename__ = "accounts"

    account_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    customer_id: Mapped[str] = mapped_column(String(32), index=True)
    opened_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    account_type: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))
    base_risk_score: Mapped[float] = mapped_column(Float)


class Merchant(Base):
    __tablename__ = "merchants"

    merchant_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    category: Mapped[str] = mapped_column(String(64))
    location: Mapped[str] = mapped_column(String(64))
    base_risk: Mapped[float] = mapped_column(Float)


class Device(Base):
    __tablename__ = "devices"

    device_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    device_type: Mapped[str] = mapped_column(String(32))
    first_seen_at: Mapped[datetime] = mapped_column(DateTime)
    risk_score: Mapped[float] = mapped_column(Float)


class Transaction(Base):
    __tablename__ = "transactions"

    transaction_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    sender_account_id: Mapped[str] = mapped_column(String(32), index=True)
    receiver_account_id: Mapped[str] = mapped_column(String(32), index=True)
    merchant_id: Mapped[str] = mapped_column(String(32), index=True)
    device_id: Mapped[str] = mapped_column(String(32), index=True)
    amount: Mapped[float] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(8))
    location: Mapped[str] = mapped_column(String(64), index=True)
    channel: Mapped[str] = mapped_column(String(32))
    account_age_days: Mapped[int] = mapped_column(Integer)
    is_fraud: Mapped[bool] = mapped_column(Boolean, index=True)
    pattern: Mapped[str] = mapped_column(String(64), default="legitimate")


class LimitOrderBookEvent(Base):
    __tablename__ = "limit_order_book_events"

    event_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    symbol: Mapped[str] = mapped_column(String(16), index=True)
    bid_price_1: Mapped[float] = mapped_column(Float)
    bid_size_1: Mapped[float] = mapped_column(Float)
    ask_price_1: Mapped[float] = mapped_column(Float)
    ask_size_1: Mapped[float] = mapped_column(Float)
    bid_price_2: Mapped[float] = mapped_column(Float)
    bid_size_2: Mapped[float] = mapped_column(Float)
    ask_price_2: Mapped[float] = mapped_column(Float)
    ask_size_2: Mapped[float] = mapped_column(Float)
    bid_price_3: Mapped[float] = mapped_column(Float)
    bid_size_3: Mapped[float] = mapped_column(Float)
    ask_price_3: Mapped[float] = mapped_column(Float)
    ask_size_3: Mapped[float] = mapped_column(Float)
    bid_price_4: Mapped[float] = mapped_column(Float)
    bid_size_4: Mapped[float] = mapped_column(Float)
    ask_price_4: Mapped[float] = mapped_column(Float)
    ask_size_4: Mapped[float] = mapped_column(Float)
    bid_price_5: Mapped[float] = mapped_column(Float)
    bid_size_5: Mapped[float] = mapped_column(Float)
    ask_price_5: Mapped[float] = mapped_column(Float)
    ask_size_5: Mapped[float] = mapped_column(Float)
    bid_price_6: Mapped[float] = mapped_column(Float)
    bid_size_6: Mapped[float] = mapped_column(Float)
    ask_price_6: Mapped[float] = mapped_column(Float)
    ask_size_6: Mapped[float] = mapped_column(Float)
    bid_price_7: Mapped[float] = mapped_column(Float)
    bid_size_7: Mapped[float] = mapped_column(Float)
    ask_price_7: Mapped[float] = mapped_column(Float)
    ask_size_7: Mapped[float] = mapped_column(Float)
    bid_price_8: Mapped[float] = mapped_column(Float)
    bid_size_8: Mapped[float] = mapped_column(Float)
    ask_price_8: Mapped[float] = mapped_column(Float)
    ask_size_8: Mapped[float] = mapped_column(Float)
    bid_price_9: Mapped[float] = mapped_column(Float)
    bid_size_9: Mapped[float] = mapped_column(Float)
    ask_price_9: Mapped[float] = mapped_column(Float)
    ask_size_9: Mapped[float] = mapped_column(Float)
    bid_price_10: Mapped[float] = mapped_column(Float)
    bid_size_10: Mapped[float] = mapped_column(Float)
    ask_price_10: Mapped[float] = mapped_column(Float)
    ask_size_10: Mapped[float] = mapped_column(Float)
    spread: Mapped[float] = mapped_column(Float)
    mid_price: Mapped[float] = mapped_column(Float)
    order_imbalance: Mapped[float] = mapped_column(Float)
    depth_imbalance: Mapped[float] = mapped_column(Float)
    microprice: Mapped[float] = mapped_column(Float)
    realized_volatility: Mapped[float] = mapped_column(Float)
    short_horizon_return: Mapped[float] = mapped_column(Float)
    liquidity_shock_label: Mapped[int] = mapped_column(Integer)
    next_move_label: Mapped[str] = mapped_column(String(8))


class FraudLabel(Base):
    __tablename__ = "fraud_labels"

    label_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    transaction_id: Mapped[str] = mapped_column(String(32), index=True)
    account_id: Mapped[str] = mapped_column(String(32), index=True)
    is_fraud: Mapped[bool] = mapped_column(Boolean, index=True)
    pattern: Mapped[str] = mapped_column(String(64))
    label_confidence: Mapped[float] = mapped_column(Float)


class CaseOutcome(Base):
    __tablename__ = "case_outcomes"

    case_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    account_id: Mapped[str] = mapped_column(String(32), index=True)
    opened_at: Mapped[datetime] = mapped_column(DateTime)
    status: Mapped[str] = mapped_column(String(32))
    analyst_decision: Mapped[str] = mapped_column(String(64))
    loss_amount: Mapped[float] = mapped_column(Float)
    notes: Mapped[str] = mapped_column(Text)


class MarketBar(Base):
    __tablename__ = "market_bars"

    bar_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    venue: Mapped[str] = mapped_column(String(32))
    open: Mapped[float] = mapped_column(Float)
    high: Mapped[float] = mapped_column(Float)
    low: Mapped[float] = mapped_column(Float)
    close: Mapped[float] = mapped_column(Float)
    volume: Mapped[float] = mapped_column(Float)
    data_origin: Mapped[str] = mapped_column(String(64), default="real_public")
    dataset_id: Mapped[str] = mapped_column(String(64), default="binance_public_klines")
