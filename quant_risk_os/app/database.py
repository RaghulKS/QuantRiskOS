from __future__ import annotations

from collections.abc import Generator

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import ensure_runtime_dirs, get_settings


class Base(DeclarativeBase):
    pass


settings = ensure_runtime_dirs()
connect_args = {"check_same_thread": False} if settings.is_sqlite else {}
engine: Engine = create_engine(settings.database_url, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db(drop_existing: bool = False) -> None:
    from app import models  # noqa: F401

    if drop_existing:
        Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


def table_exists(table_name: str) -> bool:
    return inspect(engine).has_table(table_name)


def count_rows(table_name: str) -> int:
    if not table_exists(table_name):
        return 0
    with engine.connect() as conn:
        return int(conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar_one())


def read_table(table_name: str) -> pd.DataFrame:
    if not table_exists(table_name):
        return pd.DataFrame()
    with engine.connect() as conn:
        return pd.read_sql_query(text(f"SELECT * FROM {table_name}"), conn)


def write_dataframe(df: pd.DataFrame, table_name: str, if_exists: str = "append") -> int:
    if df.empty:
        return 0
    df.to_sql(table_name, engine, if_exists=if_exists, index=False)
    return len(df)

