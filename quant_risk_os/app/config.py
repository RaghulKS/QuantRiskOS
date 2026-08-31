from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    app_env: str = "local"
    database_url: str = "sqlite:///./quant_risk_os.db"
    artifact_dir: Path = Path("artifacts")
    report_dir: Path = Path("artifacts/reports")
    data_cache_dir: Path = Path("data/cache")
    default_transaction_count: int = 50_000
    default_lob_event_count: int = 20_000
    default_market_bars: int = 500
    risk_threshold: float = 0.65
    fraud_review_cost: float = 12.0
    fraud_loss: float = 350.0
    enable_analyst_assistant: bool = True
    model_version: str = "v2"

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    _load_dotenv()
    return Settings(
        app_env=os.getenv("APP_ENV", "local"),
        database_url=os.getenv("DATABASE_URL", "sqlite:///./quant_risk_os.db"),
        artifact_dir=Path(os.getenv("ARTIFACT_DIR", "artifacts")),
        report_dir=Path(os.getenv("REPORT_DIR", "artifacts/reports")),
        data_cache_dir=Path(os.getenv("DATA_CACHE_DIR", "data/cache")),
        default_transaction_count=int(os.getenv("DEFAULT_TRANSACTION_COUNT", "50000")),
        default_lob_event_count=int(os.getenv("DEFAULT_LOB_EVENT_COUNT", "20000")),
        default_market_bars=int(os.getenv("DEFAULT_MARKET_BARS", "500")),
        risk_threshold=float(os.getenv("RISK_THRESHOLD", "0.65")),
        fraud_review_cost=float(os.getenv("FRAUD_REVIEW_COST", "12")),
        fraud_loss=float(os.getenv("FRAUD_LOSS", "350")),
        enable_analyst_assistant=os.getenv("ENABLE_ANALYST_ASSISTANT", "true").lower()
        in {"true", "1", "yes"},
        model_version=os.getenv("MODEL_VERSION", "v2"),
    )


def ensure_runtime_dirs() -> Settings:
    settings = get_settings()
    settings.artifact_dir.mkdir(parents=True, exist_ok=True)
    settings.report_dir.mkdir(parents=True, exist_ok=True)
    settings.data_cache_dir.mkdir(parents=True, exist_ok=True)
    return settings

