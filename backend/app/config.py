from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1]


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "development")
    artifact_dir: Path = Path(os.getenv("ARTIFACT_DIR", str(BACKEND_ROOT / "artifacts")))
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{BACKEND_ROOT / 'artifacts' / 'fraud.db'}")
    kafka_brokers: str = os.getenv("KAFKA_BROKERS", "localhost:9092")
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    model_threshold: float = float(os.getenv("MODEL_THRESHOLD", "0.52"))
    stream_mode: str = os.getenv("STREAM_MODE", "inmemory")
    feature_store_backend: str = os.getenv("FEATURE_STORE", "memory")
    dataset_path: Path = Path(os.getenv("DATASET_PATH", str(BACKEND_ROOT / "data" / "raw" / "train_transaction.csv")))
    train_rows: int = int(os.getenv("TRAIN_ROWS", "200000"))
    synthetic_rows: int = int(os.getenv("SYNTHETIC_ROWS", "20000"))
    # Kaggle IEEE-CIS TransactionDT is seconds since 2017-12-01, not unix epoch.
    # The CSV loader adds this reference so temporal features (hour/night/weekday)
    # are computed from real wall-clock time. Synthetic data already uses unix time.
    dt_reference: int = int(os.getenv("DT_REFERENCE", "1512086400"))
    warm_start: bool = _env_flag("WARM_START", True)
    metrics_flush_seconds: float = float(os.getenv("METRICS_FLUSH_SECONDS", "60"))
    top_features_n: int = int(os.getenv("TOP_FEATURES_N", "5"))


settings = Settings()
