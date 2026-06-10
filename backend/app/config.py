from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1]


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
    train_rows: int = int(os.getenv("TRAIN_ROWS", "6000"))


settings = Settings()
