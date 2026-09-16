from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

try:
    import psycopg  # type: ignore
    from psycopg.rows import dict_row  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    psycopg = None
    dict_row = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_sqlite_path(database_url: str) -> Path:
    return Path(database_url.replace("sqlite:///", ""))


class FraudRepository:
    """SQLite audit store. The single connection is shared across the API
    threadpool and the stream-processor thread, so every operation holds a
    re-entrant lock."""

    def __init__(self, database_path: Path) -> None:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(database_path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute("PRAGMA temp_store=MEMORY")
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._create_tables()

    @contextmanager
    def atomic(self) -> Iterator[None]:
        """Batch the writes of one scored transaction into a single commit.

        Also makes the transaction upsert + alert insert atomic: a scored
        transaction is never persisted without its alert (or vice versa)."""
        with self._lock:
            self._tx_depth += 1
            try:
                yield
            finally:
                self._tx_depth -= 1
                if self._tx_depth == 0:
                    self.connection.commit()

    def _create_tables(self) -> None:
        with self._lock, self.connection:
            cursor = self.connection.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS transactions (
                    txn_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    fraud_score REAL NOT NULL,
                    is_flagged INTEGER NOT NULL,
                    processed_at TEXT NOT NULL,
                    inference_latency_ms REAL NOT NULL
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS fraud_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    txn_id TEXT NOT NULL UNIQUE,
                    fraud_score REAL NOT NULL,
                    threshold_at_time REAL NOT NULL,
                    shap_top_features TEXT NOT NULL,
                    alerted_at TEXT NOT NULL,
                    reviewed INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS model_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    tps_1min REAL NOT NULL,
                    p50_latency_ms REAL NOT NULL,
                    p99_latency_ms REAL NOT NULL,
                    fraud_rate_1h REAL NOT NULL,
                    total_processed INTEGER NOT NULL
                )
                """
            )

    def upsert_transaction(
        self,
        txn_id: str,
        payload: Dict[str, Any],
        features: Dict[str, Any],
        fraud_score: float,
        is_flagged: bool,
        inference_latency_ms: float,
    ) -> None:
        with self._lock:
            self.connection.execute(
                """
                INSERT INTO transactions (txn_id, payload_json, features_json, fraud_score, is_flagged, processed_at, inference_latency_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(txn_id) DO UPDATE SET
                    payload_json=excluded.payload_json,
                    features_json=excluded.features_json,
                    fraud_score=excluded.fraud_score,
                    is_flagged=excluded.is_flagged,
                    processed_at=excluded.processed_at,
                    inference_latency_ms=excluded.inference_latency_ms
                """,
                (
                    txn_id,
                    json.dumps(payload),
                    json.dumps(features),
                    float(fraud_score),
                    int(is_flagged),
                    _utc_now(),
                    float(inference_latency_ms),
                ),
            )
            self._maybe_commit()

    def _maybe_commit(self) -> None:
        if self._tx_depth == 0:
            self.connection.commit()

    def insert_alert(self, txn_id: str, fraud_score: float, threshold_at_time: float, shap_top_features: List[Dict[str, Any]]) -> None:
        with self._lock:
            self.connection.execute(
                """
                INSERT INTO fraud_alerts (txn_id, fraud_score, threshold_at_time, shap_top_features, alerted_at, reviewed)
                VALUES (?, ?, ?, ?, ?, 0)
                ON CONFLICT(txn_id) DO UPDATE SET
                    fraud_score=excluded.fraud_score,
                    threshold_at_time=excluded.threshold_at_time,
                    shap_top_features=excluded.shap_top_features,
                    alerted_at=excluded.alerted_at
                """,
                (
                    txn_id,
                    float(fraud_score),
                    float(threshold_at_time),
                    json.dumps(shap_top_features),
                    _utc_now(),
                ),
            )
            self._maybe_commit()

    def mark_alert_reviewed(self, txn_id: str, reviewed: bool = True) -> bool:
        with self._lock:
            cursor = self.connection.execute(
                "UPDATE fraud_alerts SET reviewed = ? WHERE txn_id = ?",
                (int(reviewed), txn_id),
            )
            self._maybe_commit()
            return cursor.rowcount > 0

    def record_metrics(self, tps_1min: float, p50_latency_ms: float, p99_latency_ms: float, fraud_rate_1h: float, total_processed: int) -> None:
        with self._lock:
            self.connection.execute(
                """
                INSERT INTO model_metrics (recorded_at, tps_1min, p50_latency_ms, p99_latency_ms, fraud_rate_1h, total_processed)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (_utc_now(), float(tps_1min), float(p50_latency_ms), float(p99_latency_ms), float(fraud_rate_1h), int(total_processed)),
            )
            self._maybe_commit()

    def list_alerts(self, limit: int = 20, offset: int = 0) -> List[Dict[str, Any]]:
        with self._lock:
            cursor = self.connection.execute(
                """
                SELECT id, txn_id, fraud_score, threshold_at_time, alerted_at, reviewed
                FROM fraud_alerts
                ORDER BY alerted_at DESC
                LIMIT ? OFFSET ?
                """,
                (int(limit), int(offset)),
            )
            return [dict(row) for row in cursor.fetchall()]

    def get_alert(self, txn_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            cursor = self.connection.execute(
                "SELECT id, txn_id, fraud_score, threshold_at_time, shap_top_features, alerted_at, reviewed FROM fraud_alerts WHERE txn_id = ?",
                (txn_id,),
            )
            row = cursor.fetchone()
        if row is None:
            return None
        payload = dict(row)
        payload["shap_top_features"] = json.loads(payload["shap_top_features"])
        return payload

    def get_transaction(self, txn_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            cursor = self.connection.execute(
                "SELECT * FROM transactions WHERE txn_id = ?",
                (txn_id,),
            )
            row = cursor.fetchone()
        if row is None:
            return None
        payload = dict(row)
        payload["payload_json"] = json.loads(payload["payload_json"])
        payload["features_json"] = json.loads(payload["features_json"])
        return payload

    def latest_metrics(self) -> Dict[str, Any]:
        with self._lock:
            cursor = self.connection.execute(
                """
                SELECT tps_1min, p50_latency_ms, p99_latency_ms, fraud_rate_1h, total_processed
                FROM model_metrics
                ORDER BY recorded_at DESC
                LIMIT 1
                """
            )
            row = cursor.fetchone()
        if row is None:
            return {
                "tps_1min": 0.0,
                "p50_latency_ms": 0.0,
                "p99_latency_ms": 0.0,
                "fraud_rate_1h": 0.0,
                "total_processed": 0,
            }
        return dict(row)

    def close(self) -> None:
        with self._lock:
            self.connection.close()


class PostgresRepository:
    """PostgreSQL audit store with the same schema and public interface as
    FraudRepository, so DATABASE_URL can switch between them."""

    def __init__(self, database_url: str, connection: Any = None) -> None:
        if connection is None:
            if psycopg is None:
                raise RuntimeError("psycopg is not installed")
            connection = psycopg.connect(database_url, row_factory=dict_row, autocommit=True)
        self.connection = connection
        self._lock = threading.RLock()
        self._create_tables()

    @contextmanager
    def atomic(self) -> Iterator[None]:
        # Postgres autocommit persists each statement; provide a uniform
        # context so callers write identically for SQLite and Postgres.
        with self._lock:
            yield

    def _create_tables(self) -> None:
        with self._lock:
            with self.connection.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS transactions (
                        txn_id TEXT PRIMARY KEY,
                        payload_json JSONB NOT NULL,
                        features_json JSONB NOT NULL,
                        fraud_score DOUBLE PRECISION NOT NULL,
                        is_flagged BOOLEAN NOT NULL,
                        processed_at TEXT NOT NULL,
                        inference_latency_ms DOUBLE PRECISION NOT NULL
                    )
                    """
                )
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS fraud_alerts (
                        id SERIAL PRIMARY KEY,
                        txn_id TEXT NOT NULL UNIQUE,
                        fraud_score DOUBLE PRECISION NOT NULL,
                        threshold_at_time DOUBLE PRECISION NOT NULL,
                        shap_top_features JSONB NOT NULL,
                        alerted_at TEXT NOT NULL,
                        reviewed BOOLEAN NOT NULL DEFAULT FALSE
                    )
                    """
                )
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS model_metrics (
                        id SERIAL PRIMARY KEY,
                        recorded_at TEXT NOT NULL,
                        tps_1min DOUBLE PRECISION NOT NULL,
                        p50_latency_ms DOUBLE PRECISION NOT NULL,
                        p99_latency_ms DOUBLE PRECISION NOT NULL,
                        fraud_rate_1h DOUBLE PRECISION NOT NULL,
                        total_processed BIGINT NOT NULL
                    )
                    """
                )

    @staticmethod
    def _jsonb(value: Any) -> Any:
        return psycopg.types.json.Jsonb(value) if psycopg is not None else json.dumps(value)

    def upsert_transaction(
        self,
        txn_id: str,
        payload: Dict[str, Any],
        features: Dict[str, Any],
        fraud_score: float,
        is_flagged: bool,
        inference_latency_ms: float,
    ) -> None:
        with self._lock:
            with self.connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO transactions (txn_id, payload_json, features_json, fraud_score, is_flagged, processed_at, inference_latency_ms)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(txn_id) DO UPDATE SET
                        payload_json=EXCLUDED.payload_json,
                        features_json=EXCLUDED.features_json,
                        fraud_score=EXCLUDED.fraud_score,
                        is_flagged=EXCLUDED.is_flagged,
                        processed_at=EXCLUDED.processed_at,
                        inference_latency_ms=EXCLUDED.inference_latency_ms
                    """,
                    (
                        txn_id,
                        self._jsonb(payload),
                        self._jsonb(features),
                        float(fraud_score),
                        bool(is_flagged),
                        _utc_now(),
                        float(inference_latency_ms),
                    ),
                )

    def insert_alert(self, txn_id: str, fraud_score: float, threshold_at_time: float, shap_top_features: List[Dict[str, Any]]) -> None:
        with self._lock:
            with self.connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO fraud_alerts (txn_id, fraud_score, threshold_at_time, shap_top_features, alerted_at, reviewed)
                    VALUES (%s, %s, %s, %s, %s, FALSE)
                    ON CONFLICT(txn_id) DO UPDATE SET
                        fraud_score=EXCLUDED.fraud_score,
                        threshold_at_time=EXCLUDED.threshold_at_time,
                        shap_top_features=EXCLUDED.shap_top_features,
                        alerted_at=EXCLUDED.alerted_at
                    """,
                    (
                        txn_id,
                        float(fraud_score),
                        float(threshold_at_time),
                        self._jsonb(shap_top_features),
                        _utc_now(),
                    ),
                )

    def mark_alert_reviewed(self, txn_id: str, reviewed: bool = True) -> bool:
        with self._lock:
            with self.connection.cursor() as cursor:
                cursor.execute(
                    "UPDATE fraud_alerts SET reviewed = %s WHERE txn_id = %s",
                    (bool(reviewed), txn_id),
                )
                return cursor.rowcount > 0

    def record_metrics(self, tps_1min: float, p50_latency_ms: float, p99_latency_ms: float, fraud_rate_1h: float, total_processed: int) -> None:
        with self._lock:
            with self.connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO model_metrics (recorded_at, tps_1min, p50_latency_ms, p99_latency_ms, fraud_rate_1h, total_processed)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (_utc_now(), float(tps_1min), float(p50_latency_ms), float(p99_latency_ms), float(fraud_rate_1h), int(total_processed)),
                )

    def list_alerts(self, limit: int = 20, offset: int = 0) -> List[Dict[str, Any]]:
        with self._lock:
            with self.connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT id, txn_id, fraud_score, threshold_at_time, alerted_at, reviewed
                    FROM fraud_alerts
                    ORDER BY alerted_at DESC
                    LIMIT %s OFFSET %s
                    """,
                    (int(limit), int(offset)),
                )
                return [dict(row) for row in cursor.fetchall()]

    def get_alert(self, txn_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self.connection.cursor() as cursor:
                cursor.execute(
                    "SELECT id, txn_id, fraud_score, threshold_at_time, shap_top_features, alerted_at, reviewed FROM fraud_alerts WHERE txn_id = %s",
                    (txn_id,),
                )
                row = cursor.fetchone()
        if row is None:
            return None
        payload = dict(row)
        if isinstance(payload["shap_top_features"], str):
            payload["shap_top_features"] = json.loads(payload["shap_top_features"])
        return payload

    def get_transaction(self, txn_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self.connection.cursor() as cursor:
                cursor.execute("SELECT * FROM transactions WHERE txn_id = %s", (txn_id,))
                row = cursor.fetchone()
        if row is None:
            return None
        payload = dict(row)
        for column in ("payload_json", "features_json"):
            if isinstance(payload[column], str):
                payload[column] = json.loads(payload[column])
        return payload

    def latest_metrics(self) -> Dict[str, Any]:
        with self._lock:
            with self.connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT tps_1min, p50_latency_ms, p99_latency_ms, fraud_rate_1h, total_processed
                    FROM model_metrics
                    ORDER BY recorded_at DESC
                    LIMIT 1
                    """
                )
                row = cursor.fetchone()
        if row is None:
            return {
                "tps_1min": 0.0,
                "p50_latency_ms": 0.0,
                "p99_latency_ms": 0.0,
                "fraud_rate_1h": 0.0,
                "total_processed": 0,
            }
        return dict(row)

    def close(self) -> None:
        with self._lock:
            self.connection.close()


def build_repository(database_url: str):
    """Factory: sqlite:///... -> FraudRepository, postgresql://... -> PostgresRepository."""
    if database_url.startswith("postgresql://") or database_url.startswith("postgres://"):
        return PostgresRepository(database_url)
    if database_url.startswith("sqlite"):
        return FraudRepository(_parse_sqlite_path(database_url))
    raise ValueError(f"unsupported DATABASE_URL scheme: {database_url!r}")
