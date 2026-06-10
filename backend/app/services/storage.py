from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FraudRepository:
    def __init__(self, database_path: Path) -> None:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(database_path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute("PRAGMA temp_store=MEMORY")
        self._create_tables()

    def _create_tables(self) -> None:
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
        self.connection.commit()

    def upsert_transaction(
        self,
        txn_id: str,
        payload: Dict[str, Any],
        features: Dict[str, Any],
        fraud_score: float,
        is_flagged: bool,
        inference_latency_ms: float,
    ) -> None:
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
            """
            ,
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
        self.connection.commit()

    def insert_alert(self, txn_id: str, fraud_score: float, threshold_at_time: float, shap_top_features: List[Dict[str, Any]]) -> None:
        self.connection.execute(
            """
            INSERT INTO fraud_alerts (txn_id, fraud_score, threshold_at_time, shap_top_features, alerted_at, reviewed)
            VALUES (?, ?, ?, ?, ?, 0)
            ON CONFLICT(txn_id) DO UPDATE SET
                fraud_score=excluded.fraud_score,
                threshold_at_time=excluded.threshold_at_time,
                shap_top_features=excluded.shap_top_features,
                alerted_at=excluded.alerted_at
            """
            ,
            (
                txn_id,
                float(fraud_score),
                float(threshold_at_time),
                json.dumps(shap_top_features),
                _utc_now(),
            ),
        )
        self.connection.commit()

    def record_metrics(self, tps_1min: float, p50_latency_ms: float, p99_latency_ms: float, fraud_rate_1h: float, total_processed: int) -> None:
        self.connection.execute(
            """
            INSERT INTO model_metrics (recorded_at, tps_1min, p50_latency_ms, p99_latency_ms, fraud_rate_1h, total_processed)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (_utc_now(), float(tps_1min), float(p50_latency_ms), float(p99_latency_ms), float(fraud_rate_1h), int(total_processed)),
        )
        self.connection.commit()

    def list_alerts(self, limit: int = 20, offset: int = 0) -> List[Dict[str, Any]]:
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
