from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .config import settings
from .models.schemas import TransactionInput
from .services.data import RawTransaction, build_baselines, build_risk_tables, dump_json, load_transactions, stratified_time_split
from .services.feature_store import InMemoryFeatureStore, RedisFeatureStore
from .services.features import FeatureEngineer
from .services.metrics import percentile, summarize_latencies
from .services.model import LinearFraudModel, best_f1_threshold, evaluate_model, train_fraud_model
from .services.storage import FraudRepository


class FraudEngine:
    def __init__(
        self,
        model: LinearFraudModel,
        feature_engineer: FeatureEngineer,
        repository: FraudRepository,
        feature_store: InMemoryFeatureStore | None = None,
    ) -> None:
        self.model = model
        self.feature_engineer = feature_engineer
        self.repository = repository
        self.feature_store = feature_store or InMemoryFeatureStore()
        self.latencies_ms: deque[float] = deque(maxlen=5000)
        self.score_history: deque[tuple[float, float]] = deque(maxlen=10000)
        self.total_processed = 0

    @staticmethod
    def _normalize_payload(payload: TransactionInput | dict[str, Any]) -> RawTransaction:
        if isinstance(payload, TransactionInput):
            data = payload.model_dump()
        else:
            data = dict(payload)
        txn_id = data.get("transaction_id") or data.get("txn_id") or f"txn_{int(time.time() * 1000)}"
        return RawTransaction(
            transaction_id=str(txn_id),
            transaction_amt=float(data["transaction_amt"]),
            card1=str(data["card1"]),
            card4=str(data.get("card4", "visa")),
            card6=str(data.get("card6", "credit")),
            addr1=int(data.get("addr1", 0)),
            addr2=int(data.get("addr2", 0)),
            p_emaildomain=str(data.get("p_emaildomain", "gmail.com")),
            product_cd=str(data.get("product_cd", "W")),
            device_type=str(data.get("device_type", "desktop")),
            device_info=str(data.get("device_info", "generic")),
            transaction_dt=int(data.get("transaction_dt", int(time.time()))),
            is_fraud=int(data.get("is_fraud", 0)),
        )

    def _feature_key(self, record: RawTransaction) -> str:
        return f"card1:{record.card1}"

    def score_transaction_payload(self, payload: TransactionInput | dict[str, Any]) -> Dict[str, Any]:
        record = self._normalize_payload(payload)
        start = time.perf_counter()
        features = self.feature_engineer.extract(record, self.feature_store)
        score = self.model.predict_one(features)
        is_flagged = score >= self.model.threshold
        shap_values = self.model.top_contributions(features, top_n=5) if is_flagged else []
        latency_ms = (time.perf_counter() - start) * 1000.0
        self.feature_store.update(self._feature_key(record), record.transaction_dt, record.transaction_amt, record.transaction_id)
        self.feature_store.update(f"email:{record.p_emaildomain}", record.transaction_dt, record.transaction_amt, record.transaction_id)
        self.feature_store.update(f"device:{record.device_type}", record.transaction_dt, record.transaction_amt, record.transaction_id)
        self.feature_store.update(f"product:{record.product_cd}", record.transaction_dt, record.transaction_amt, record.transaction_id)
        self.repository.upsert_transaction(
            record.transaction_id,
            payload=record.__dict__,
            features=features,
            fraud_score=score,
            is_flagged=is_flagged,
            inference_latency_ms=latency_ms,
        )
        if is_flagged:
            self.repository.insert_alert(record.transaction_id, score, self.model.threshold, shap_values)
        self.latencies_ms.append(latency_ms)
        self.score_history.append((time.time(), score))
        self.total_processed += 1
        return {
            "txn_id": record.transaction_id,
            "fraud_score": round(float(score), 6),
            "is_flagged": bool(is_flagged),
            "threshold_used": float(self.model.threshold),
            "inference_latency_ms": round(float(latency_ms), 3),
            "top_features": shap_values,
            "features": features,
        }

    def get_alerts(self, limit: int = 20, offset: int = 0) -> List[Dict[str, Any]]:
        return self.repository.list_alerts(limit=limit, offset=offset)

    def get_alert(self, txn_id: str) -> Optional[Dict[str, Any]]:
        return self.repository.get_alert(txn_id)

    def get_transaction(self, txn_id: str) -> Optional[Dict[str, Any]]:
        return self.repository.get_transaction(txn_id)

    def get_metrics(self) -> Dict[str, Any]:
        now = time.time()
        recent_scores = [score for ts, score in self.score_history if ts >= now - 3600]
        recent_processing = [ts for ts, _ in self.score_history if ts >= now - 60]
        latencies = list(self.latencies_ms)
        result = {
            "tps_1min": round(len(recent_processing) / 60.0, 3),
            "p50_latency_ms": round(percentile(latencies, 0.5), 3),
            "p99_latency_ms": round(percentile(latencies, 0.99), 3),
            "fraud_rate_1h": round(sum(1 for score in recent_scores if score >= self.model.threshold) / max(1, len(recent_scores)), 6),
            "total_processed": self.total_processed,
        }
        self.repository.record_metrics(
            result["tps_1min"],
            result["p50_latency_ms"],
            result["p99_latency_ms"],
            result["fraud_rate_1h"],
            result["total_processed"],
        )
        return result

    def explain(self, txn_id: str) -> Optional[Dict[str, Any]]:
        alert = self.get_alert(txn_id)
        transaction = self.get_transaction(txn_id)
        if not transaction:
            return None
        return {
            "txn_id": txn_id,
            "fraud_score": transaction["fraud_score"],
            "is_flagged": bool(transaction["is_flagged"]),
            "threshold_used": self.model.threshold,
            "top_features": alert["shap_top_features"] if alert else [],
            "features": transaction["features_json"],
        }


def build_engine_from_artifacts() -> tuple[FraudEngine, Dict[str, Any]]:
    artifact_dir = settings.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "fraud_model.pkl"
    metadata_path = artifact_dir / "fraud_metadata.json"
    dataset = load_transactions(settings.dataset_path)
    train, val, test = stratified_time_split(dataset)
    risk_tables = build_risk_tables(train)
    baselines = build_baselines(train)
    dump_json(artifact_dir / "risk_tables.json", risk_tables)
    dump_json(artifact_dir / "baselines.json", baselines)
    repository = FraudRepository(Path(settings.database_url.replace("sqlite:///", "")))
    feature_engineer = FeatureEngineer(risk_tables=risk_tables, baselines=baselines)

    if model_path.exists():
        model = LinearFraudModel.load(model_path)
    else:
        model = _train_and_persist_model(train, val, test, feature_engineer, artifact_dir, model_path, metadata_path)
    feature_store = _make_feature_store()
    engine = FraudEngine(model=model, feature_engineer=feature_engineer, repository=repository, feature_store=feature_store)
    summary = {
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "threshold": model.threshold,
    }
    return engine, summary


def _make_feature_store() -> InMemoryFeatureStore:
    if settings.feature_store_backend.lower() == "redis":
        try:
            return RedisFeatureStore(settings.redis_url)
        except Exception:
            return InMemoryFeatureStore()
    return InMemoryFeatureStore()


def _train_and_persist_model(
    train: List[RawTransaction],
    val: List[RawTransaction],
    test: List[RawTransaction],
    feature_engineer: FeatureEngineer,
    artifact_dir: Path,
    model_path: Path,
    metadata_path: Path,
) -> LinearFraudModel:
    from .services.feature_store import InMemoryFeatureStore

    store = InMemoryFeatureStore()
    feature_names = feature_engineer.explainable_names()

    def build_matrix(rows: List[RawTransaction], store: InMemoryFeatureStore) -> tuple[list[list[float]], list[int]]:
        X: list[list[float]] = []
        y: list[int] = []
        for row in rows:
            features = feature_engineer.extract(row, store)
            X.append([float(features[name]) for name in feature_names])
            y.append(int(row.is_fraud))
            store.update(f"card1:{row.card1}", row.transaction_dt, row.transaction_amt, row.transaction_id)
            store.update(f"email:{row.p_emaildomain}", row.transaction_dt, row.transaction_amt, row.transaction_id)
            store.update(f"device:{row.device_type}", row.transaction_dt, row.transaction_amt, row.transaction_id)
            store.update(f"product:{row.product_cd}", row.transaction_dt, row.transaction_amt, row.transaction_id)
        return X, y

    train_X, train_y = build_matrix(train, store)
    val_X, val_y = build_matrix(val, store)
    test_X, test_y = build_matrix(test, store)
    train_arr = np.asarray(train_X, dtype=float)
    val_arr = np.asarray(val_X, dtype=float)
    test_arr = np.asarray(test_X, dtype=float)
    train_y_arr = np.asarray(train_y, dtype=int)
    val_y_arr = np.asarray(val_y, dtype=int)
    test_y_arr = np.asarray(test_y, dtype=int)
    model = train_fraud_model(train_arr, train_y_arr, feature_names=feature_names)
    val_scores = model.predict_proba(val_arr)
    threshold, best_f1 = best_f1_threshold(val_y_arr, val_scores)
    model.threshold = threshold
    val_metrics = evaluate_model(model, val_arr, val_y_arr, threshold=threshold)
    test_metrics = evaluate_model(model, test_arr, test_y_arr, threshold=threshold)
    model.metadata.update(
        {
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_f1": val_metrics["f1"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
            "test_f1": test_metrics["f1"],
            "best_val_f1": best_f1,
        }
    )
    model.save(model_path)
    metadata_path.write_text(json.dumps(model.metadata, indent=2), encoding="utf-8")
    return model
