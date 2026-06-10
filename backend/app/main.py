from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query

from .config import settings
from .core import build_engine_from_artifacts
from .models.schemas import AlertItem, MetricsResponse, PredictionResponse, TransactionInput
from .services.stream import InMemoryBroker, StreamProcessor


engine = None
broker = None
processor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, broker, processor
    engine, summary = build_engine_from_artifacts()
    broker = InMemoryBroker()
    processor = StreamProcessor(engine=engine, broker=broker)
    processor.start()
    app.state.engine = engine
    app.state.summary = summary
    app.state.processor = processor
    app.state.broker = broker
    yield
    if processor:
        processor.stop()


app = FastAPI(title="Card Fraud Detection Engine", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": engine is not None,
        "stream_mode": settings.stream_mode,
        "summary": getattr(app.state, "summary", {}),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: TransactionInput):
    if engine is None:
        raise HTTPException(status_code=503, detail="engine not ready")
    result = engine.score_transaction_payload(payload)
    return PredictionResponse(**{k: result[k] for k in PredictionResponse.model_fields})


@app.post("/predict/batch")
def predict_batch(payloads: List[TransactionInput]):
    if engine is None:
        raise HTTPException(status_code=503, detail="engine not ready")
    return [engine.score_transaction_payload(payload) for payload in payloads]


@app.get("/alerts")
def alerts(limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)):
    if engine is None:
        raise HTTPException(status_code=503, detail="engine not ready")
    return engine.get_alerts(limit=limit, offset=offset)


@app.get("/alerts/{txn_id}")
def alert_detail(txn_id: str):
    if engine is None:
        raise HTTPException(status_code=503, detail="engine not ready")
    alert = engine.get_alert(txn_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="alert not found")
    return alert


@app.get("/explain/{txn_id}")
def explain(txn_id: str):
    if engine is None:
        raise HTTPException(status_code=503, detail="engine not ready")
    explanation = engine.explain(txn_id)
    if explanation is None:
        raise HTTPException(status_code=404, detail="transaction not found")
    return explanation


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    if engine is None:
        raise HTTPException(status_code=503, detail="engine not ready")
    result = engine.get_metrics()
    return MetricsResponse(**result)


@app.get("/features/{card_id}")
def features(card_id: str):
    if engine is None:
        raise HTTPException(status_code=503, detail="engine not ready")
    key = f"card1:{card_id}"
    snapshot = engine.feature_store.snapshot(key, int(time.time()))
    return {
        "card_id": card_id,
        "key": key,
        "history_size": engine.feature_store.current_size(key),
        "snapshot": snapshot,
    }


@app.post("/simulate")
def simulate(payload: TransactionInput):
    if broker is None or processor is None:
        raise HTTPException(status_code=503, detail="stream not ready")
    body = payload.model_dump()
    broker.publish("raw_transactions", body)
    return {"queued": True, "txn_id": body.get("transaction_id")}
