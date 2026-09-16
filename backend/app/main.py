from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .core import build_engine_from_artifacts
from .models.schemas import AlertItem, MetricsResponse, PredictionResponse, TransactionInput
from .services.stream import InMemoryBroker, KafkaLikeBroker, StreamProcessor

logger = logging.getLogger("fraud.api")

engine = None
broker = None
processor = None
stream_backend = "inmemory"


def _make_broker():
    """Kafka when STREAM_MODE=kafka and a broker is reachable; otherwise the
    in-memory broker keeps the API functional regardless of infra state."""
    global stream_backend
    if settings.stream_mode.lower() == "kafka":
        try:
            broker = KafkaLikeBroker(settings.kafka_brokers, "raw_transactions")
            stream_backend = "kafka"
            logger.info("using Kafka broker at %s", settings.kafka_brokers)
            return broker
        except Exception as exc:
            logger.warning("kafka unavailable (%s); falling back to in-memory broker", exc)
    stream_backend = "inmemory"
    return InMemoryBroker()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, broker, processor
    engine, summary = build_engine_from_artifacts()
    broker = _make_broker()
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_engine():
    if engine is None:
        raise HTTPException(status_code=503, detail="engine not ready")
    return engine


def _require_stream():
    if broker is None or processor is None:
        raise HTTPException(status_code=503, detail="stream not ready")
    return broker, processor


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": engine is not None,
        "stream_mode": stream_backend,
        "feature_store": type(engine.feature_store).__name__ if engine else None,
        "stream": processor.status() if processor else {},
        "summary": getattr(app.state, "summary", {}),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: TransactionInput):
    result = _require_engine().score_transaction_payload(payload)
    return PredictionResponse(**{k: result[k] for k in PredictionResponse.model_fields})


@app.post("/predict/batch", response_model=List[PredictionResponse])
def predict_batch(payloads: List[TransactionInput]):
    _require_engine()
    return [
        PredictionResponse(**{k: result[k] for k in PredictionResponse.model_fields})
        for result in (engine.score_transaction_payload(payload) for payload in payloads)
    ]


@app.get("/alerts", response_model=List[AlertItem])
def alerts(limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)):
    return _require_engine().get_alerts(limit=limit, offset=offset)


@app.get("/alerts/{txn_id}")
def alert_detail(txn_id: str):
    alert = _require_engine().get_alert(txn_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="alert not found")
    return alert


@app.post("/alerts/{txn_id}/review", response_model=AlertItem)
def review_alert(txn_id: str, reviewed: bool = Query(True)):
    eng = _require_engine()
    if not eng.review_alert(txn_id, reviewed=reviewed):
        raise HTTPException(status_code=404, detail="alert not found")
    return AlertItem(**eng.get_alert(txn_id))


@app.get("/explain/{txn_id}")
def explain(txn_id: str):
    explanation = _require_engine().explain(txn_id)
    if explanation is None:
        raise HTTPException(status_code=404, detail="transaction not found")
    return explanation


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    return MetricsResponse(**_require_engine().get_metrics())


@app.get("/features/{card_id}")
def features(card_id: str):
    eng = _require_engine()
    key = f"card1:{card_id}"
    snapshot = eng.feature_store.snapshot(key, int(time.time()))
    return {
        "card_id": card_id,
        "key": key,
        "history_size": eng.feature_store.current_size(key),
        "snapshot": snapshot,
    }


@app.post("/simulate")
def simulate(payload: TransactionInput):
    broker_obj, processor_obj = _require_stream()
    body = payload.model_dump()
    if not body.get("transaction_id"):
        body["transaction_id"] = f"sim_{uuid.uuid4().hex[:16]}"
    broker_obj.publish("raw_transactions", body)
    return {"queued": True, "txn_id": body["transaction_id"]}
