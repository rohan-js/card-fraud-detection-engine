from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    transaction_id: Optional[str] = None
    transaction_amt: float = Field(..., gt=0)
    card1: str
    card4: str = "visa"
    card6: str = "credit"
    addr1: int = 0
    addr2: int = 0
    p_emaildomain: str = "gmail.com"
    product_cd: str = "W"
    device_type: str = "desktop"
    device_info: str = "generic"
    transaction_dt: Optional[int] = None


class PredictionResponse(BaseModel):
    txn_id: str
    fraud_score: float
    is_flagged: bool
    threshold_used: float
    inference_latency_ms: float
    top_features: List[Dict[str, Any]] = []


class AlertItem(BaseModel):
    id: int
    txn_id: str
    fraud_score: float
    threshold_at_time: float
    alerted_at: str
    reviewed: bool


class MetricsResponse(BaseModel):
    tps_1min: float
    p50_latency_ms: float
    p99_latency_ms: float
    fraud_rate_1h: float
    total_processed: int
