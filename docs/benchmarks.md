# Benchmarks

All numbers below are measured on a single Windows laptop (no GPU), on the
**synthetic fallback dataset**, with the default in-memory adapters
(`FEATURE_STORE=memory`, `STREAM_MODE=inmemory`, SQLite audit store). The
`XGBoostFraudModel` backend was active. Replace these rows with your own
measurements after running the commands.

## How to reproduce

```bash
cd backend
python -m app.scripts.train_model        # trains + writes fraud_metadata.json
python -m app.scripts.benchmark \
    --limit 3000 \
    --stream-rows 5000 \
    --http http://127.0.0.1:8000         # --http is optional; needs a running API
```

## Model quality (held-out test split, synthetic data)

| Metric | Value |
|---|---:|
| ROC AUC | 0.816 |
| PR AUC | 0.468 |
| F1 @ tuned threshold | 0.461 |
| Selected threshold (best-F1 on validation) | 0.615 |
| Backend | XGBoost (300 trees, `scale_pos_weight` auto) |

On synthetic data these numbers are bounded by the label-generation process
(~5–8% fraud, deliberate noise). Dropping the real IEEE-CIS
`train_transaction.csv` into `backend/data/raw/` and retraining is the
intended path to the >0.90 target the design plan describes.

## Scoring latency (in-process `FraudEngine.score_transaction_payload`, n=3000)

| Percentile | Latency |
|---|---:|
| P50 | 2.7 ms |
| P95 | 13.6 ms |
| P99 | 33.9 ms |

The P95/P99 tail is dominated by SHAP `TreeExplainer` runs on the ~14% of
transactions that are flagged and therefore explained. The sub-100 ms P99
target holds. The `shap.TreeExplainer` is constructed and exercised once at
startup (`FraudEngine.prewarm`), so no request pays the multi-second build cost.

## Stream throughput (end-to-end, single consumer)

| Harness | Rows | Elapsed | Throughput |
|---|---:|---:|---:|
| `simulate_stream --limit 5000` (fresh process) | 5000 | 31.4 s | ~159 TPS |
| `benchmark --stream-rows 5000` (store pre-warmed) | 5000 | 52.4 s | ~95 TPS |

This is **single-process end-to-end**: feature extraction → XGBoost inference →
SHAP explanation for every flag → one durable audit-store commit per
transaction. It is intentionally not the same number as the "10k+ TPS producer"
claim in the design plan — that figure describes the *ingest* side (publishing
JSON messages to a Kafka topic in a tight loop with batching/lz4, which easily
reaches thousands/sec), not the *ML-scoring* side.

To go past ~100–160 TPS end-to-end you scale the consumer horizontally:
`raw_transactions` is partitioned (the design uses 3 partitions), and one
`StreamProcessor` per partition / consumer-group member multiplies throughput
linearly. That is the whole reason Kafka (not a single REST endpoint) sits in
front of the scorer. The in-memory broker here is a single-threaded
illustration of the same consumer pattern, and its ceiling is the Python ML
work above, not the broker.

## Over-the-wire `/predict` latency (FastAPI + HTTP, n=1500)

| Percentile | Latency |
|---|---:|
| P50 | 6.3 ms |
| P95 | 16.4 ms |
| P99 | 41.8 ms |

The extra few ms over the in-process path is FastAPI request/response handling
and HTTP round-trip. P99 stays well under the 100 ms authorization budget. The
low flag rate in this run (11/1500) reflects mostly-legitimate live traffic, so
the tail is dominated by the 11 SHAP explanations.
