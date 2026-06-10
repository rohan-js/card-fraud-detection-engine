# Benchmarks

Run these after training the model and starting the API.

## Model training

```bash
cd backend
python -m app.scripts.train_model
```

The script writes `backend/artifacts/fraud_metadata.json` with validation and held-out test metrics.

Current synthetic fallback baseline from this workspace:

| Metric | Value |
|---|---:|
| Validation ROC AUC | 0.796 |
| Validation PR AUC | 0.532 |
| Validation F1 | 0.523 |
| Test ROC AUC | 0.777 |
| Test PR AUC | 0.429 |
| Test F1 | 0.489 |
| Selected threshold | 0.655 |

## Stream throughput

```bash
cd backend
python -m app.scripts.simulate_stream --limit 5000
```

Record the reported `throughput_tps` value in this file after running on your machine.

Current local smoke result:

| Rows | Seconds | Throughput |
|---:|---:|---:|
| 100 | 0.52 | 192.19 TPS |

## API latency

Start the API:

```bash
cd backend
uvicorn app.main:app --reload
```

Then call `POST /predict` repeatedly and record P50/P99 values from `GET /metrics`.
