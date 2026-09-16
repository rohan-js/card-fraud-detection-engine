# Card Fraud Detection Engine

Real-time card fraud detection demo: a streaming transaction simulator,
velocity/geo/risk feature engineering with a time-bounded feature store, XGBoost
inference with SHAP explanations, FastAPI serving, a durable audit store, and a
React dashboard.

## Design

```
Producer ──▶ Stream (Kafka / in-memory) ──▶ Consumer
                                              ├─▶ Feature store (Redis / in-memory): velocity windows
                                              ├─▶ Feature engineering (29 features)
                                              ├─▶ Model (XGBoost / NumPy logistic fallback)
                                              ├─▶ SHAP top-k contributions (flagged only)
                                              ├─▶ Audit store (SQLite / PostgreSQL)
                                              └─▶ Alert topics + FastAPI  ──▶ React dashboard
```

Every external dependency has an in-process fallback, so the whole system runs
with no infrastructure at all. See the [architecture](docs/architecture.md).

## Quick start

```bash
cd backend
pip install -r requirements.txt   # numpy/fastapi are enough for the linear fallback
python -m app.scripts.train_model # trains XGBoost if installed, else NumPy logistic
uvicorn app.main:app --reload      # http://127.0.0.1:8000

cd ../frontend
npm install
npm run dev                        # http://localhost:5173
```

Open the dashboard and click **Score sample transaction** to generate
predictions, alerts, and SHAP explanations.

## Data

Place the Kaggle IEEE-CIS `train_transaction.csv` at
`backend/data/raw/train_transaction.csv`. When it is present, the loader
converts `TransactionDT` from the Kaggle reference epoch to unix time (see
`DT_REFERENCE`) so temporal features are correct. When it is absent, a seeded
synthetic generator produces a stream with the same feature contract —
including card-testing bursts, so the velocity features carry real signal. The
project is fully runnable either way.

## Configuration

All via environment variables (see `backend/.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `FEATURE_STORE` | `memory` | `memory` or `redis` (velocity windows) |
| `STREAM_MODE` | `inmemory` | `inmemory` or `kafka` (falls back if broker unreachable) |
| `DATABASE_URL` | `sqlite:///artifacts/fraud.db` | `sqlite://` or `postgresql://` audit store |
| `MODEL_BACKEND` | `auto` | `auto`/`xgboost`/`linear` |
| `TRAIN_ROWS` | `200000` | cap on rows loaded from a real CSV (`0` = all) |
| `SYNTHETIC_ROWS` | `20000` | rows for the synthetic fallback |
| `WARM_START` | `1` | seed velocity windows from recent training history |
| `DT_REFERENCE` | `1512086400` | Kaggle TransactionDT epoch offset |
| `METRICS_FLUSH_SECONDS` | `60` | throttle for persisting metric snapshots |

## API

| Method | Path | Notes |
|---|---|---|
| `POST` | `/predict` | Score one transaction; returns top SHAP features when flagged |
| `POST` | `/predict/batch` | Score many; same response contract per item |
| `GET` | `/alerts` | Paginated recent alerts |
| `GET` | `/alerts/{txn_id}` | Alert detail incl. SHAP explanation |
| `POST` | `/alerts/{txn_id}/review` | Acknowledge / un-acknowledge an alert |
| `GET` | `/explain/{txn_id}` | Stored explanation for any scored transaction |
| `GET` | `/metrics` | Live TPS, P50/P99 latency, fraud rate, total processed |
| `GET` | `/features/{card_id}` | Current velocity state for a card (debug) |
| `POST` | `/simulate` | Enqueue a transaction onto the stream |
| `GET` | `/health` | Model/stream/feature-store status + dataset summary |

## Local infra

```bash
docker compose up -d                       # Kafka + Redis + Postgres (dev parity)
docker compose --profile full up --build   # + containerized backend (on Redis/Postgres) + dashboard
```

`--profile full` builds both Dockerfiles and wires the backend to Redis feature
store and the Postgres audit store. Plain `up -d` starts only the infra so you
can run the API on your host.

## Testing & benchmarking

```bash
cd backend
python -m unittest discover -s backend/tests        # run from repo root
python -m app.scripts.benchmark --limit 3000 --stream-rows 5000
```

Benchmark summary (single laptop, synthetic data, XGBoost — full detail in
[docs/benchmarks.md](docs/benchmarks.md)):

| Metric | Value |
|---|---:|
| Held-out ROC AUC / PR AUC / F1 | 0.816 / 0.468 / 0.461 |
| `/predict` latency (in-process) P50 / P99 | 2.7 ms / 33.9 ms |
| `/predict` latency (over HTTP) P50 / P99 | 6.3 ms / 41.8 ms |
| End-to-end single-consumer throughput | ~95–160 TPS |
| Producer-side ingest into Kafka | thousands/s (see benchmarks) |

## License

MIT
