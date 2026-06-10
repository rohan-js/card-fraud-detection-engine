# Card Fraud Detection Engine

Real-time card fraud detection demo with a streaming simulator, velocity/risk feature engineering, model training, FastAPI inference, alert storage, and a React dashboard.

## Implemented Stack

- Backend: FastAPI, Pydantic, NumPy
- Model: XGBoost/SHAP when installed, pure-NumPy fallback when not installed
- Stream path: in-memory Kafka-like broker by default, optional `confluent-kafka` adapter
- Feature store: Redis-style in-memory sorted-window store by default
- Storage: SQLite audit store by default, with Docker Compose Postgres provided for local infra parity
- Frontend: React, Vite, Recharts

## Quick Start

Train the model and start the API:

```bash
cd backend
python -m app.scripts.train_model
uvicorn app.main:app --reload
```

Start the dashboard:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL and click **Score sample transaction** to generate predictions and alerts.

## Data

Place the Kaggle IEEE-CIS `train_transaction.csv` file at:

```text
backend/data/raw/train_transaction.csv
```

If the file is absent, the training script generates a synthetic dataset with the same core feature contract so the project remains runnable.

## API

- `POST /predict` scores one transaction and returns top feature contributions when flagged.
- `POST /predict/batch` scores multiple transactions.
- `GET /alerts` returns recent fraud alerts.
- `GET /alerts/{txn_id}` returns alert detail.
- `GET /explain/{txn_id}` returns stored explanation data.
- `GET /metrics` returns live TPS, latency, fraud rate, and total processed.
- `GET /features/{card_id}` returns current velocity state for a card.
- `GET /health` reports startup/model status.

## Local Infra

```bash
docker compose up -d
```

This starts Kafka, Redis, and Postgres-compatible services for development. The code defaults to local in-process adapters so the API can run even before external services are wired in.

To use Redis for velocity windows after starting Docker Compose:

```bash
cd backend
FEATURE_STORE=redis uvicorn app.main:app --reload
```

## Benchmark Commands

```bash
cd backend
python -m app.scripts.simulate_stream --limit 5000
```

The benchmark output reports processed rows, elapsed seconds, and observed throughput.
