# Architecture

```mermaid
flowchart LR
    Producer["Synthetic / IEEE-CIS Producer"] --> Stream["Stream: Kafka (STREAM_MODE=kafka) or in-memory broker"]
    Stream --> Consumer["StreamProcessor (consumer loop)"]
    Consumer --> FeatureStore["Feature store: Redis (FEATURE_STORE=redis) or in-memory, time-bounded velocity windows"]
    FeatureStore --> Feats["FeatureEngineer (29 features)"]
    Feats --> Model["Fraud model: XGBoost (or NumPy logistic fallback)"]
    Model --> Explainer["SHAP TreeExplainer (top-k, flagged only)"]
    Explainer --> Repo["Audit store: SQLite (default) or PostgreSQL (DATABASE_URL)"]
    Model --> Repo
    Consumer -->|scored / alert topics| Stream
    Repo --> API["FastAPI: /predict /alerts /explain /metrics /features"]
    API --> Dashboard["React dashboard (polling)"]
```

## Adapters and defaults

Every external system has an in-process default so the stack runs with no
infrastructure, and a production-shaped adapter selected by environment
variable:

| Concern | Default | Adapter | Flag |
|---|---|---|---|
| Stream | `InMemoryBroker` | `KafkaLikeBroker` (at-least-once, commit after write) | `STREAM_MODE=kafka` |
| Feature store | `InMemoryFeatureStore` (sorted arrays + bisect, pruned to 24h) | `RedisFeatureStore` (sorted sets, pipelined) | `FEATURE_STORE=redis` |
| Audit store | `FraudRepository` (SQLite WAL, atomic per-transaction writes) | `PostgresRepository` (JSONB) | `DATABASE_URL=postgresql://` |
| Model | `LinearFraudModel` (pure NumPy) | `XGBoostFraudModel` + SHAP | installed / `MODEL_BACKEND` |

## Point-in-time correctness

The single most important invariant: a transaction is scored **before** it is
written into the velocity windows, so no transaction ever contributes to its
own feature snapshot. Windows are time-anchored and future-dated events are
excluded, which keeps the in-memory and Redis paths numerically identical and
makes historical replay (benchmarks, notebook re-runs) leak-free.

At startup the feature store can be **warm-started** from the last 24h of
training history, time-shifted so the newest event lands at *now* — live
scoring therefore has meaningful velocity context immediately, while replay at
historical timestamps correctly ignores those seeded events.

## Request path and latency

`POST /predict` (and the consumer, which shares `FraudEngine.score_transaction_payload`):

1. Pydantic validation → normalized `RawTransaction`.
2. Feature extraction (4 store lookups via `snapshot`, bisect O(log n)).
3. XGBoost `predict_proba` (~1–2 ms).
4. If flagged, `TreeExplainer.shap_values` for top-k (~10 ms, built + prewarmed at startup).
5. One atomic audit-store commit (transaction upsert + alert together).

Measured on synthetic data in a single process: P50 ≈ 2.7 ms, P99 ≈ 34 ms —
under the 100 ms authorization budget. The P99 tail is entirely SHAP-on-flagged.

`Docker Compose` provides Kafka, Redis and Postgres for local parity;
`--profile full` also builds and runs the containerized app against them.
