# Architecture

```mermaid
flowchart LR
    Producer["Synthetic / IEEE-CIS Producer"] --> Kafka["Kafka topic: raw_transactions"]
    Kafka --> Consumer["Stream Processor"]
    Consumer --> FeatureStore["Redis-style Feature Store"]
    FeatureStore --> Model["Fraud Model"]
    Model --> Explainer["SHAP-style Explainer"]
    Explainer --> Alerts["fraud_alerts"]
    Model --> DB["Audit Store"]
    API["FastAPI"] --> DB
    API --> Model
    Dashboard["React Dashboard"] --> API
```

The current code uses in-memory stream and feature-store adapters by default so the app is runnable without external services. Docker Compose provides Kafka, Redis, and Postgres for the production-shaped local setup.
