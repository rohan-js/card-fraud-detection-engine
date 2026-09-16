from __future__ import annotations

import argparse
import json
import time

from ..config import settings
from ..core import build_engine_from_artifacts
from ..services.data import generate_synthetic_transactions, load_transactions
from ..services.metrics import percentile
from ..services.stream import InMemoryBroker, StreamProcessor


def _payloads(limit: int):
    rows = load_transactions(settings.dataset_path, max_rows=limit, dt_reference=settings.dt_reference, synthetic_rows=max(limit, 5000))
    if len(rows) < limit:
        rows = generate_synthetic_transactions(rows=limit, seed=17)
    return rows[:limit]


def score_latency_bench(engine, limit: int) -> dict:
    rows = _payloads(limit)
    # warm the first path (tree traversal, sqlite page cache) then measure
    engine.score_transaction_payload(rows[0].__dict__)
    latencies: list[float] = []
    flagged = 0
    for row in rows:
        t = time.perf_counter()
        result = engine.score_transaction_payload(row.__dict__)
        latencies.append((time.perf_counter() - t) * 1000.0)
        flagged += int(result["is_flagged"])
    latencies.sort()
    return {
        "transactions": limit,
        "flagged": flagged,
        "p50_ms": round(percentile(latencies, 0.5), 3),
        "p95_ms": round(percentile(latencies, 0.95), 3),
        "p99_ms": round(percentile(latencies, 0.99), 3),
        "max_ms": round(latencies[-1], 3),
    }


def stream_throughput_bench(engine, rows_count: int) -> dict:
    broker = InMemoryBroker()
    processor = StreamProcessor(engine=engine, broker=broker)
    processor.start(poll_interval=0.0)
    rows = _payloads(rows_count)
    start = time.perf_counter()
    for row in rows:
        broker.publish("raw_transactions", row.__dict__)
    while broker.size("raw_transactions") > 0:
        time.sleep(0.005)
    elapsed = time.perf_counter() - start
    processor.stop()
    return {
        "rows": len(rows),
        "seconds": round(elapsed, 2),
        "throughput_tps": round(len(rows) / max(elapsed, 1e-6), 1),
        "errors": processor.errors,
    }


def http_latency_bench(base_url: str, limit: int) -> dict:
    import httpx

    rows = _payloads(limit)
    latencies: list[float] = []
    flagged = 0
    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        client.get("/health").raise_for_status()
        for row in rows:
            body = {
                "transaction_id": f"bench_{row.transaction_id}",
                "transaction_amt": row.transaction_amt,
                "card1": row.card1,
                "card4": row.card4,
                "card6": row.card6,
                "addr1": row.addr1,
                "addr2": row.addr2,
                "p_emaildomain": row.p_emaildomain,
                "product_cd": row.product_cd,
                "device_type": row.device_type,
                "device_info": row.device_info,
                "transaction_dt": None,
            }
            t = time.perf_counter()
            r = client.post("/predict", json=body)
            latencies.append((time.perf_counter() - t) * 1000.0)
            r.raise_for_status()
            flagged += int(r.json()["is_flagged"])
    latencies.sort()
    return {
        "transactions": limit,
        "flagged": flagged,
        "p50_ms": round(percentile(latencies, 0.5), 3),
        "p95_ms": round(percentile(latencies, 0.95), 3),
        "p99_ms": round(percentile(latencies, 0.99), 3),
        "max_ms": round(latencies[-1], 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5000, help="transactions to score in the in-process latency bench")
    parser.add_argument("--stream-rows", type=int, default=10000, help="rows replayed through the broker for the throughput bench")
    parser.add_argument("--http", type=str, default=None, help="optional base URL, e.g. http://127.0.0.1:8000, to bench /predict over the wire")
    args = parser.parse_args()

    engine, summary = build_engine_from_artifacts(warm_start=False)
    report: dict = {"model": {"backend": summary["model_backend"], "dataset": summary["dataset"], "threshold": round(summary["threshold"], 4)}}
    if settings.artifact_dir.joinpath("fraud_metadata.json").exists():
        meta = json.loads((settings.artifact_dir / "fraud_metadata.json").read_text(encoding="utf-8"))
        report["model"]["test_roc_auc"] = meta.get("test_roc_auc")
        report["model"]["test_pr_auc"] = meta.get("test_pr_auc")
        report["model"]["test_f1"] = meta.get("test_f1")
    report["score_latency"] = score_latency_bench(engine, args.limit)
    report["stream_throughput"] = stream_throughput_bench(engine, args.stream_rows)
    if args.http:
        report["http_predict"] = http_latency_bench(args.http, args.limit)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
