from __future__ import annotations

import argparse
import time

from ..config import settings
from ..core import build_engine_from_artifacts
from ..services.data import load_transactions
from ..services.stream import InMemoryBroker, StreamProcessor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--delay-ms", type=float, default=0.0)
    args = parser.parse_args()
    engine, _ = build_engine_from_artifacts(warm_start=False)
    broker = InMemoryBroker()
    processor = StreamProcessor(engine=engine, broker=broker)
    processor.start()
    rows = load_transactions(settings.dataset_path, max_rows=settings.train_rows, dt_reference=settings.dt_reference)[: args.limit]
    start = time.perf_counter()
    for row in rows:
        broker.publish("raw_transactions", row.__dict__)
        if args.delay_ms > 0:
            time.sleep(args.delay_ms / 1000.0)
    while broker.size("raw_transactions") > 0:
        time.sleep(0.05)
    elapsed = time.perf_counter() - start
    print({"rows": len(rows), "seconds": round(elapsed, 2), "throughput_tps": round(len(rows) / max(elapsed, 1e-6), 2), "errors": processor.errors})
    processor.stop()


if __name__ == "__main__":
    main()
