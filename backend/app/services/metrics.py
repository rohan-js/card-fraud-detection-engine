from __future__ import annotations

from collections import deque
from statistics import median
from typing import Deque, Iterable, List, Sequence


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if q <= 0:
        return float(ordered[0])
    if q >= 1:
        return float(ordered[-1])
    idx = (len(ordered) - 1) * q
    lower = int(idx)
    upper = min(len(ordered) - 1, lower + 1)
    if lower == upper:
        return float(ordered[lower])
    fraction = idx - lower
    return float(ordered[lower] * (1 - fraction) + ordered[upper] * fraction)


def summarize_latencies(latencies_ms: Sequence[float]) -> dict[str, float]:
    return {
        "p50": percentile(latencies_ms, 0.5),
        "p95": percentile(latencies_ms, 0.95),
        "p99": percentile(latencies_ms, 0.99),
    }
