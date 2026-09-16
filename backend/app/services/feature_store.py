from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple

try:
    import redis  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    redis = None


WINDOWS = {
    "1m": 60,
    "10m": 600,
    "1h": 3600,
    "24h": 86_400,
}

MAX_WINDOW = max(WINDOWS.values())


@dataclass
class Event:
    timestamp: int
    amount: float
    txn_id: str


class _Series:
    """Append-only (timestamp, amount) series for one entity key.

    Timestamps are assumed non-decreasing (true for any time-ordered replay and
    for live traffic up to clock skew). That invariant lets window queries use
    bisect + prefix sums in O(log n). Out-of-order appends flip a ``disorder``
    flag and queries fall back to a linear scan, which is still bounded because
    the series is pruned to the longest window. Old events are physically
    dropped, so memory stays bounded by events-per-key within MAX_WINDOW.
    """

    __slots__ = ("ts", "amt", "cum", "disorder")

    def __init__(self) -> None:
        self.ts: List[int] = []
        self.amt: List[float] = []
        self.cum: List[float] = []  # cum[i] = sum(amt[0..i])
        self.disorder: bool = False

    def append(self, timestamp: int, amount: float) -> None:
        if self.ts and timestamp < self.ts[-1]:
            self.disorder = True
        self.ts.append(timestamp)
        self.amt.append(amount)
        self.cum.append((self.cum[-1] if self.cum else 0.0) + amount)

    def prune(self, cutoff: int) -> None:
        if not self.ts:
            return
        if self.disorder:
            keep_ts: List[int] = []
            keep_amt: List[float] = []
            keep_cum: List[float] = []
            acc = 0.0
            for t, a in zip(self.ts, self.amt):
                if t >= cutoff:
                    acc += a
                    keep_ts.append(t)
                    keep_amt.append(a)
                    keep_cum.append(acc)
            self.ts, self.amt, self.cum = keep_ts, keep_amt, keep_cum
            self.disorder = any(b < a for a, b in zip(keep_ts, keep_ts[1:]))
            return
        lo = bisect.bisect_left(self.ts, cutoff)
        if lo:
            del self.ts[:lo]
            del self.amt[:lo]
            del self.cum[:lo]

    def window(self, low: int, high: int) -> Tuple[int, float]:
        if not self.ts or high < low:
            return 0, 0.0
        if self.disorder:
            count = 0
            spend = 0.0
            for t, a in zip(self.ts, self.amt):
                if low <= t <= high:
                    count += 1
                    spend += a
            return count, spend
        lo = bisect.bisect_left(self.ts, low)
        hi = bisect.bisect_right(self.ts, high)
        if hi <= lo:
            return 0, 0.0
        spend = self.cum[hi - 1] - (self.cum[lo - 1] if lo > 0 else 0.0)
        return hi - lo, float(spend)

    def size(self) -> int:
        return len(self.ts)


class InMemoryFeatureStore:
    def __init__(self) -> None:
        self.series: Dict[str, _Series] = {}

    def _get(self, key: str) -> _Series:
        series = self.series.get(key)
        if series is None:
            series = _Series()
            self.series[key] = series
        return series

    def seed(self, key: str, events: Iterable[Tuple[int, float, str]]) -> None:
        rows = sorted(events, key=lambda item: item[0])
        if not rows:
            return
        series = self._get(key)
        for timestamp, amount, _txn_id in rows:
            series.append(timestamp, float(amount))
        series.prune(rows[-1][0] - MAX_WINDOW)

    def snapshot(self, key: str, now: int) -> Dict[str, float]:
        series = self.series.get(key)
        result: Dict[str, float] = {}
        for window_name, seconds in WINDOWS.items():
            if series is None:
                result[f"velocity_{window_name}"] = 0.0
                result[f"spend_{window_name}"] = 0.0
                continue
            count, spend = series.window(now - seconds, now)
            result[f"velocity_{window_name}"] = float(count)
            result[f"spend_{window_name}"] = float(spend)
        return result

    def update(self, key: str, timestamp: int, amount: float, txn_id: str) -> None:
        series = self._get(key)
        series.append(timestamp, amount)
        series.prune(timestamp - MAX_WINDOW)

    def current_size(self, key: str) -> int:
        series = self.series.get(key)
        return series.size() if series else 0


class RedisFeatureStore:
    def __init__(self, redis_url: str, client: Any = None) -> None:
        if client is None:
            if redis is None:
                raise RuntimeError("redis package is not installed")
            client = redis.from_url(redis_url, decode_responses=True)
        self.client = client
        self.client.ping()

    def _key(self, key: str) -> str:
        return f"velocity:{key}"

    def seed(self, key: str, events: Iterable[Tuple[int, float, str]]) -> None:
        mapping = {f"{txn_id}|{amount}": timestamp for timestamp, amount, txn_id in events}
        if not mapping:
            return
        redis_key = self._key(key)
        pipe = self.client.pipeline()
        pipe.zadd(redis_key, mapping)
        pipe.expire(redis_key, MAX_WINDOW + 3600)
        pipe.execute()

    def snapshot(self, key: str, now: int) -> Dict[str, float]:
        redis_key = self._key(key)
        oldest = now - MAX_WINDOW
        pipe = self.client.pipeline()
        pipe.zremrangebyscore(redis_key, 0, oldest)
        for seconds in WINDOWS.values():
            pipe.zrangebyscore(redis_key, now - seconds, now)
        raw_results = pipe.execute()
        output: Dict[str, float] = {}
        for (window_name, _), members in zip(WINDOWS.items(), raw_results[1:]):
            spend = 0.0
            for member in members:
                try:
                    spend += float(str(member).rsplit("|", 1)[1])
                except (IndexError, ValueError):
                    continue
            output[f"velocity_{window_name}"] = float(len(members))
            output[f"spend_{window_name}"] = float(spend)
        return output

    def update(self, key: str, timestamp: int, amount: float, txn_id: str) -> None:
        redis_key = self._key(key)
        member = f"{txn_id}|{amount}"
        pipe = self.client.pipeline()
        pipe.zadd(redis_key, {member: timestamp})
        pipe.zremrangebyscore(redis_key, 0, timestamp - MAX_WINDOW)
        pipe.expire(redis_key, MAX_WINDOW + 3600)
        pipe.execute()

    def current_size(self, key: str) -> int:
        return int(self.client.zcard(self._key(key)))
