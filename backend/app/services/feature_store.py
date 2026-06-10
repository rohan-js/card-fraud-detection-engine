from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Tuple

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


@dataclass
class Event:
    timestamp: int
    amount: float
    txn_id: str


class InMemoryFeatureStore:
    def __init__(self) -> None:
        self.events: Dict[str, Deque[Event]] = defaultdict(deque)

    def seed(self, key: str, events: Iterable[Tuple[int, float, str]]) -> None:
        bucket = self.events[key]
        for timestamp, amount, txn_id in events:
            bucket.append(Event(timestamp=timestamp, amount=amount, txn_id=txn_id))

    def snapshot(self, key: str, now: int) -> Dict[str, float]:
        bucket = self.events[key]
        result: Dict[str, float] = {}
        for window_name, seconds in WINDOWS.items():
            cutoff = now - seconds
            count = 0
            spend = 0.0
            for event in bucket:
                if event.timestamp >= cutoff:
                    count += 1
                    spend += event.amount
            result[f"velocity_{window_name}"] = float(count)
            result[f"spend_{window_name}"] = float(spend)
        return result

    def update(self, key: str, timestamp: int, amount: float, txn_id: str) -> None:
        self.events[key].append(Event(timestamp=timestamp, amount=amount, txn_id=txn_id))

    def current_size(self, key: str) -> int:
        return len(self.events[key])


class RedisFeatureStore:
    def __init__(self, redis_url: str) -> None:
        if redis is None:
            raise RuntimeError("redis package is not installed")
        self.client = redis.from_url(redis_url, decode_responses=True)
        self.client.ping()

    def _key(self, key: str) -> str:
        return f"velocity:{key}"

    def snapshot(self, key: str, now: int) -> Dict[str, float]:
        redis_key = self._key(key)
        oldest = now - max(WINDOWS.values())
        self.client.zremrangebyscore(redis_key, 0, oldest)
        pipe = self.client.pipeline()
        for seconds in WINDOWS.values():
            pipe.zrangebyscore(redis_key, now - seconds, now)
        raw_results = pipe.execute()
        output: Dict[str, float] = {}
        for (window_name, _), members in zip(WINDOWS.items(), raw_results):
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
        pipe.expire(redis_key, max(WINDOWS.values()) + 3600)
        pipe.execute()

    def current_size(self, key: str) -> int:
        return int(self.client.zcard(self._key(key)))
