from __future__ import annotations

import os
import unittest

from backend.app.services.feature_store import InMemoryFeatureStore, RedisFeatureStore


class FakeRedis:
    """Minimal sorted-set + pipeline stand-in covering the surface
    RedisFeatureStore uses, so the adapter logic is tested without a server."""

    def __init__(self) -> None:
        self.data: dict[str, dict[str, float]] = {}

    def ping(self) -> bool:
        return True

    def zadd(self, key: str, mapping: dict) -> int:
        self.data.setdefault(key, {}).update(mapping)
        return len(mapping)

    def zremrangebyscore(self, key: str, low: float, high: float) -> int:
        members = self.data.get(key, {})
        doomed = [m for m, score in members.items() if low <= score <= high]
        for m in doomed:
            del members[m]
        return len(doomed)

    def zrangebyscore(self, key: str, low: float, high: float) -> list:
        members = self.data.get(key, {})
        return sorted((m for m, score in members.items() if low <= score <= high), key=lambda m: members[m])

    def zcard(self, key: str) -> int:
        return len(self.data.get(key, {}))

    def expire(self, key: str, _ttl: int) -> bool:
        return True

    def pipeline(self) -> "FakePipeline":
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, client: FakeRedis) -> None:
        self.client = client
        self.ops = []

    def __getattr__(self, name):
        def queue(*args, **kwargs):
            self.ops.append((name, args, kwargs))
            return self
        return queue

    def execute(self) -> list:
        return [getattr(self.client, name)(*args, **kwargs) for name, args, kwargs in self.ops]


class FeatureStoreContractMixin:
    """Shared behavior every feature-store backend must satisfy."""

    def make_store(self): ...

    def test_empty_snapshot_is_zero(self) -> None:
        store = self.make_store()
        snap = store.snapshot("card1:9999", now=1_000_000)
        self.assertEqual(snap["velocity_1h"], 0.0)
        self.assertEqual(snap["spend_1h"], 0.0)

    def test_window_boundaries(self) -> None:
        store = self.make_store()
        now = 1_000_000
        store.update("device:mobile", now - 30, 5.0, "e1")      # within 1m
        store.update("device:mobile", now - 60, 7.0, "e2")      # edge of 1m
        store.update("device:mobile", now - 61, 3.0, "e3")      # outside 1m, inside 10m
        store.update("device:mobile", now - 3600, 10.0, "e4")   # edge of 1h
        snap = store.snapshot("device:mobile", now)
        self.assertEqual(snap["velocity_1m"], 2.0)
        self.assertEqual(snap["velocity_10m"], 3.0)
        self.assertEqual(snap["velocity_1h"], 4.0)
        self.assertEqual(snap["spend_1h"], 25.0)

    def test_future_events_excluded(self) -> None:
        # Point-in-time correctness: events stamped after `now` must not leak
        # into a snapshot. The in-memory store historically over-counted these.
        store = self.make_store()
        now = 1_000_000
        store.update("email:a.com", now + 500, 100.0, "future")
        store.update("email:a.com", now, 1.0, "now")
        snap = store.snapshot("email:a.com", now)
        self.assertEqual(snap["velocity_1m"], 1.0)
        self.assertEqual(snap["spend_1m"], 1.0)

    def test_pruning_bounds_memory(self) -> None:
        store = self.make_store()
        t = 1_000_000
        for i in range(50):
            store.update("card1:x", t + i * 1000, 2.0, f"e{i}")
        # last event at t+49000; events older than t+49000-86400 pruned on update.
        self.assertLessEqual(store.current_size("card1:x"), 50)
        # Push time far ahead: old events must be evicted.
        store.update("card1:x", t + 200_000, 1.0, "new")
        self.assertLessEqual(store.current_size("card1:x"), 3)

    def test_seed_and_query(self) -> None:
        store = self.make_store()
        now = 1_000_000
        store.seed("card1:y", [(now - 100, 4.0, "a"), (now - 20, 6.0, "b")])
        snap = store.snapshot("card1:y", now)
        self.assertEqual(snap["velocity_10m"], 2.0)
        self.assertEqual(snap["spend_10m"], 10.0)


class InMemoryStoreContractTest(FeatureStoreContractMixin, unittest.TestCase):
    def make_store(self):
        return InMemoryFeatureStore()

    def test_handles_out_of_order_input(self) -> None:
        store = InMemoryFeatureStore()
        now = 1_000_000
        store.update("product:H", now, 5.0, "a")
        store.update("product:H", now - 10, 3.0, "b")  # out of order
        snap = store.snapshot("product:H", now)
        self.assertEqual(snap["velocity_1m"], 2.0)
        self.assertEqual(snap["spend_1m"], 8.0)


class RedisStoreContractTest(FeatureStoreContractMixin, unittest.TestCase):
    def make_store(self):
        return RedisFeatureStore("redis://unused", client=FakeRedis())


@unittest.skipUnless(os.getenv("FRAUD_REDIS_URL"), "set FRAUD_REDIS_URL to run against a live Redis")
class LiveRedisTest(unittest.TestCase):
    def test_live_roundtrip(self) -> None:
        import uuid

        store = RedisFeatureStore(os.environ["FRAUD_REDIS_URL"])
        key = f"live:{uuid.uuid4().hex}"
        now = 1_800_000_000
        store.update(key, now, 12.5, "t1")
        snap = store.snapshot(key, now)
        self.assertEqual(snap["velocity_1m"], 1.0)
        self.assertAlmostEqual(snap["spend_1m"], 12.5)


if __name__ == "__main__":
    unittest.main()
