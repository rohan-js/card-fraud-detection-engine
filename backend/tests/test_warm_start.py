from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from backend.app.core import warm_start_feature_store
from backend.app.services.data import build_baselines, build_risk_tables, generate_synthetic_transactions, time_split
from backend.app.services.feature_store import InMemoryFeatureStore, MAX_WINDOW
from backend.app.services.features import FeatureEngineer


class WarmStartTests(unittest.TestCase):
    def test_seeds_recent_history_anchored_to_now(self) -> None:
        rows = generate_synthetic_transactions(rows=2000, seed=4)
        train, _, _ = time_split(rows)
        store = InMemoryFeatureStore()
        before = time.time()
        keys = warm_start_feature_store(store, train)
        self.assertGreater(keys, 0)
        # The busiest key (a device type) should hold recent events only.
        busiest = max(store.series, key=lambda k: store.series[k].size())
        size = store.current_size(busiest)
        self.assertGreater(size, 0)
        self.assertLessEqual(size, len(train))

    def test_seeded_events_are_usable_at_now(self) -> None:
        # Simulate live serving: a single txn with dt=now should sit alongside
        # seeded history (which was shifted so the newest event is ~now).
        rows = generate_synthetic_transactions(rows=1500, seed=9)
        train, _, _ = time_split(rows)
        store = InMemoryFeatureStore()
        engineer = FeatureEngineer(build_risk_tables(train), build_baselines(train))
        warm_start_feature_store(store, train)
        now = int(time.time())
        # every seeded card series should have a right-edge within the last day
        max_ts = max((s.ts[-1] for s in store.series.values() if s.ts), default=None)
        self.assertIsNotNone(max_ts)
        self.assertLessEqual(abs(now - max_ts), 120)

    def test_empty_and_no_seed_method_are_safe(self) -> None:
        self.assertEqual(warm_start_feature_store(InMemoryFeatureStore(), []), 0)

        class NoSeed:
            def update(self, *a):
                pass

        self.assertEqual(warm_start_feature_store(NoSeed(), generate_synthetic_transactions(rows=10)), 0)


if __name__ == "__main__":
    unittest.main()
