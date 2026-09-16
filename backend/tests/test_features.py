from __future__ import annotations

import unittest
from datetime import datetime, timezone

from backend.app.services.data import RawTransaction, build_baselines, build_risk_tables
from backend.app.services.feature_store import InMemoryFeatureStore
from backend.app.services.features import FeatureEngineer


def make_txn(**overrides) -> RawTransaction:
    base = dict(
        transaction_id="t1",
        transaction_amt=100.0,
        card1="1001",
        card4="visa",
        card6="credit",
        addr1=410,
        addr2=410,
        p_emaildomain="gmail.com",
        product_cd="W",
        device_type="desktop",
        device_info="windows",
        transaction_dt=1_700_000_000,
        is_fraud=0,
    )
    base.update(overrides)
    return RawTransaction(**base)


class FeatureEngineerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Tiny training corpus: card 1001 averages ~50 with low spread.
        cls.rows = [make_txn(transaction_id=f"g{i}", transaction_amt=50.0 + (i % 5), card1="1001", transaction_dt=1_699_000_000 + i * 60) for i in range(30)]
        cls.engineer = FeatureEngineer(risk_tables=build_risk_tables(cls.rows), baselines=build_baselines(cls.rows))
        cls.names = cls.engineer.explainable_names()

    def test_explainable_names_match_extract_keys(self) -> None:
        feats = self.engineer.extract(make_txn(), InMemoryFeatureStore())
        self.assertEqual(set(self.names), set(feats.keys()))
        for name in self.names:
            self.assertIsInstance(feats[name], float, msg=name)

    def test_transaction_not_in_own_velocity_window(self) -> None:
        store = InMemoryFeatureStore()
        feats = self.engineer.extract(make_txn(), store)
        self.assertEqual(feats["velocity_card_1m"], 0.0)
        store.update("card1:1001", 1_700_000_000, 100.0, "t1")
        feats2 = self.engineer.extract(make_txn(transaction_id="t2", transaction_amt=80.0, transaction_dt=1_700_000_030), store)
        self.assertEqual(feats2["velocity_card_1h"], 1.0)

    def test_temporal_features_from_wall_clock(self) -> None:
        # 2024-01-06 (Saturday) 03:00:00 UTC — night + weekend.
        ts = int(datetime(2024, 1, 6, 3, 0, 0, tzinfo=timezone.utc).timestamp())
        feats = self.engineer.extract(make_txn(transaction_dt=ts), InMemoryFeatureStore())
        self.assertEqual(feats["hour_of_day"], 3.0)
        self.assertEqual(feats["is_night"], 1.0)
        self.assertEqual(feats["day_of_week"], 5.0)
        self.assertEqual(feats["is_weekend"], 1.0)
        noon = int(datetime(2024, 1, 8, 12, 0, 0, tzinfo=timezone.utc).timestamp())
        feats2 = self.engineer.extract(make_txn(transaction_dt=noon), InMemoryFeatureStore())
        self.assertEqual(feats2["is_night"], 0.0)
        self.assertEqual(feats2["is_weekend"], 0.0)

    def test_amount_shape_features(self) -> None:
        feats = self.engineer.extract(make_txn(transaction_amt=200.0), InMemoryFeatureStore())
        self.assertEqual(feats["is_round_amount"], 1.0)
        feats2 = self.engineer.extract(make_txn(transaction_amt=199.99), InMemoryFeatureStore())
        self.assertEqual(feats2["is_round_amount"], 0.0)
        import math
        self.assertAlmostEqual(feats["amt_log"], math.log1p(200.0))

    def test_unknown_card_falls_back_to_global_baseline(self) -> None:
        feats = self.engineer.extract(make_txn(card1="does-not-exist", transaction_amt=60.0), InMemoryFeatureStore())
        self.assertTrue(all(abs(v) < 1e12 for v in feats.values()))
        # No per-card baseline exists, so the z-score uses the global mean/std.
        glob = self.engineer.baselines["global"]
        expected = (60.0 - glob["mean"]) / glob["std"]
        self.assertAlmostEqual(feats["amt_zscore_card"], expected, places=6)

    def test_interaction_terms(self) -> None:
        store = InMemoryFeatureStore()
        txn = make_txn(transaction_amt=900.0)
        for i in range(7):
            store.update("card1:1001", txn.transaction_dt - 60 - i, 10.0, f"v{i}")
        feats = self.engineer.extract(txn, store)
        self.assertEqual(feats["amt_x_velocity"], 900.0 * feats["velocity_card_1h"])
        self.assertEqual(feats["high_velocity_and_large_amt"], 1.0)

    def test_risk_table_lookup(self) -> None:
        engineer = FeatureEngineer(
            risk_tables={"product_cd": {"R": 0.5}, "card4": {}, "p_emaildomain": {}, "device_type": {}},
            baselines=build_baselines(self.rows),
        )
        feats = engineer.extract(make_txn(product_cd="R"), InMemoryFeatureStore())
        self.assertEqual(feats["product_risk_score"], 0.5)
        feats2 = engineer.extract(make_txn(product_cd="W"), InMemoryFeatureStore())
        self.assertEqual(feats2["product_risk_score"], 0.0)  # unknown category default


if __name__ == "__main__":
    unittest.main()
