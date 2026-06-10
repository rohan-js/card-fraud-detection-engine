from __future__ import annotations

import unittest
from pathlib import Path

from backend.app.services.data import generate_synthetic_transactions, build_baselines, build_risk_tables
from backend.app.services.feature_store import InMemoryFeatureStore
from backend.app.services.features import FeatureEngineer
from backend.app.services.model import LinearFraudModel


class FeatureAndModelTests(unittest.TestCase):
    def test_feature_and_model_roundtrip(self) -> None:
        rows = generate_synthetic_transactions(rows=200, seed=3)
        risk_tables = build_risk_tables(rows[:150])
        baselines = build_baselines(rows[:150])
        engineer = FeatureEngineer(risk_tables=risk_tables, baselines=baselines)
        store = InMemoryFeatureStore()
        feature_names = engineer.explainable_names()
        X = []
        y = []
        for row in rows[:150]:
            feats = engineer.extract(row, store)
            X.append([feats[name] for name in feature_names])
            y.append(row.is_fraud)
            store.update(f"card1:{row.card1}", row.transaction_dt, row.transaction_amt, row.transaction_id)
            store.update(f"email:{row.p_emaildomain}", row.transaction_dt, row.transaction_amt, row.transaction_id)
            store.update(f"device:{row.device_type}", row.transaction_dt, row.transaction_amt, row.transaction_id)
            store.update(f"product:{row.product_cd}", row.transaction_dt, row.transaction_amt, row.transaction_id)
        model = LinearFraudModel.fit(__import__("numpy").asarray(X), __import__("numpy").asarray(y), feature_names)
        score = model.predict_one(engineer.extract(rows[151], store))
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        self.assertTrue(model.top_contributions(engineer.extract(rows[151], store)))


if __name__ == "__main__":
    unittest.main()
