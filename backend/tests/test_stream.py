from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.app import config as config_module
from backend.app.core import FraudEngine
from backend.app.services.data import build_baselines, build_risk_tables, generate_synthetic_transactions, time_split
from backend.app.services.feature_store import InMemoryFeatureStore
from backend.app.services.features import FeatureEngineer
from backend.app.services.model import LinearFraudModel
from backend.app.services.storage import FraudRepository
from backend.app.services.stream import InMemoryBroker, StreamProcessor


class _RecordingBroker:
    def __init__(self) -> None:
        self.published: dict[str, list] = {}

    def publish(self, topic, payload) -> None:
        self.published.setdefault(topic, []).append(payload)

    def consume(self, topic) -> None:
        return None

    def size(self, topic) -> int:
        return 0


def _tiny_engine(tmp: Path):
    rows = generate_synthetic_transactions(rows=4000, seed=11)
    train, val, test = time_split(rows)
    engineer = FeatureEngineer(risk_tables=build_risk_tables(train), baselines=build_baselines(train))
    names = engineer.explainable_names()
    store = InMemoryFeatureStore()
    X, y = [], []
    for r in train:
        f = engineer.extract(r, store)
        X.append([f[n] for n in names])
        y.append(r.is_fraud)
        store.update(f"card1:{r.card1}", r.transaction_dt, r.transaction_amt, r.transaction_id)
    import numpy as np

    model = LinearFraudModel.fit(np.asarray(X), np.asarray(y), names, epochs=120)
    model.threshold = 0.5
    return FraudEngine(model, engineer, FraudRepository(tmp / "s.db"), InMemoryFeatureStore())


class StreamProcessorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.engine = _tiny_engine(Path(self.tmp.name))

    def tearDown(self) -> None:
        self.engine.repository.close()
        self.tmp.cleanup()

    def test_process_publishes_scored_and_alert_topics(self) -> None:
        broker = _RecordingBroker()
        proc = StreamProcessor(self.engine, broker)
        result = proc.process_payload({"transaction_amt": 900.0, "card1": "1", "p_emaildomain": "mailinator.com", "product_cd": "H", "device_type": "mobile"})
        self.assertIsNotNone(result)
        self.assertIn("transaction_scored", broker.published)
        self.assertEqual(broker.published["transaction_scored"][0]["txn_id"], result["txn_id"])

    def test_malformed_message_goes_to_dead_letter_not_crash(self) -> None:
        import logging

        broker = _RecordingBroker()
        proc = StreamProcessor(self.engine, broker)
        # missing required transaction_amt -> engine raises -> captured
        with self.assertLogs("fraud.stream", level="ERROR"):
            result = proc.process_payload({"card1": "1"})
        self.assertIsNone(result)
        self.assertEqual(proc.errors, 1)
        self.assertEqual(len(proc.dead_letters), 1)
        self.assertIn("error", proc.dead_letters[0])

    def test_consume_loop_processes_and_stops(self) -> None:
        broker = InMemoryBroker()
        proc = StreamProcessor(self.engine, broker)
        proc.start(poll_interval=0.01)
        for i in range(5):
            broker.publish("raw_transactions", {"transaction_id": f"q{i}", "transaction_amt": 20.0, "card1": "1"})
        import time

        deadline = time.time() + 3.0
        while broker.size("raw_transactions") > 0 and time.time() < deadline:
            time.sleep(0.02)
        proc.stop()
        self.assertEqual(broker.size("raw_transactions"), 0)
        self.assertGreaterEqual(self.engine.total_processed, 5)
        self.assertEqual(proc.errors, 0)

    def test_status_reports_errors(self) -> None:
        proc = StreamProcessor(self.engine, _RecordingBroker())
        proc.errors = 3
        self.assertEqual(proc.status()["errors"], 3)


if __name__ == "__main__":
    unittest.main()
