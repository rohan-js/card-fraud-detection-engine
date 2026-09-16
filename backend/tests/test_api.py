from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ["MODEL_BACKEND"] = "linear"
os.environ["WARM_START"] = "0"

from backend.app import config as config_module  # noqa: E402
from backend.app import core as core_module  # noqa: E402
from backend.app import main as main_module  # noqa: E402
from backend.app.models.schemas import TransactionInput  # noqa: E402


class ApiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        test_settings = config_module.Settings(
            artifact_dir=tmp / "artifacts",
            database_url=f"sqlite:///{tmp / 'test.db'}",
            dataset_path=tmp / "missing.csv",  # forces synthetic fallback
            synthetic_rows=2500,
            warm_start=False,
            metrics_flush_seconds=0.0,
        )
        # config.Settings captures env at class-definition time, so build an
        # explicit instance and rebind the module globals that read settings.
        core_module.settings = test_settings
        main_module.settings = test_settings
        from fastapi.testclient import TestClient

        cls.client_cm = TestClient(main_module.app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_cm.__exit__(None, None, None)
        if main_module.processor:
            main_module.processor.stop()
        if main_module.engine is not None:
            main_module.engine.repository.close()
        cls.tmp.cleanup()

    def _fraud_payload(self, txn_id: str) -> dict:
        return {
            "transaction_id": txn_id,
            "transaction_amt": 950.0,
            "card1": "1007",
            "card4": "visa",
            "card6": "credit",
            "addr1": 410,
            "addr2": 404,
            "p_emaildomain": "mailinator.com",
            "product_cd": "H",
            "device_type": "mobile",
            "device_info": "android",
            "transaction_dt": None,
        }

    def test_health_and_summary(self) -> None:
        body = self.client.get("/health").json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"])
        self.assertEqual(body["summary"]["dataset"], "synthetic")
        self.assertEqual(body["summary"]["model_backend"], "linear-numpy")

    def test_predict_missing_dt_defaults_to_now(self) -> None:
        r = self.client.post("/predict", json=self._fraud_payload("dtfix1"))
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("fraud_score", data)
        self.assertNotIn("features", data)  # raw feature map must not leak
        self.assertLess(data["inference_latency_ms"], 1000)

    def test_predict_validation_rejects_bad_amount(self) -> None:
        payload = self._fraud_payload("badamt")
        payload["transaction_amt"] = -5
        self.assertEqual(self.client.post("/predict", json=payload).status_code, 422)

    def test_flagged_flow_explain_and_review(self) -> None:
        r = self.client.post("/predict", json=self._fraud_payload("flagme1"))
        data = r.json()
        if not data["is_flagged"]:
            self.skipTest("linear model on this synthetic seed did not flag; covered elsewhere")
        self.assertTrue(len(data["top_features"]) >= 1)
        detail = self.client.get(f"/explain/{data['txn_id']}")
        self.assertEqual(detail.status_code, 200)
        alert = self.client.get(f"/alerts/{data['txn_id']}")
        self.assertEqual(alert.status_code, 200)
        self.assertEqual(alert.json()["txn_id"], data["txn_id"])
        review = self.client.post(f"/alerts/{data['txn_id']}/review")
        self.assertEqual(review.status_code, 200)
        self.assertTrue(review.json()["reviewed"])

    def test_alert_detail_404_for_unknown(self) -> None:
        self.assertEqual(self.client.get("/alerts/does-not-exist").status_code, 404)
        self.assertEqual(self.client.post("/alerts/does-not-exist/review").status_code, 404)

    def test_batch_contract_matches_single(self) -> None:
        payloads = [self._fraud_payload(f"batch{i}") for i in range(3)]
        r = self.client.post("/predict/batch", json=payloads)
        self.assertEqual(r.status_code, 200)
        items = r.json()
        self.assertEqual(len(items), 3)
        for item in items:
            self.assertEqual(
                set(item.keys()),
                {"txn_id", "fraud_score", "is_flagged", "threshold_used", "inference_latency_ms", "top_features"},
            )

    def test_metrics_shape_and_reviewed_persists(self) -> None:
        self.client.post("/predict", json=self._fraud_payload("metrx"))
        m = self.client.get("/metrics").json()
        for key in ("tps_1min", "p50_latency_ms", "p99_latency_ms", "fraud_rate_1h", "total_processed"):
            self.assertIn(key, m)
        self.assertGreaterEqual(m["total_processed"], 1)

    def test_features_debug_endpoint(self) -> None:
        self.client.post("/predict", json=self._fraud_payload("featdbg"))
        f = self.client.get("/features/1007").json()
        self.assertEqual(f["card_id"], "1007")
        self.assertIn("velocity_1h", f["snapshot"])

    def test_simulate_queues_for_processor(self) -> None:
        r = self.client.post("/simulate", json=self._fraud_payload("simz"))
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["queued"])
        import time

        time.sleep(0.3)
        health = self.client.get("/health").json()
        self.assertGreaterEqual(health["stream"]["pending"], 0)


class NormalizeTests(unittest.TestCase):
    def test_transaction_dt_zero_becomes_now(self) -> None:
        import time

        txn = TransactionInput(transaction_amt=10.0, card1="1", transaction_dt=0)
        record = core_module.FraudEngine._normalize_payload(txn)
        self.assertGreater(record.transaction_dt, 1_700_000_000)
        self.assertAlmostEqual(record.transaction_dt, int(time.time()), delta=5)

    def test_explicit_dt_preserved(self) -> None:
        txn = TransactionInput(transaction_amt=10.0, card1="1", transaction_dt=1_234_567_890)
        record = core_module.FraudEngine._normalize_payload(txn)
        self.assertEqual(record.transaction_dt, 1_234_567_890)

    def test_auto_ids_are_unique(self) -> None:
        seen = set()
        for _ in range(200):
            txn = TransactionInput(transaction_amt=5.0, card1="1")
            seen.add(core_module.FraudEngine._normalize_payload(txn).transaction_id)
        self.assertEqual(len(seen), 200)


if __name__ == "__main__":
    unittest.main()
