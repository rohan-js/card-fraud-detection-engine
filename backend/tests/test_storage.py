from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from backend.app.services.storage import FraudRepository, PostgresRepository, build_repository


class SQLiteRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = FraudRepository(Path(self.tmp.name) / "t.db")

    def tearDown(self) -> None:
        self.repo.close()
        self.tmp.cleanup()

    def _upsert(self, txn_id, score=0.9, flagged=True):
        self.repo.upsert_transaction(
            txn_id,
            payload={"transaction_id": txn_id, "transaction_amt": 500.0},
            features={"amt": 500.0, "velocity_card_1h": 3.0},
            fraud_score=score,
            is_flagged=flagged,
            inference_latency_ms=4.2,
        )

    def test_upsert_is_idempotent_and_updates(self) -> None:
        self._upsert("txnA", score=0.7)
        self._upsert("txnA", score=0.95)
        row = self.repo.get_transaction("txnA")
        self.assertAlmostEqual(row["fraud_score"], 0.95)
        self.assertEqual(row["features_json"]["velocity_card_1h"], 3.0)

    def test_alert_unique_and_review_roundtrip(self) -> None:
        self.repo.insert_alert("txnA", 0.9, 0.5, [{"name": "amt", "shap_value": 0.4}])
        self.repo.insert_alert("txnA", 0.95, 0.5, [{"name": "amt", "shap_value": 0.5}])
        alert = self.repo.get_alert("txnA")
        self.assertEqual(alert["fraud_score"], 0.95)
        self.assertEqual(alert["shap_top_features"][0]["shap_value"], 0.5)
        self.assertFalse(bool(alert["reviewed"]))
        self.assertTrue(self.repo.mark_alert_reviewed("txnA"))
        self.assertTrue(bool(self.repo.get_alert("txnA")["reviewed"]))
        self.assertFalse(self.repo.mark_alert_reviewed("missing"))

    def test_metrics_roundtrip(self) -> None:
        self.repo.record_metrics(120.0, 4.0, 40.0, 0.03, 1000)
        latest = self.repo.latest_metrics()
        self.assertEqual(latest["total_processed"], 1000)
        self.assertAlmostEqual(latest["p99_latency_ms"], 40.0)

    def test_latest_metrics_empty_default(self) -> None:
        self.assertEqual(self.repo.latest_metrics()["total_processed"], 0)

    def test_list_alerts_pagination(self) -> None:
        for i in range(5):
            self.repo.insert_alert(f"t{i}", 0.8, 0.5, [])
        page = self.repo.list_alerts(limit=3, offset=0)
        self.assertEqual(len(page), 3)

    def test_concurrent_writes_no_database_locked(self) -> None:
        import threading

        errors: list[Exception] = []

        def writer(idx: int) -> None:
            try:
                for j in range(40):
                    self._upsert(f"c{idx}-{j}")
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


class FakePostgresCursor:
    def __init__(self, conn: "FakePostgresConnection") -> None:
        self.conn = conn
        self._result: list[dict] = []
        self.rowcount = -1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql: str, params=None) -> None:
        normalized = " ".join(sql.split())
        self.conn.calls.append((normalized, params))
        self._result = []
        for prefix, rows in self.conn.responses.items():
            if normalized.startswith(prefix):
                self._result = rows
                break
        self.rowcount = len(self._result) if self._result else 1

    def fetchall(self) -> list[dict]:
        return self._result

    def fetchone(self) -> dict | None:
        return self._result[0] if self._result else None


class FakePostgresConnection:
    """Records executed SQL so the Postgres adapter is verified offline."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.responses: dict[str, list[dict]] = {}

    def cursor(self) -> FakePostgresCursor:
        return FakePostgresCursor(self)

    def close(self) -> None:
        pass


class PostgresAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = FakePostgresConnection()
        try:
            self.repo = PostgresRepository("postgresql://fake", connection=self.conn)
        except RuntimeError:
            self.skipTest("psycopg not installed")

    def _find(self, prefix: str):
        return [(sql, params) for sql, params in self.conn.calls if sql.startswith(prefix)]

    def test_upsert_uses_placeholders_and_jsonb(self) -> None:
        self.repo.upsert_transaction("t1", {"a": 1}, {"f": 2.0}, 0.9, True, 3.3)
        stmts = self._find("INSERT INTO transactions")
        self.assertEqual(len(stmts), 1)
        sql, params = stmts[0]
        self.assertIn("%s", sql)
        self.assertNotIn("?", sql)
        self.assertEqual(params[0], "t1")
        self.assertEqual(params[3], 0.9)
        self.assertIs(params[4], True)

    def test_alert_select_shapes_json(self) -> None:
        key = "SELECT id, txn_id, fraud_s"
        self.conn.responses[key] = [{
            "id": 1, "txn_id": "t1", "fraud_score": 0.9, "threshold_at_time": 0.5,
            "shap_top_features": '[{"name": "amt", "shap_value": 0.4}]',
            "alerted_at": "now", "reviewed": False,
        }]
        alert = self.repo.get_alert("t1")
        self.assertEqual(alert["shap_top_features"][0]["name"], "amt")

    def test_review_returns_rowcount_bool(self) -> None:
        self.conn.responses["UPDATE fraud_alerts SET r"] = [{"n": 1}]
        # rowcount defaults to len(result) or 1 in the fake; ensure call issued.
        self.assertTrue(self.repo.mark_alert_reviewed("t1"))
        self.assertTrue(self._find("UPDATE fraud_alerts"))

    def test_factory_selects_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = build_repository(f"sqlite:///{Path(tmp) / 'x.db'}")
            self.assertIsInstance(repo, FraudRepository)
            repo.close()
        self.assertRaises(ValueError, build_repository, "mysql://nope")


@unittest.skipUnless(os.getenv("FRAUD_POSTGRES_URL"), "set FRAUD_POSTGRES_URL to run against a live Postgres")
class LivePostgresTest(unittest.TestCase):
    def test_live_roundtrip(self) -> None:
        import uuid

        repo = build_repository(os.environ["FRAUD_POSTGRES_URL"])
        txn = f"live-{uuid.uuid4().hex[:8]}"
        repo.upsert_transaction(txn, {"x": 1}, {"amt": 5.0}, 0.1, False, 1.0)
        row = repo.get_transaction(txn)
        self.assertEqual(row["features_json"], {"amt": 5.0})


if __name__ == "__main__":
    unittest.main()
