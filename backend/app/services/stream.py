from __future__ import annotations

import json
import queue
import threading
import time
from collections import defaultdict, deque
from dataclasses import asdict
from typing import Any, Callable, Deque, Dict, Iterable, Optional

from .data import RawTransaction

try:
    from confluent_kafka import Consumer, Producer  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    Consumer = None
    Producer = None


class InMemoryBroker:
    def __init__(self) -> None:
        self.topics: Dict[str, Deque[dict[str, Any]]] = defaultdict(deque)
        self.lock = threading.Lock()

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        with self.lock:
            self.topics[topic].append(payload)

    def consume(self, topic: str) -> Optional[dict[str, Any]]:
        with self.lock:
            if not self.topics[topic]:
                return None
            return self.topics[topic].popleft()

    def size(self, topic: str) -> int:
        with self.lock:
            return len(self.topics[topic])


class KafkaLikeBroker:
    def __init__(self, brokers: str, topic: str) -> None:
        self.brokers = brokers
        self.topic = topic
        if Producer is None or Consumer is None:
            raise RuntimeError("confluent_kafka is not installed")
        self.producer = Producer({"bootstrap.servers": brokers})
        self.consumer = Consumer(
            {
                "bootstrap.servers": brokers,
                "group.id": "fraud-detection-group",
                "auto.offset.reset": "earliest",
                "enable.auto.commit": False,
            }
        )
        self.consumer.subscribe([topic])

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        self.producer.produce(topic, json.dumps(payload).encode("utf-8"))
        self.producer.flush()

    def consume(self, topic: str) -> Optional[dict[str, Any]]:
        message = self.consumer.poll(0.1)
        if message is None or message.error():
            return None
        payload = json.loads(message.value().decode("utf-8"))
        self.consumer.commit(message=message, asynchronous=False)
        return payload


class StreamProcessor:
    def __init__(self, engine: Any, broker: Any, source_topic: str = "raw_transactions", alert_topic: str = "fraud_alerts", scored_topic: str = "transaction_scored") -> None:
        self.engine = engine
        self.broker = broker
        self.source_topic = source_topic
        self.alert_topic = alert_topic
        self.scored_topic = scored_topic
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None

    def process_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        result = self.engine.score_transaction_payload(payload)
        self.broker.publish(self.scored_topic, result)
        if result["is_flagged"]:
            self.broker.publish(self.alert_topic, result)
        return result

    def start(self, poll_interval: float = 0.05) -> None:
        if self.thread and self.thread.is_alive():
            return
        self._stop.clear()

        def _run() -> None:
            while not self._stop.is_set():
                payload = self.broker.consume(self.source_topic)
                if payload is None:
                    time.sleep(poll_interval)
                    continue
                self.process_payload(payload)

        self.thread = threading.Thread(target=_run, name="fraud-stream-processor", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
