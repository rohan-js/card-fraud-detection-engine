from __future__ import annotations

import math
from typing import Dict, Mapping

from .data import RawTransaction
from .feature_store import InMemoryFeatureStore


class FeatureEngineer:
    def __init__(self, risk_tables: Mapping[str, Mapping[str, float]], baselines: Mapping[str, Mapping[str, float]]) -> None:
        self.risk_tables = risk_tables
        self.baselines = baselines

    def _risk(self, table: str, value: str) -> float:
        return float(self.risk_tables.get(table, {}).get(value, 0.0))

    def extract(self, record: RawTransaction, store: InMemoryFeatureStore) -> Dict[str, float]:
        amount = float(record.transaction_amt)
        card_key = f"card1:{record.card1}"
        email_key = f"email:{record.p_emaildomain}"
        device_key = f"device:{record.device_type}"
        product_key = f"product:{record.product_cd}"

        card_snapshot = store.snapshot(card_key, record.transaction_dt)
        email_snapshot = store.snapshot(email_key, record.transaction_dt)
        device_snapshot = store.snapshot(device_key, record.transaction_dt)
        product_snapshot = store.snapshot(product_key, record.transaction_dt)

        card_mean = float(self.baselines.get("card1", {}).get(record.card1, self.baselines.get("global", {}).get("mean", amount)))
        card_std = float(self.baselines.get("card1_std", {}).get(record.card1, self.baselines.get("global", {}).get("std", 1.0)) or 1.0)
        card_median = float(self.baselines.get("card1_median", {}).get(record.card1, self.baselines.get("global", {}).get("median", amount)))

        hour = int((record.transaction_dt // 3600) % 24)
        # day_of_week uses the Monday=0 convention (epoch day 0 is a Thursday),
        # so is_weekend's {5, 6} really means Saturday/Sunday.
        day = int((record.transaction_dt // 86_400 + 3) % 7)

        features = {
            "amt": amount,
            "amt_log": math.log1p(amount),
            "amt_zscore_card": (amount - card_mean) / card_std,
            "amt_to_card_median_ratio": amount / max(1.0, card_median),
            "is_round_amount": float(amount % 100 == 0),
            "is_large_amount": float(amount > max(350.0, card_mean + 2 * card_std)),
            "product_risk_score": self._risk("product_cd", record.product_cd),
            "card_type_risk": self._risk("card4", record.card4),
            "email_domain_risk": self._risk("p_emaildomain", record.p_emaildomain),
            "device_type_risk": self._risk("device_type", record.device_type),
            "addr_mismatch": float(record.addr1 != record.addr2),
            "hour_of_day": float(hour),
            "is_night": float(hour in {23, 0, 1, 2, 3, 4, 5}),
            "day_of_week": float(day),
            "is_weekend": float(day in {5, 6}),
            "velocity_card_1m": card_snapshot["velocity_1m"],
            "velocity_card_10m": card_snapshot["velocity_10m"],
            "velocity_card_1h": card_snapshot["velocity_1h"],
            "velocity_card_24h": card_snapshot["velocity_24h"],
            "spend_card_1h": card_snapshot["spend_1h"],
            "spend_card_24h": card_snapshot["spend_24h"],
            "velocity_email_1h": email_snapshot["velocity_1h"],
            "velocity_device_1h": device_snapshot["velocity_1h"],
            "velocity_product_1h": product_snapshot["velocity_1h"],
            "amt_x_velocity": amount * card_snapshot["velocity_1h"],
            "high_velocity_and_large_amt": float(card_snapshot["velocity_1h"] > 5 and amount > max(350.0, card_mean + 2 * card_std)),
            "night_and_high_risk_product": float((hour in {23, 0, 1, 2, 3, 4, 5}) and self._risk("product_cd", record.product_cd) >= 0.35),
            "geo_proxy": abs(record.addr1 - record.addr2) / 1000.0,
            "product_velocity_combo": product_snapshot["velocity_1h"] * self._risk("product_cd", record.product_cd),
        }
        return features

    def explainable_names(self) -> list[str]:
        return [
            "amt",
            "amt_log",
            "amt_zscore_card",
            "amt_to_card_median_ratio",
            "is_round_amount",
            "is_large_amount",
            "product_risk_score",
            "card_type_risk",
            "email_domain_risk",
            "device_type_risk",
            "addr_mismatch",
            "hour_of_day",
            "is_night",
            "day_of_week",
            "is_weekend",
            "velocity_card_1m",
            "velocity_card_10m",
            "velocity_card_1h",
            "velocity_card_24h",
            "spend_card_1h",
            "spend_card_24h",
            "velocity_email_1h",
            "velocity_device_1h",
            "velocity_product_1h",
            "amt_x_velocity",
            "high_velocity_and_large_amt",
            "night_and_high_risk_product",
            "geo_proxy",
            "product_velocity_combo",
        ]
