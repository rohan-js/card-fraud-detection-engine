from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass
class RawTransaction:
    transaction_id: str
    transaction_amt: float
    card1: str
    card4: str
    card6: str
    addr1: int
    addr2: int
    p_emaildomain: str
    product_cd: str
    device_type: str
    device_info: str
    transaction_dt: int
    is_fraud: int


def _safe_float(value: str | None, default: float = 0.0) -> float:
    try:
        return float(value) if value not in (None, "", "nan", "NaN") else default
    except (TypeError, ValueError):
        return default


def _safe_int(value: str | None, default: int = 0) -> int:
    try:
        return int(float(value)) if value not in (None, "", "nan", "NaN") else default
    except (TypeError, ValueError):
        return default


def generate_synthetic_transactions(rows: int = 6000, seed: int = 7) -> List[RawTransaction]:
    rng = random.Random(seed)
    cards = [f"{1000 + i}" for i in range(120)]
    card4_choices = ["visa", "mastercard", "discover", "american express"]
    card6_choices = ["credit", "debit", "charge card"]
    email_choices = ["gmail.com", "yahoo.com", "outlook.com", "proton.me", "corp.local", "mailinator.com"]
    product_choices = ["W", "H", "C", "S", "R"]
    device_types = ["desktop", "mobile"]
    device_infos = ["windows", "macos", "android", "ios", "linux"]

    rows_out: List[RawTransaction] = []
    ts = 1_700_000_000
    for idx in range(rows):
        card1 = rng.choice(cards)
        product_cd = rng.choice(product_choices)
        card4 = rng.choices(card4_choices, weights=[0.48, 0.28, 0.08, 0.16], k=1)[0]
        card6 = rng.choices(card6_choices, weights=[0.72, 0.25, 0.03], k=1)[0]
        email = rng.choices(email_choices, weights=[0.34, 0.21, 0.18, 0.09, 0.10, 0.08], k=1)[0]
        device_type = rng.choice(device_types)
        device_info = rng.choice(device_infos)
        addr1 = rng.randint(100, 900)
        addr2 = max(0, addr1 + rng.randint(-7, 7))
        base_amount = rng.lognormvariate(4.0, 0.8)
        nighttime = int((ts // 3600) % 24 in {23, 0, 1, 2, 3, 4, 5})
        suspicious_email = int(email in {"mailinator.com", "corp.local"})
        risky_product = int(product_cd in {"H", "R"})
        mobile = int(device_type == "mobile")
        high_amount = int(base_amount > 350)
        fraud_logit = (
            -3.2
            + 0.9 * nighttime
            + 0.8 * suspicious_email
            + 0.7 * risky_product
            + 0.5 * mobile
            + 0.6 * high_amount
            + 0.35 * (card4 == "discover")
            + 0.2 * (card6 == "charge card")
            + rng.gauss(0, 0.7)
        )
        fraud_prob = 1 / (1 + math.exp(-fraud_logit))
        is_fraud = int(rng.random() < fraud_prob)
        if is_fraud:
            base_amount *= rng.uniform(1.4, 3.0)
        rows_out.append(
            RawTransaction(
                transaction_id=f"syn_{idx:07d}",
                transaction_amt=round(base_amount, 2),
                card1=card1,
                card4=card4,
                card6=card6,
                addr1=addr1,
                addr2=addr2,
                p_emaildomain=email,
                product_cd=product_cd,
                device_type=device_type,
                device_info=device_info,
                transaction_dt=ts,
                is_fraud=is_fraud,
            )
        )
        ts += rng.randint(3, 120)
    return rows_out


def load_transactions(path: Path | str | None) -> List[RawTransaction]:
    if not path:
        return generate_synthetic_transactions()
    resolved = Path(path)
    if not resolved.exists():
        return generate_synthetic_transactions()

    records: List[RawTransaction] = []
    with resolved.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            records.append(
                RawTransaction(
                    transaction_id=str(row.get("TransactionID") or row.get("transaction_id") or f"csv_{idx}"),
                    transaction_amt=_safe_float(row.get("TransactionAmt"), 0.0),
                    card1=str(row.get("card1") or "0"),
                    card4=str(row.get("card4") or "visa"),
                    card6=str(row.get("card6") or "credit"),
                    addr1=_safe_int(row.get("addr1"), 0),
                    addr2=_safe_int(row.get("addr2"), 0),
                    p_emaildomain=str(row.get("P_emaildomain") or "unknown"),
                    product_cd=str(row.get("ProductCD") or "W"),
                    device_type=str(row.get("DeviceType") or "desktop"),
                    device_info=str(row.get("DeviceInfo") or "generic"),
                    transaction_dt=_safe_int(row.get("TransactionDT"), idx),
                    is_fraud=_safe_int(row.get("isFraud") or row.get("isfraud"), 0),
                )
            )
    if not records:
        return generate_synthetic_transactions()
    return records


def stratified_time_split(
    records: Sequence[RawTransaction],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[List[RawTransaction], List[RawTransaction], List[RawTransaction]]:
    if round(train_ratio + val_ratio + test_ratio, 4) != 1.0:
        raise ValueError("split ratios must sum to 1.0")
    ordered = sorted(records, key=lambda item: item.transaction_dt)
    total = len(ordered)
    train_end = max(1, int(total * train_ratio))
    val_end = max(train_end + 1, int(total * (train_ratio + val_ratio)))
    return ordered[:train_end], ordered[train_end:val_end], ordered[val_end:]


def build_risk_tables(records: Sequence[RawTransaction]) -> Dict[str, Dict[str, float]]:
    groups: Dict[str, Dict[str, List[int]]] = {
        "product_cd": {},
        "card4": {},
        "p_emaildomain": {},
        "device_type": {},
    }
    for record in records:
        for key, value in (
            ("product_cd", record.product_cd),
            ("card4", record.card4),
            ("p_emaildomain", record.p_emaildomain),
            ("device_type", record.device_type),
        ):
            groups[key].setdefault(value, []).append(record.is_fraud)

    tables: Dict[str, Dict[str, float]] = {}
    for key, values in groups.items():
        tables[key] = {
            category: round(sum(labels) / max(1, len(labels)), 6)
            for category, labels in values.items()
        }
    return tables


def build_baselines(records: Sequence[RawTransaction]) -> Dict[str, Dict[str, float]]:
    by_card: Dict[str, List[float]] = {}
    by_card_product: Dict[str, List[float]] = {}
    all_amounts = [record.transaction_amt for record in records]
    for record in records:
        by_card.setdefault(record.card1, []).append(record.transaction_amt)
        by_card_product.setdefault(record.product_cd, []).append(record.transaction_amt)

    def summary(values: Sequence[float]) -> Dict[str, float]:
        if not values:
            return {"mean": 0.0, "std": 1.0, "median": 0.0}
        spread = pstdev(values) if len(values) > 1 else 1.0
        return {
            "mean": round(mean(values), 6),
            "std": round(spread if spread > 1e-6 else 1.0, 6),
            "median": round(median(values), 6),
        }

    baselines = {
        "global": summary(all_amounts),
        "card1": {card: summary(values)["mean"] for card, values in by_card.items()},
        "card1_std": {card: summary(values)["std"] for card, values in by_card.items()},
        "card1_median": {card: summary(values)["median"] for card, values in by_card.items()},
        "product_cd": {product: summary(values)["mean"] for product, values in by_card_product.items()},
    }
    return baselines


def dump_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))
