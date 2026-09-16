from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Dict, List, Sequence, Tuple

# Kaggle IEEE-CIS TransactionDT is seconds since ~2017-12-01, not unix epoch.
KAGGLE_DT_REFERENCE_DEFAULT = 1_512_086_400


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


NIGHT_HOURS = {23, 0, 1, 2, 3, 4, 5}


def generate_synthetic_transactions(rows: int = 20000, seed: int = 7) -> List[RawTransaction]:
    """Seeded transaction stream whose fraud signal a velocity-aware model can
    learn:

    - Organic traffic: steady per-card cadence, low base fraud rate driven by a
      logit over time-of-day, email domain, product code, device and amount.
    - Card-testing episodes (~1%): a stolen card fires a burst of tiny
      authorization attempts within a couple of minutes, closing with one
      large fraudulent charge — the classic pattern velocity features exist to
      catch, so ``velocity_card_10m``/``velocity_card_1h`` become genuinely
      predictive instead of decorative.
    """
    rng = random.Random(seed)
    cards = [f"{1000 + i}" for i in range(600)]
    card4_choices = ["visa", "mastercard", "discover", "american express"]
    card6_choices = ["credit", "debit", "charge card"]
    email_choices = ["gmail.com", "yahoo.com", "outlook.com", "proton.me", "corp.local", "mailinator.com"]
    stolen_email_choices = ["mailinator.com", "proton.me"]
    product_choices = ["W", "H", "C", "S", "R"]

    rows_out: List[RawTransaction] = []
    ts = 1_700_000_000
    idx = 0

    def make(card1: str, email: str, device_type: str, product_cd: str, amount: float, at: int, fraud: int) -> RawTransaction:
        return RawTransaction(
            transaction_id=f"syn_{idx:07d}",
            transaction_amt=round(amount, 2),
            card1=card1,
            card4=rng.choices(card4_choices, weights=[0.48, 0.28, 0.08, 0.16], k=1)[0],
            card6=rng.choices(card6_choices, weights=[0.72, 0.25, 0.03], k=1)[0],
            addr1=rng.randint(100, 900),
            addr2=0,
            p_emaildomain=email,
            product_cd=product_cd,
            device_type=device_type,
            device_info=rng.choice(["windows", "macos", "android", "ios", "linux"]),
            transaction_dt=at,
            is_fraud=fraud,
        )

    while idx < rows:
        ts += rng.randint(2, 60)
        idx_start = idx
        if rng.random() < 0.012 and rows - idx > 3:
            card = rng.choice(cards)
            email = rng.choice(stolen_email_choices)
            product = rng.choice(["H", "R"])
            burst_ts = ts
            k = rng.randint(2, 6)
            for j in range(k):
                if idx >= rows:
                    break
                burst_ts += rng.randint(5, 25)
                if j == k - 1:
                    amount = rng.uniform(150.0, 950.0)
                    fraud = int(rng.random() < 0.85)
                else:
                    amount = rng.uniform(0.5, 9.99)
                    fraud = int(rng.random() < 0.6)
                rows_out.append(make(card, email, "mobile", product, amount, burst_ts, fraud))
                idx += 1
            ts = burst_ts
            if idx == idx_start:
                continue
            continue

        card1 = rng.choice(cards)
        product_cd = rng.choice(product_choices)
        email = rng.choices(email_choices, weights=[0.40, 0.22, 0.16, 0.06, 0.08, 0.08], k=1)[0]
        device_type = rng.choices(["desktop", "mobile"], weights=[0.7, 0.3], k=1)[0]
        base_amount = rng.lognormvariate(4.0, 0.8)
        nighttime = int((ts // 3600) % 24 in NIGHT_HOURS)
        suspicious_email = int(email in {"mailinator.com", "corp.local", "proton.me"})
        risky_product = int(product_cd in {"H", "R"})
        mobile = int(device_type == "mobile")
        high_amount = int(base_amount > 350)
        fraud_logit = (
            -3.9
            + 0.9 * nighttime
            + 0.9 * suspicious_email
            + 0.7 * risky_product
            + 0.5 * mobile
            + 0.8 * high_amount
            + 0.35 * (card1 in cards[:60])
            + rng.gauss(0, 0.7)
        )
        fraud_prob = 1 / (1 + math.exp(-fraud_logit))
        is_fraud = int(rng.random() < fraud_prob)
        if is_fraud:
            base_amount *= rng.uniform(1.4, 3.0)
        row = make(card1, email, device_type, product_cd, base_amount, ts, is_fraud)
        # keep organic addr1/addr2 close (no systematic mismatch)
        addr1 = rng.randint(100, 900)
        row.addr1 = addr1
        row.addr2 = max(0, addr1 + rng.randint(-7, 7))
        rows_out.append(row)
        idx += 1
    return rows_out


def load_transactions(
    path: Path | str | None,
    max_rows: int | None = None,
    dt_reference: int = KAGGLE_DT_REFERENCE_DEFAULT,
    synthetic_rows: int = 20000,
) -> List[RawTransaction]:
    if not path:
        return generate_synthetic_transactions(rows=synthetic_rows)
    resolved = Path(path)
    if not resolved.exists():
        return generate_synthetic_transactions(rows=synthetic_rows)

    records: List[RawTransaction] = []
    cap = max_rows if max_rows and max_rows > 0 else None
    with resolved.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            if cap is not None and idx >= cap:
                break
            kaggle_dt = row.get("TransactionDT")
            if kaggle_dt is not None:
                transaction_dt = _safe_int(kaggle_dt, idx) + dt_reference
            else:
                transaction_dt = _safe_int(row.get("transaction_dt"), idx)
            records.append(
                RawTransaction(
                    transaction_id=str(row.get("TransactionID") or row.get("transaction_id") or f"csv_{idx}"),
                    transaction_amt=_safe_float(row.get("TransactionAmt") or row.get("transaction_amt"), 0.0),
                    card1=str(row.get("card1") or "0"),
                    card4=str(row.get("card4") or "visa"),
                    card6=str(row.get("card6") or "credit"),
                    addr1=_safe_int(row.get("addr1"), 0),
                    addr2=_safe_int(row.get("addr2"), 0),
                    p_emaildomain=str(row.get("P_emaildomain") or row.get("p_emaildomain") or "unknown"),
                    product_cd=str(row.get("ProductCD") or row.get("product_cd") or "W"),
                    device_type=str(row.get("DeviceType") or row.get("device_type") or "desktop"),
                    device_info=str(row.get("DeviceInfo") or row.get("device_info") or "generic"),
                    transaction_dt=transaction_dt,
                    is_fraud=_safe_int(row.get("isFraud") or row.get("is_fraud"), 0),
                )
            )
    if not records:
        return generate_synthetic_transactions(rows=synthetic_rows)
    return records


def time_split(
    records: Sequence[RawTransaction],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[List[RawTransaction], List[RawTransaction], List[RawTransaction]]:
    """Chronological 70/15/15 split. Fraud data drifts with calendar time, so
    train must precede validation which must precede the test window; random
    splits would leak future information backwards."""
    if round(train_ratio + val_ratio + test_ratio, 4) != 1.0:
        raise ValueError("split ratios must sum to 1.0")
    ordered = sorted(records, key=lambda item: item.transaction_dt)
    total = len(ordered)
    train_end = max(1, int(total * train_ratio))
    val_end = max(train_end + 1, int(total * (train_ratio + val_ratio)))
    return ordered[:train_end], ordered[train_end:val_end], ordered[val_end:]


# Backwards-compatible alias for the previous (misleading) name.
stratified_time_split = time_split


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

    card_stats = {card: summary(values) for card, values in by_card.items()}
    product_stats = {product: summary(values) for product, values in by_card_product.items()}
    baselines = {
        "global": summary(all_amounts),
        "card1": {card: stats["mean"] for card, stats in card_stats.items()},
        "card1_std": {card: stats["std"] for card, stats in card_stats.items()},
        "card1_median": {card: stats["median"] for card, stats in card_stats.items()},
        "product_cd": {product: stats["mean"] for product, stats in product_stats.items()},
    }
    return baselines


def dump_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))
