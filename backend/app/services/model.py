from __future__ import annotations

import json
import math
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

try:
    import xgboost as xgb  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    xgb = None


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -40, 40)
    return 1.0 / (1.0 + np.exp(-clipped))


def roc_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    pairs = sorted(zip(y_score, y_true), key=lambda item: item[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    for rank, (_, label) in enumerate(pairs, start=1):
        if label:
            rank_sum += rank
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pr_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    order = np.argsort(-np.asarray(y_score))
    y = np.asarray(y_true)[order]
    tp = 0
    fp = 0
    n_pos = max(1, int(np.sum(y)))
    precision = [1.0]
    recall = [0.0]
    for label in y:
        if label:
            tp += 1
        else:
            fp += 1
        precision.append(tp / max(1, tp + fp))
        recall.append(tp / n_pos)
    precision.append(0.0)
    recall.append(1.0)
    area = 0.0
    for idx in range(1, len(recall)):
        area += (recall[idx] - recall[idx - 1]) * precision[idx]
    return float(area)


def f1_score_at_threshold(y_true: Sequence[int], y_score: Sequence[float], threshold: float) -> float:
    tp = fp = fn = 0
    for truth, score in zip(y_true, y_score):
        pred = int(score >= threshold)
        if pred and truth:
            tp += 1
        elif pred and not truth:
            fp += 1
        elif not pred and truth:
            fn += 1
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def best_f1_threshold(y_true: Sequence[int], y_score: Sequence[float]) -> Tuple[float, float]:
    candidates = sorted(set(float(score) for score in y_score))
    if not candidates:
        return 0.5, 0.0
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        f1 = f1_score_at_threshold(y_true, y_score, threshold)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return best_threshold, best_f1


@dataclass
class LinearFraudModel:
    feature_names: List[str]
    mean_: np.ndarray
    scale_: np.ndarray
    weights: np.ndarray
    intercept: float
    threshold: float = 0.52
    metadata: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Sequence[str],
        learning_rate: float = 0.08,
        epochs: int = 240,
        l2: float = 1e-3,
        positive_weight: float | None = None,
    ) -> "LinearFraudModel":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        mean_ = np.mean(X, axis=0)
        scale_ = np.std(X, axis=0)
        scale_[scale_ < 1e-6] = 1.0
        Z = (X - mean_) / scale_
        weights = np.zeros(X.shape[1], dtype=float)
        intercept = 0.0
        pos_weight = positive_weight if positive_weight is not None else max(1.0, (len(y) - np.sum(y)) / max(1.0, np.sum(y)))
        for _ in range(epochs):
            logits = Z @ weights + intercept
            probs = sigmoid(logits)
            sample_weights = np.where(y > 0, pos_weight, 1.0)
            error = (probs - y) * sample_weights
            grad_w = (Z.T @ error) / len(y) + l2 * weights
            grad_b = float(np.mean(error))
            weights -= learning_rate * grad_w
            intercept -= learning_rate * grad_b
        model = cls(list(feature_names), mean_, scale_, weights, intercept)
        model.metadata["positive_weight"] = float(pos_weight)
        return model

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.scale_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = self.transform(X)
        return sigmoid(Z @ self.weights + self.intercept)

    def predict_one(self, feature_map: Dict[str, float]) -> float:
        vec = np.asarray([float(feature_map.get(name, 0.0)) for name in self.feature_names], dtype=float)
        return float(self.predict_proba(vec.reshape(1, -1))[0])

    def top_contributions(self, feature_map: Dict[str, float], top_n: int = 5) -> List[Dict[str, float]]:
        vec = np.asarray([float(feature_map.get(name, 0.0)) for name in self.feature_names], dtype=float)
        z = (vec - self.mean_) / self.scale_
        contributions = z * self.weights
        ranked = np.argsort(-np.abs(contributions))[:top_n]
        output = []
        for idx in ranked:
            output.append(
                {
                    "name": self.feature_names[idx],
                    "value": float(vec[idx]),
                    "shap_value": float(contributions[idx]),
                }
            )
        return output

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle)

    @classmethod
    def load(cls, path: Path) -> "LinearFraudModel":
        with path.open("rb") as handle:
            return pickle.load(handle)


@dataclass
class XGBoostFraudModel:
    feature_names: List[str]
    booster: Any
    threshold: float = 0.52
    metadata: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> "XGBoostFraudModel":
        if xgb is None:
            raise RuntimeError("xgboost is not installed")
        negative = max(1, int(np.sum(y == 0)))
        positive = max(1, int(np.sum(y == 1)))
        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=2,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            scale_pos_weight=negative / positive,
            random_state=42,
            n_jobs=4,
        )
        model.fit(X, y)
        return cls(
            feature_names=list(feature_names),
            booster=model,
            metadata={"positive_weight": float(negative / positive), "backend": "xgboost"},
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.booster.predict_proba(X)[:, 1], dtype=float)

    def predict_one(self, feature_map: Dict[str, float]) -> float:
        vec = np.asarray([float(feature_map.get(name, 0.0)) for name in self.feature_names], dtype=float)
        return float(self.predict_proba(vec.reshape(1, -1))[0])

    def top_contributions(self, feature_map: Dict[str, float], top_n: int = 5) -> List[Dict[str, float]]:
        vec = np.asarray([float(feature_map.get(name, 0.0)) for name in self.feature_names], dtype=float)
        try:
            import shap  # type: ignore

            values = shap.TreeExplainer(self.booster).shap_values(vec.reshape(1, -1))
            if isinstance(values, list):
                values = values[0]
            contributions = np.asarray(values).reshape(-1)
        except Exception:
            importances = np.asarray(getattr(self.booster, "feature_importances_", np.ones(len(self.feature_names))), dtype=float)
            contributions = importances * vec
        ranked = np.argsort(-np.abs(contributions))[:top_n]
        return [
            {
                "name": self.feature_names[idx],
                "value": float(vec[idx]),
                "shap_value": float(contributions[idx]),
            }
            for idx in ranked
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle)

    @classmethod
    def load(cls, path: Path) -> "XGBoostFraudModel":
        with path.open("rb") as handle:
            return pickle.load(handle)


def train_fraud_model(X: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> LinearFraudModel | XGBoostFraudModel:
    backend = os.getenv("MODEL_BACKEND", "auto").lower()
    if backend in {"auto", "xgboost"} and xgb is not None:
        return XGBoostFraudModel.fit(X, y, feature_names)
    return LinearFraudModel.fit(X, y, feature_names=feature_names)


def evaluate_model(model: LinearFraudModel | XGBoostFraudModel, X: np.ndarray, y: np.ndarray, threshold: float | None = None) -> Dict[str, float]:
    threshold = model.threshold if threshold is None else threshold
    scores = model.predict_proba(X)
    threshold, best_f1 = best_f1_threshold(y, scores) if threshold is None else (threshold, f1_score_at_threshold(y, scores, threshold))
    return {
        "roc_auc": roc_auc_score(y, scores),
        "pr_auc": pr_auc_score(y, scores),
        "f1": f1_score_at_threshold(y, scores, threshold),
        "best_f1": best_f1,
        "threshold": threshold,
    }
