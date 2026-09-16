from __future__ import annotations

import json
import math
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import xgboost as xgb  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    xgb = None


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -40, 40)
    return 1.0 / (1.0 + np.exp(-clipped))


def roc_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    scores = np.asarray(y_score, dtype=float)
    labels = np.asarray(y_true, dtype=int)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    # Midranks: ties receive the average of their ordinal ranks (Mann-Whitney U).
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_sum = float(ranks[sorted_labels == 1].sum())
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
    truth = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_score, dtype=float) >= threshold
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def best_f1_threshold(y_true: Sequence[int], y_score: Sequence[float]) -> Tuple[float, float]:
    """Find the >=-threshold maximizing F1. Vectorized: sort once, sweep
    cumulative TP/FP. O(n log n) so it is safe on full-scale datasets."""
    scores = np.asarray(y_score, dtype=float)
    labels = np.asarray(y_true, dtype=float)
    if len(scores) == 0:
        return 0.5, 0.0
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    l = labels[order]
    tp = np.cumsum(l)
    fp = np.cumsum(1.0 - l)
    n_pos = float(l.sum())
    # A threshold flags everything scoring >= it, so F1 is only well defined at
    # the end of each tie group; evaluate the sweep at those boundaries.
    boundary = np.append(np.nonzero(np.diff(s))[0], len(s) - 1)
    tp_b = tp[boundary]
    fp_b = fp[boundary]
    precision = tp_b / np.maximum(1.0, tp_b + fp_b)
    recall = tp_b / n_pos if n_pos > 0 else np.zeros_like(tp_b)
    denom = precision + recall
    f1 = np.where(denom > 0, 2 * precision * recall / np.where(denom > 0, denom, 1.0), 0.0)
    k = int(np.argmax(f1))
    return float(s[boundary[k]]), float(f1[k])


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
        model.metadata["backend"] = "linear-numpy"
        return model

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.scale_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = self.transform(X)
        return sigmoid(Z @ self.weights + self.intercept)

    def prewarm(self) -> None:
        # Linear model needs no explainer construction.
        return None

    def predict_one(self, feature_map: Dict[str, float]) -> float:
        vec = np.asarray([float(feature_map.get(name, 0.0)) for name in self.feature_names], dtype=float)
        return float(self.predict_proba(vec.reshape(1, -1))[0])

    def top_contributions(self, feature_map: Dict[str, float], top_n: int = 5) -> List[Dict[str, float]]:
        # For a linear model on standardized features, w*z is the exact
        # Shapley decomposition of the prediction around the base rate.
        vec = np.asarray([float(feature_map.get(name, 0.0)) for name in self.feature_names], dtype=float)
        z = (vec - self.mean_) / self.scale_
        contributions = z * self.weights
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
    def load(cls, path: Path) -> "LinearFraudModel":
        with path.open("rb") as handle:
            return pickle.load(handle)


@dataclass
class XGBoostFraudModel:
    feature_names: List[str]
    booster: Any
    threshold: float = 0.52
    metadata: Dict[str, float] = field(default_factory=dict)
    _explainer: Any = field(default=None, repr=False)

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

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        # TreeExplainer holds live references into the trees and is rebuilt lazily.
        state["_explainer"] = None
        return state

    def _get_explainer(self) -> Any:
        if self._explainer is None:
            try:
                import shap  # type: ignore

                self._explainer = shap.TreeExplainer(self.booster)
            except Exception:
                self._explainer = False
        return self._explainer

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.booster.predict_proba(X)[:, 1], dtype=float)

    def prewarm(self) -> None:
        # Build the SHAP TreeExplainer AND run one throwaway explanation so the
        # first flagged transaction on a live server pays neither the
        # multi-second construction cost nor the library's own first-call warmup.
        explainer = self._get_explainer()
        if explainer is not False:
            try:
                rng = np.random.default_rng(0)
                sample = {name: float(v) for name, v in zip(self.feature_names, rng.random(len(self.feature_names)) * 10.0)}
                self.top_contributions(sample, top_n=2)
            except Exception:
                pass

    def predict_one(self, feature_map: Dict[str, float]) -> float:
        vec = np.asarray([float(feature_map.get(name, 0.0)) for name in self.feature_names], dtype=float)
        return float(self.predict_proba(vec.reshape(1, -1))[0])

    def top_contributions(self, feature_map: Dict[str, float], top_n: int = 5) -> List[Dict[str, float]]:
        vec = np.asarray([float(feature_map.get(name, 0.0)) for name in self.feature_names], dtype=float)
        contributions: Optional[np.ndarray] = None
        explainer = self._get_explainer()
        if explainer is not False:
            try:
                values = explainer.shap_values(vec.reshape(1, -1))
                if isinstance(values, list):
                    values = values[1] if len(values) > 1 else values[0]
                contributions = np.asarray(values, dtype=float).reshape(-1)
            except Exception:
                contributions = None
        if contributions is None:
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


def evaluate_model(model: LinearFraudModel | XGBoostFraudModel, X: np.ndarray, y: np.ndarray, threshold: float) -> Dict[str, float]:
    scores = model.predict_proba(X)
    return {
        "roc_auc": roc_auc_score(y, scores),
        "pr_auc": pr_auc_score(y, scores),
        "f1": f1_score_at_threshold(y, scores, threshold),
        "best_f1": best_f1_threshold(y, scores)[1],
        "threshold": float(threshold),
    }
