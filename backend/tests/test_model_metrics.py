from __future__ import annotations

import unittest

import numpy as np

from backend.app.services.model import (
    LinearFraudModel,
    best_f1_threshold,
    f1_score_at_threshold,
    pr_auc_score,
    roc_auc_score,
)


def _brute_force_best_f1(y_true, y_score):
    """Reference implementation for the vectorized threshold sweep."""
    best_t, best_f = 0.5, -1.0
    for t in sorted(set(float(s) for s in y_score)):
        f = f1_score_at_threshold(y_true, y_score, t)
        if f > best_f:
            best_f, best_t = f, t
    return best_t, best_f


class MetricTests(unittest.TestCase):
    def test_roc_auc_perfect_and_reversed(self) -> None:
        y = [0, 0, 1, 1]
        self.assertAlmostEqual(roc_auc_score(y, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(roc_auc_score(y, [0.9, 0.8, 0.2, 0.1]), 0.0)

    def test_roc_auc_all_equal_scores_gives_half(self) -> None:
        # Tie-aware: with identical scores, midranks make AUC exactly 0.5.
        # The previous rank-sum implementation would miscount ties.
        y = [1, 0, 1, 0, 1, 0]
        self.assertAlmostEqual(roc_auc_score(y, [0.5] * 6), 0.5)

    def test_roc_auc_with_known_ties(self) -> None:
        # Pair-counting reference: 3 pos x 3 neg = 9 pairs.
        # Scores: pos (0.4, 0.4, 0.9), neg (0.1, 0.4, 0.8)
        # wins: 0.4>0.1 twice, 0.9>all three, 0.4(tie) half credit each vs 0.4...
        y = [1, 1, 1, 0, 0, 0]
        s = [0.4, 0.4, 0.9, 0.1, 0.4, 0.8]
        # manual Mann-Whitney: concordant=.5*ties, count wins
        wins = ties = pairs = 0
        for i in range(3):
            for j in range(3, 6):
                pairs += 1
                if s[i] > s[j]:
                    wins += 1
                elif s[i] == s[j]:
                    ties += 1
        expected = (wins + 0.5 * ties) / pairs
        self.assertAlmostEqual(roc_auc_score(y, s), expected, places=10)

    def test_roc_auc_degenerate_single_class(self) -> None:
        self.assertAlmostEqual(roc_auc_score([0, 0, 0], [0.1, 0.5, 0.9]), 0.5)

    def test_pr_auc_bounds_and_perfect(self) -> None:
        area = pr_auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertGreaterEqual(area, 0.99)
        self.assertLessEqual(area, 1.0 + 1e-9)

    def test_f1_at_threshold(self) -> None:
        y = [1, 1, 0, 0, 1]
        s = [0.9, 0.6, 0.7, 0.1, 0.2]
        # preds at 0.5: {0,1,2} -> tp=2 fp=1 fn=1 -> P=.667 R=.667 F1=.667
        self.assertAlmostEqual(f1_score_at_threshold(y, s, 0.5), 2 * (2 / 3) * (2 / 3) / ((2 / 3) + (2 / 3)))

    def test_best_f1_matches_brute_force(self) -> None:
        rng = np.random.default_rng(11)
        for trial in range(5):
            n = 400
            y = (rng.random(n) < 0.15).astype(int)
            s = np.clip(rng.normal(y * 0.35 + 0.2, 0.3, n), 0, 1)
            # inject ties, the historical weak spot
            s = np.round(s, 2)
            t_vec, f_vec = best_f1_threshold(y, s)
            t_brute, f_brute = _brute_force_best_f1(y, s)
            self.assertAlmostEqual(f_vec, f_brute, places=9, msg=f"trial {trial}")
            self.assertAlmostEqual(f1_score_at_threshold(y, s, t_vec), f_vec, places=9)


class LinearModelTests(unittest.TestCase):
    def test_learns_separable_signal_and_explains(self) -> None:
        rng = np.random.default_rng(5)
        n = 500
        X = rng.normal(0, 1, (n, 3))
        y = (X[:, 0] * 2.0 + X[:, 1] * -1.5 + rng.normal(0, 0.4, n) > 0.5).astype(int)
        model = LinearFraudModel.fit(X, y, ["a", "b", "c"], epochs=300)
        pos = model.predict_proba(X[y == 1]).mean()
        neg = model.predict_proba(X[y == 0]).mean()
        self.assertGreater(pos, neg)
        feats = {"a": 3.0, "b": -2.0, "c": 0.0}
        contribs = model.top_contributions(feats, top_n=3)
        self.assertEqual(len(contribs), 3)
        self.assertEqual({c["name"] for c in contribs}, {"a", "b", "c"})
        # For a linear model the SHAP decomposition is additive around the
        # standardized logit; top feature by |contribution| should be the
        # strongest positive driver.
        self.assertEqual(contribs[0]["name"], "a")

    def test_save_load_roundtrip(self) -> None:
        import tempfile
        from pathlib import Path

        rng = np.random.default_rng(6)
        X = rng.normal(0, 1, (120, 2))
        y = (X[:, 0] > 0).astype(int)
        model = LinearFraudModel.fit(X, y, ["x", "y"])
        model.threshold = 0.42
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.pkl"
            model.save(path)
            loaded = LinearFraudModel.load(path)
        self.assertEqual(loaded.threshold, 0.42)
        feats = {"x": 1.5, "y": -0.2}
        self.assertAlmostEqual(model.predict_one(feats), loaded.predict_one(feats), places=12)


if __name__ == "__main__":
    unittest.main()
