"""Качественные проверки модели: чувствительность, ансамбль, инварианты, batch."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import FraudModel, _extract_probs

MODELS_DIR = "models"
GOLDEN_PATH = Path(__file__).resolve().parent / "golden.json"

# «Нормальный» вектор (порядок из feature_names.json)
NORMAL = np.array([[
    5, 2, 1.0, 1, 1, 1, 0,
    0, 0, 1.0, 1.0, 0.4, 7,
    1, 0, 0, 0,
    1.0, 0.1, 1.0, 0.1,
]], dtype=np.float32)

# «Мошеннический» вектор: высокие distance/ratio, online, без chip/pin
FRAUD_LIKE = np.array([[
    200, 150, 10.0, 0, 0, 0, 1,
    5, 2.3, 100.0, 3.16, 0.75, 350,
    0, 0, 1, 1,
    8, 2, 5, 2,
]], dtype=np.float32)


class TestModelQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = FraudModel(MODELS_DIR)

    def test_sensitivity(self):
        """fraud-like должен давать заметно большую p_fraud, чем normal."""
        p_n = self.m.predict(NORMAL)["probabilities"][0, 1]
        p_f = self.m.predict(FRAUD_LIKE)["probabilities"][0, 1]
        print(f"\n  p_fraud normal={p_n:.4f}, fraud_like={p_f:.4f}")
        self.assertGreater(p_f, p_n + 0.05,
                           f"model not sensitive: normal={p_n}, fraud={p_f}")

    def test_ensemble_consistency(self):
        """Все 4 модели дают корректные вероятности: sum≈1, в [0,1], не идентичны."""
        X = self.m.preprocess(FRAUD_LIKE)
        probs_per_model = []
        for fname, sess, inp in self.m.model_sessions:
            outs = sess.run(None, {inp: X})
            p = _extract_probs(outs, n_classes=2)
            self.assertTrue(np.all(np.isfinite(p)), f"{fname}: NaN/Inf")
            self.assertTrue(np.all((p >= 0) & (p <= 1)), f"{fname}: out of [0,1]")
            self.assertTrue(np.allclose(p.sum(axis=1), 1.0, atol=1e-4),
                            f"{fname}: sum != 1 ({p.sum(axis=1)})")
            probs_per_model.append((fname, p[:, 1]))

        # не все модели идентичны
        pvals = [v[0] for _, v in probs_per_model]
        self.assertGreater(max(pvals) - min(pvals), 1e-6,
                           f"all models give same prob: {probs_per_model}")

    def test_invariants(self):
        """label = argmax(probs), probs в [0,1], sum=1."""
        res = self.m.predict(FRAUD_LIKE)
        probs = res["probabilities"]
        labels = res["label"]
        self.assertTrue(np.all((probs >= 0) & (probs <= 1)))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-5))
        self.assertTrue(np.array_equal(labels, np.argmax(probs, axis=1)))

    def test_batch_consistency(self):
        """batch=1 и batch=N с одинаковыми входами дают одинаковые вероятности."""
        p1 = self.m.predict(NORMAL)["probabilities"]
        X3 = np.repeat(NORMAL, 3, axis=0)
        p3 = self.m.predict(X3)["probabilities"]
        self.assertLess(np.max(np.abs(p1[0] - p3[0])), 1e-6)
        self.assertLess(np.max(np.abs(p3[0] - p3[1])), 1e-6)

    def test_golden(self):
        """Сравнение с эталоном; если golden.json нет — генерируется."""
        rng = np.random.default_rng(42)
        cases = [NORMAL, FRAUD_LIKE] + [
            rng.random((1, 21)).astype(np.float32) for _ in range(5)
        ]
        actual = [self.m.predict(x)["probabilities"].tolist() for x in cases]

        if not GOLDEN_PATH.exists():
            GOLDEN_PATH.write_text(json.dumps({
                "cases": [x.tolist() for x in cases],
                "expected_probs": actual,
            }, indent=2))
            self.skipTest(f"golden.json created at {GOLDEN_PATH}; rerun to compare")

        golden = json.loads(GOLDEN_PATH.read_text())
        expected = golden["expected_probs"]
        self.assertEqual(len(expected), len(actual))
        for i, (e, a) in enumerate(zip(expected, actual)):
            diff = np.max(np.abs(np.array(e) - np.array(a)))
            self.assertLess(diff, 1e-4, f"case {i}: max|diff|={diff}")


if __name__ == "__main__":
    unittest.main(verbosity=2)