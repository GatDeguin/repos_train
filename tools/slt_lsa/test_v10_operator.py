"""Small deterministic checks for the auxiliary V10 visual probe."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .transfer import digest
from .v10_operator import (
    PLAN,
    Specialist,
    calibrate,
    coefficients,
    features,
    fill,
    kernel,
    matrices,
    pair_quality,
    prepare,
    rank,
)


class OperatorTests(unittest.TestCase):
    def test_heldout_clip_not_used_to_normalize(self):
        x = np.array([[1.0], [3.0], [100.0]])
        state, k = prepare({"head": x}, np.array([0, 1]), np.array([2]))
        np.testing.assert_allclose(state["head_mu"], [2.0])
        np.testing.assert_allclose(state["head_scale"], [1.0])
        self.assertEqual(k["head"][1].shape, (1, 2))

    def test_interpolation_does_not_differentiate_missing_positions(self):
        x = np.array([[2.0], [200.0], [6.0]])
        np.testing.assert_allclose(
            fill(x, np.array([True, False, True])), [[2.0], [4.0], [6.0]]
        )
        np.testing.assert_allclose(fill(x, np.zeros(3, bool)), np.zeros((3, 1)))
        for n in (1, 12):
            v = features(np.zeros((n, 1276)))
            self.assertTrue(all(np.isfinite(x).all() for x in v.values()))
        with self.assertRaises(ValueError):
            features(np.zeros((10, 505)))
        with self.assertRaises(ValueError):
            features(np.full((12, 1276), np.nan))

    def test_ridge_matches_point_and_pairwise_normal_equations(self):
        y = np.array([[1, 0], [0, 0], [0, 1], [0, 0]], float)
        x = np.random.default_rng(81).standard_normal((4, 7))
        k = kernel(x, x)
        diff = np.array([[1, -1, 0, 0], [0, 0, 1, -1]])
        weight = np.eye(4) + 2 * diff.T @ diff
        expected = np.linalg.solve(weight @ k + np.eye(4), weight @ (y - y.mean(0)))
        np.testing.assert_allclose(
            coefficients(k, np.arange(4), y), expected, atol=1.0e-9
        )
        with self.assertRaises(ValueError):
            coefficients(k[:3, :3], np.arange(3), y)
        self.assertGreater(np.linalg.eigvalsh(k).min(), -1.0e-9)

    def test_bad_calibration_cannot_reverse_an_axis(self):
        y = np.array([[1, 0], [0, 1], [0, 0], [0, 0]], float)
        logits = np.column_stack((y[:, 0], 1 - y[:, 1]))
        _, a = calibrate(logits, y)
        self.assertGreater(a[0], 0)
        self.assertEqual(a[1], 0)

    def test_separate_axes_ties_and_unsupported_labels(self):
        y = np.array([[1, 0], [0, 0], [0, 0], [0, 1]], bool)
        p = pair_quality(y, y.astype(float))
        self.assertEqual(rank(p), (1.0, 1.0))
        q = pair_quality(y, np.zeros_like(y, float))
        self.assertEqual(rank(q), (0.5, 0.5))
        self.assertEqual(q["neg"]["ties"], 1)
        self.assertIsNone(pair_quality(y[:2], y[:2].astype(float))["q"]["acc"])
        with self.assertRaises(ValueError):
            pair_quality(y[:3], y[:3].astype(float))
        self.assertGreater(rank(q), rank({"neg": {"acc": 1.0}, "q": {"acc": 0.25}}))

    def test_inference_is_independent_of_batch_and_alias(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            random = np.random.default_rng(91)
            xs = [random.normal(size=(n, 1276)) for n in [12, 14, 29]]
            data = matrices(xs)
            state, _ = prepare(data, np.arange(3), [])
            for k in ("fusion", "availability", "scrambled"):
                state[k + "_w"] = random.normal(size=(3, 2))
                state[k + "_cal"] = np.eye(2)
            np.savez(root / "operator.npz", **state)
            (root / "plan.json").write_text(json.dumps(PLAN))
            cfg = {
                "plan": digest(root / "plan.json"),
                "selected": "fusion",
                "weights": digest(root / "operator.npz"),
            }
            (root / "model.json").write_text(json.dumps(cfg))
            model = Specialist(root)
            all_views = model.predict_all(xs)
            np.testing.assert_allclose(
                all_views["fusion"], model.predict(xs[::-1])[::-1], atol=1.0e-10
            )
            np.testing.assert_allclose(
                all_views["availability"][:1], model.predict(xs[:1], "availability")
            )
            with self.assertRaises(ValueError):
                model.predict(xs, "bad")
            (root / "operator.npz").write_bytes(b"wrong weights")
            with self.assertRaises(ValueError):
                Specialist(root)


if __name__ == "__main__":
    unittest.main()
