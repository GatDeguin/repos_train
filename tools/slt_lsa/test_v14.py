"""Regression tests for admission, temporal descriptors and group exclusion."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from .v13_train import split
from .v14 import abstain, evidence
from .v14_data import load_pose, sha
from .v14_direction import arrow, assemble, signed
from .v14_model import descriptors, features, load_model, score, train
from .v14_score import evaluate
from .v14_single import certified, permits, statistics


def trace():
    face = [[0.45, 0.32, 0.1, 0.2, 0.9]]
    return [face] * 60, [0.0] * 60


def clip(n=60):
    rng = np.random.default_rng(14)
    x = np.zeros((n, 508), dtype="f2")
    x[:, :202] = rng.normal(0, 0.1, (n, 202))
    x[:, 14:18] = [0.5, 0, -0.5, 0]
    x[:, 132:134] = [-0.5, 0]
    x[:, 168:170] = [0.5, 0]
    x[:, 404:505] = 1
    return x


class SingleTest(unittest.TestCase):
    def test_no_motion_no_operators(self):
        x = clip()
        self.assertEqual(
            evidence(np.repeat(x[0:1], 60, axis=0)), (None, "sin_movimiento_observable")
        )
        self.assertEqual(evidence(np.zeros_like(x)), (None, "cobertura_insuficiente"))
        self.assertIsNone(evidence(x)[1])
        x[:18, 421:463] = 0
        self.assertEqual(evidence(x), (None, "interrupcion_de_seguimiento"))

    def test_pending_is_not_single(self):
        f, d = trace()
        s = {**statistics(f, d), "faces": f, "delta": d, "ok": True, "fps": 30.0}
        self.assertTrue(permits(s))
        review = {"ok": True, "reason": "revisado"}
        self.assertFalse(certified(s, None, 0, 60, 30))
        self.assertFalse(certified(s, {"ok": False}, 0, 60, 30))
        self.assertFalse(certified(s, review, 2, 60, 30))
        self.assertFalse(certified(s, review, 0, 60, 24))
        self.assertFalse(certified(s, review, 0, 59, 30))
        self.assertTrue(certified(s, review, 0, 60, 30))
        self.assertIsNone(abstain("pending")["text"])

    def test_second_face_even_once(self):
        f, d = trace()
        f[30] = f[30] * 2
        self.assertFalse(permits(statistics(f, d)))

    def test_jump_hole_or_cut(self):
        f, d = trace()
        f[30] = [[0.55, 0.32, 0.1, 0.2, 0.8]]
        self.assertFalse(permits(statistics(f, d)))
        f, d = trace()
        self.assertFalse(permits(statistics(f * 2 + [[]] * 11, d * 2 + [0.0] * 11)))
        d[0] = 0.12
        self.assertFalse(permits(statistics(f, d)))

    def test_empty_or_non_finite(self):
        with self.assertRaises(ValueError):
            statistics([], [])
        with self.assertRaises(ValueError):
            statistics([[]], [float("nan")])
        self.assertFalse(permits(statistics([[]] * 10, [0.0] * 10)))

    def test_tampered_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "one.npz"
            x = clip()
            stamp = sha(x.tobytes())
            np.savez(path, x=x)
            np.testing.assert_array_equal(load_pose(path, "one", stamp), x)
            with self.assertRaises(ValueError):
                load_pose(path, "other", stamp)
            x[1, 9] = 2
            np.savez(path, x=x)
            with self.assertRaises(ValueError):
                load_pose(path, "one", stamp)

    def test_no_jump_across_gap(self):
        y = np.r_[np.zeros(20), 77, np.ones(20)][:, None]
        self.assertFalse(descriptors(y, y != 77).any())
        self.assertTrue(descriptors(y, np.ones_like(y)).any())

    def test_reversal_blindness(self):
        a = clip()
        a[20:23, 404:] = 0
        np.testing.assert_allclose(features(a), features(a[::-1]), atol=1e-12)
        self.assertTrue(features(a).any())
        self.assertFalse(features(np.repeat(a[:1], 50, axis=0)).any())
        self.assertFalse(features(np.zeros_like(a)).any())

    def test_no_velocity_cache(self):
        a = clip()
        f = features(a)
        a[:, 202:404] = 500
        np.testing.assert_array_equal(features(a), f)

    def test_random_order_matters(self):
        a = clip()
        self.assertGreater(
            np.linalg.norm(
                features(a)
                - features(
                    a[::-1].copy()[np.random.default_rng(44).permutation(len(a))]
                )
            ),
            0.001,
        )

    def test_temporal_parity(self):
        a = clip()
        a[18:29, 404:] = 0
        z = arrow(a)
        self.assertGreater(np.linalg.norm(z), 0.001)
        np.testing.assert_allclose(z, -arrow(a[::-1]), atol=1e-12)
        x, _, k = assemble([a])
        self.assertFalse(x["static"].any() or x["blank"].any())
        self.assertEqual(x["forward"].shape[1], k + len(z))

    def test_direction_without_gaps(self):
        u = np.arange(30, dtype=float)[:, None]
        self.assertGreater(signed(u, u >= 0)[0], 0)
        self.assertLess(signed(u[::-1], u >= 0)[0], 0)
        self.assertFalse(signed(u, u < 0).any())

    def test_fit_isolation(self):
        x = np.arange(90, dtype=float).reshape(30, 3)
        y = np.array([[i % 2, i % 3 == 0] for i in range(len(x))], int)
        t = np.arange(20)
        c = np.arange(20, 26)
        m = train(x, y, t, c, np.ones(3))
        x[26:] += 1e4
        y[26:] = -1
        other = train(x, y, t, c, np.ones(3))
        np.testing.assert_array_equal(score(m, x), score(other, x))
        with self.assertRaises(ValueError):
            train(x, y, t, t, np.ones(3))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.npz"
            np.savez(p, **m)
            np.testing.assert_array_equal(score(load_model(p), x), score(m, x))

    def test_group_leak(self):
        with self.assertRaises(ValueError):
            split({"fold": list(range(5)), "groups": [0, 0, 1, 2, 3]}, 0)

    def test_insufficient_support_and_pair_leakage(self):
        clips = []
        pairs = {"neg": [], "question": []}
        for g in range(5):
            for i, (a, b) in enumerate([(1, 0), (0, 0), (0, 1), (0, 0)]):
                z = {
                    k: [2 * a - 1, 2 * b - 1] if k == "v14" else [-1, -1]
                    for k in [
                        "v14",
                        "refit",
                        "v13",
                        "blank",
                        "shuffle",
                        "permuted",
                        "availability",
                        "static",
                    ]
                }
                clips.append({"scores": z, "group": g, "fold": g, "y": [a, b]})
            pairs["neg"].append([4 * g, 4 * g + 1])
            pairs["question"].append([4 * g + 2, 4 * g + 3])
        r = {"pairs": pairs, "clips": clips}
        result = evaluate(r)
        self.assertFalse(result["passes_diagnostic"])
        self.assertEqual(result["axes"]["neg"]["metrics"]["blank"]["rank"]["rate"], 0.5)
        self.assertEqual(
            result["axes"]["question"]["metrics"]["v14"]["pair"]["both"], 5
        )
        pairs["neg"].append(pairs["neg"][0])
        with self.assertRaises(ValueError):
            evaluate(r)


if __name__ == "__main__":
    unittest.main()
