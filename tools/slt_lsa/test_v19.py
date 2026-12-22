"""Guard against time, label, coverage and episode shortcuts in the V19 pipeline."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import check_grad

from .test_v14 import clip
from .v19 import fold_id, inspect, training
from .v19_base import split
from .v19_content import combined, learn_mix
from .v19_model import apply, attributes, body, coverage, learn, objective, resample
from .v19_score import accuracy, confusion, weights


class Tests(unittest.TestCase):
    def test_clock(self):
        a = np.arange(20).reshape(10, 2)
        out = resample(a)
        self.assertEqual(out.shape, (64, 2))
        np.testing.assert_array_equal(out[[0, -1]], a[[0, -1]])

    def test_nan(self):
        a = np.ones((30, 2))
        a[:, 0] = np.nan
        with self.assertRaises(ValueError):
            resample(a)
        self.assertTrue(np.isnan(resample(a, True)[:, 0]).all())

    def test_no_hand_mask_shortcut(self):
        a = clip(96)
        b = a.copy()
        b[:, 421:463] = 0
        self.assertTrue((coverage(a) != coverage(b)).any())
        np.testing.assert_array_equal(body(a), body(b))

    def test_translation_scale_and_rotation(self):
        a = clip().astype(float)
        b = a.copy()
        p = b[:, :202].reshape(len(b), 101, 2)
        p[:] = p @ np.array([[0.0, 1.0], [-1.0, 0.0]]) * 1.7 + [4.0, 3.0]
        np.testing.assert_allclose(body(a), body(b), atol=1e-12)

    def test_arm_missing(self):
        x = clip()
        x[:25, 415] = 0
        with self.assertRaises(ValueError):
            body(x)

    def test_bad_shape(self):
        for x in (clip(23), clip()[:, :504], clip()[:, :507]):
            with self.assertRaises(ValueError):
                body(x)

    def test_bad_shoulders(self):
        x = clip()
        x[:, 14:18] = 0
        with self.assertRaises(ValueError):
            body(x)

    def test_short_gap(self):
        x = clip()
        x[30, 415] = 0
        self.assertTrue(np.isfinite(body(x)).all())

    def test_symmetric(self):
        a = body(clip())
        b = body(clip(75))
        np.testing.assert_array_equal(attributes(a, b), attributes(b, a))
        np.testing.assert_array_equal(attributes(a, a), np.zeros(56))

    def test_order(self):
        x = body(clip())
        d = attributes(x, x[::-1])
        self.assertLess(d[:28].max(), 1e-12)
        self.assertGreater(d[28:].sum(), 0)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            attributes(np.array([2.0]), np.array([np.nan]))
        with self.assertRaises(ValueError):
            apply(np.array([1.0]), {"coef": [np.nan], "threshold": 1.0})

    def test_nonnegative(self):
        z = np.array([[0.05, 1], [0.1, 1], [0.45, 1], [1, 1]])
        c = learn(z, [0, 0, 1, 1])
        self.assertGreater(c["coef"][0], 0)
        self.assertEqual(c["coef"][1], 0)
        self.assertTrue(apply(z[0], c)["same"])
        self.assertFalse(apply(z[-1], c)["same"])

    def test_support(self):
        for y in ([1, 1], [0, 0], [0, 2]):
            with self.assertRaises(ValueError):
                learn([[1.0], [2.0]], y)

    def test_gradient(self):
        x = np.arange(15).reshape(5, 3) / 10
        y = np.array([1, 0, 0, 1, 1])
        z = np.ones(4) / 4

        def val(p):
            return objective(p, x, y, np.ones(5) / 5)

        self.assertLess(check_grad(lambda p: val(p)[0], lambda p: val(p)[1], z), 1e-6)

    def test_tie(self):
        self.assertTrue(apply([1], {"coef": [1], "threshold": 1})["same"])

    def test_exclusion(self):
        rows = {
            i: {"split": "train" if i < 4 else "dev", "episode": str(i)}
            for i in range(5)
        }
        plan = [
            {"a": a, "b": b, "panel": tag}
            for a, b, tag in [
                (0, 1, "main"),
                (0, 2, "main"),
                (1, 4, "main"),
                (0, 3, "topic"),
                (3, 1, "main"),
            ]
        ]
        self.assertEqual(training(plan, rows, {"1", "3"}), [1])
        self.assertEqual(fold_id(["c", "b"]), fold_id(["b", "c"]))

    def test_exclude_linked(self):
        rows = [
            {"episode": s, "group": g}
            for s, g in [("a", 1), ("b", 1), ("c", 3), ("d", 4)]
        ]
        keep, _ = split(
            rows,
            [{"episode": "a"}],
            {"train": [], "dev": [{"views": [{"episode": "d"}]}]},
        )
        self.assertEqual(keep, [2])

    def test_full_or_empty(self):
        self.assertEqual(confusion([0, 0, 1], [0, 0, 0])["balanced"], 0.5)
        self.assertIsNone(confusion([0], [0])["balanced"])
        with self.assertRaises(ValueError):
            confusion([], [])

    def test_episode_sampling(self):
        y = np.arange(7) % 2 == 0
        w, loo = weights([[i, (i + 1) % 7] for i in range(7)])
        self.assertEqual(w.shape, (5000, 7))
        np.testing.assert_array_equal(loo.sum(1), [5] * 7)
        self.assertTrue((accuracy(y, y, w) == 1).all())

    def test_two_takes(self):
        with patch(
            "slt_lsa.v19.inventory",
            return_value=(
                [{"idx": 1, "episode": "a"}, {"idx": 2, "episode": "a"}],
                [],
                {},
            ),
        ):
            for i, j in [(1, 1), (1, 2), (1, 3)]:
                with self.assertRaises(ValueError):
                    inspect(Path("."), i, j)

    def test_content_blocks(self):
        a = {"v19": body(clip()), "v18": np.ones((6, 96))}
        z = combined(a, a)
        self.assertEqual(len(z), 824)
        self.assertEqual(z.sum(), 0)
        model = learn_mix([z, z + 1], [0, 1])
        self.assertTrue(apply(z, model)["same"])
        self.assertFalse(apply(z + 1, model)["same"])
