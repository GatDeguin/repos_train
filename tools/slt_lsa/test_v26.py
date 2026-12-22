import hashlib
import unittest

import numpy as np

from .v26_data import validate
from .v26_guard import criteria
from .v26_model import Kernel, Reader, describe, hide, locate, probes, suffixes
from .v26_pairs import mask, pairs


class TestV26(unittest.TestCase):
    def setUp(self):
        a = np.zeros((32, 505), np.float16)
        a[:, :202] = np.random.default_rng(41).normal(size=(32, 202))
        a[:, 404:] = 1
        self.x = a
        self.meta = {
            "sha": hashlib.sha256(a.tobytes()).hexdigest(),
            "n": 32,
            "face": 1.0,
            "shoulder": 1.0,
            "hand": 1.0,
            "ok": True,
        }

    def test_good(self):
        self.assertTrue(np.array_equal(validate(self.x, self.meta, 32), self.x))

    def test_bad(self):
        x = self.x.copy()
        x[0, 599 - 100] = 0.5
        with self.assertRaises(ValueError):
            validate(x, self.meta, 32)

    def test_bad_derivative(self):
        x = self.x.copy()
        x[3, 300] = 1
        with self.assertRaises(ValueError):
            validate(x, self.meta, 32)

    def test_corrupt(self):
        x = self.x.copy()
        x[0, 0] = 333
        with self.assertRaises(ValueError):
            validate(x, self.meta, 32)

    def test_missing_hand(self):
        with self.assertRaises(ValueError):
            validate(self.x, {**self.meta, "ok": False}, 32)

    def test_ignores_time(self):
        for a, b in zip(
            describe(self.x, seconds=3), describe(self.x, seconds=17), strict=True
        ):
            np.testing.assert_array_equal(a, b)

    def test_mask_only(self):
        y = self.x.copy()
        y[:, :202] = 0
        np.testing.assert_array_equal(
            describe(self.x, "mask")[0], describe(y, "mask")[0]
        )

    def test_time_only(self):
        np.testing.assert_array_equal(
            describe(self.x, "duration", 4)[0], describe(self.x * 0, "duration", 4)[0]
        )

    def test_unordered(self):
        for a, b in zip(
            describe(self.x, "unordered"),
            describe(self.x[::-1], "unordered"),
            strict=True,
        ):
            np.testing.assert_allclose(a, b, atol=1.0e-10)

    def test_signed_time(self):
        self.assertGreater(
            sum(
                np.linalg.norm(a - b)
                for a, b in zip(describe(self.x), describe(self.x[::-1]), strict=True)
            ),
            0.01,
        )

    def test_null(self):
        self.assertTrue(all(np.isfinite(z).all() for z in describe(self.x * 0)))

    def test_hide(self):
        y = hide(self.x, (3, 11))
        self.assertTrue(np.all(y[3:11, 421:463] == 0))
        self.assertTrue(np.all(y[3:11, 415:417] == 0))
        self.assertTrue(np.all(y[3:11, 411:413] == 1))
        self.assertTrue(np.array_equal(y[11:], self.x[11:]))

    def test_bad_bounds(self):
        with self.assertRaises(ValueError):
            hide(self.x, (-1, 3))

    def test_region(self):
        y = mask(self.x, (0, 8), "digits")
        self.assertTrue(y[:8, 421].all() and not y[:8, 422:442].any())

    def test_reversal(self):
        z = probes(self.x, {"mask_span": [2, 10], "mask_control": [10, 18]})
        for k in ["removed_inverted", "removed_mixed"]:
            self.assertEqual(
                sorted(a.tobytes() for a in self.x), sorted(a.tobytes() for a in z[k])
            )
            self.assertTrue(np.array_equal(z[k][10:], self.x[10:]))

    def test_label_schema(self):
        self.assertEqual(
            suffixes(["a b", "c d e"]), [["b", "a", "", ""], ["e", "d", "c", ""]]
        )

    def test_kernel(self):
        x = [describe(self.x), describe(self.x[::-1]), describe(self.x * 0)]
        a = Kernel(x).matrix(x)
        np.testing.assert_allclose(a, a.T)
        self.assertGreaterEqual(float(np.linalg.eigvalsh(a)[0]), -1e-8)

    def test_windows(self):
        m = Reader([(self.x, 1, "a b"), (self.x[::-1], 2, "c d")], [])
        z = locate(self.x, m)
        self.assertGreaterEqual(abs(z["mask_span"][0] - z["mask_control"][0]), 8)

    def test_pairs(self):
        rows = {a + b: {"ref": a + " " + b} for a in "abc" for b in "123"}
        q = list(pairs(rows))
        self.assertEqual(len(q), 18)
        self.assertEqual(sum(v[2] == "size" for v in q), 9)

    def test_decision(self):
        fake = {
            "summary": {
                "both": {
                    "exact": 0,
                    "pairs": {k: {"exact": 0} for k in ("size", "object")},
                }
            }
        }
        scores = dict.fromkeys(
            ["free", "middle", "static", "shuffled", "duration", "unordered"], fake
        )
        d = criteria(
            scores, {"selective": {}, "negative": {0: {"native": {"free": 1}}}}
        )
        self.assertFalse(any(d.values()))


class TestConfidence(unittest.TestCase):
    def test_partial_order(self):
        from .v26_confidence import dominates

        self.assertTrue(dominates([1, 2], [1, 2]))
        self.assertFalse(dominates([2, 1], [1, 2]))
        with self.assertRaises(ValueError):
            dominates([1], [1, 2])

    def test_margin(self):
        from .v26_confidence import coordinates

        d = {"prefix": {"x": 1, "y": 0, "z": -1}, "scores": {"a": 1, "b": 1, "c": -1}}
        self.assertEqual(coordinates(d, "both"), [1, 1, 1, 0])
        d["prefix"]["z"] = float("nan")
        with self.assertRaises(ValueError):
            coordinates(d, "gap")

    def test_one_witness_for_both(self):
        from .v26_confidence import bound

        def ex(x):
            v = {"a": x, "b": 0, "c": 0}
            return {"prefix": v, "scores": v}

        t = {"fixed": ex(1), "native": ex(1)}
        n = {
            "p": {"fixed": ex(2), "native": ex(0)},
            "q": {"fixed": ex(0), "native": ex(2)},
        }
        self.assertEqual(bound(t, n, ["fixed", "native"], "max")["witnesses"], [])
        self.assertEqual(bound(t, n, ["fixed"], "max")["witnesses"], ["p"])
