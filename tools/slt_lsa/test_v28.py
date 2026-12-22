"""Unit checks on deterministic arrays, independent of experimental data."""

import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from .v28 import compare, score_peak
from .v28_confirm import consensus, intervene
from .v28_integrated import Integrated, compatible
from .v28_probe import edit
from .v28_reject import Filter
from .v28_sequence import costs, curves, encode, events, learn
from .v28_tasks import DEV, NEW, SUPPORT, config, interval
from .v28_video import video


class TestV28(unittest.TestCase):
    def test_disjoint(self):
        for mode in SUPPORT:
            buckets = config(mode)
            whole = [k for group in buckets for k in group]
            self.assertEqual(len(set(whole)), len(whole))
            self.assertFalse(set(whole) & set(NEW))

    def test_no_double_center(self):
        for rows in DEV.values():
            pts = set()
            for r in rows:
                a, b = interval(r, rows, True)
                q = {(r[0], i) for i in range(a, b)}
                self.assertFalse(q & pts)
                pts |= q

    def test_single_credit(self):
        row = ("x", 100, 200, "alpha")
        e = [
            {"score": s, "label": "alpha", "span": [i, i + 28]}
            for i, s in [(165, 0.62), (230, 0.77)]
        ]
        z = compare("x", [row], e)
        self.assertEqual([r["match"] for r in z], [100, None])

    def test_consensus(self):
        a = {"label": "name", "span": [8, 24]}
        for k, y in [(20, True), (21, False)]:
            b = dict(a, span=[8 + k, 24 + k])
            self.assertEqual(bool(consensus([a], [b])), y)
            self.assertFalse(consensus([a], [dict(b, label="other")]))

    def test_duration(self):
        self.assertTrue(compatible(28, 56))
        self.assertFalse(compatible(76, 28))
        self.assertFalse(compatible(0, 0))

    def test_bad_coverage(self):
        model = Integrated.__new__(Integrated)
        with self.assertRaises(ValueError):
            model.inspect([np.zeros((40, 505), "f2")] * 2)

    def test_weakest(self):
        p = np.array([[[0.0, 0.0]], [[0.0, 1.0]]])
        q = np.array([[[0.0, 0.0]], [[0.0, 4.0]]])
        np.testing.assert_array_equal(costs({"x": p}, {"x": q}), [[9.0]])

    def test_missing(self):
        x = encode([np.zeros((52, 505), "f2")] * 2)
        self.assertFalse(x["ok"].any())
        with self.assertRaises(ValueError):
            learn({"f": x}, {"key": [("f", 0, 55)]})

    def test_miss_not_nearest(self):
        x = {"x": np.ones((2, 5, 4)), "ok": np.zeros(5)}
        y = {"x": np.ones((2, 3, 4)), "scale": np.ones(3)}
        self.assertFalse(curves({"A": y}, x)["A"][0].any())

    def test_no_tie(self):
        x = {"span": np.array([[0, 12], [2, 14]])}
        row = (np.array([0.9, 0.6]), np.zeros(2, int))
        self.assertEqual(score_peak(x, {"A": row, "B": row}, 0, 20, 0.3)["raw"], "")

    def test_cut_and_suppression(self):
        x = {"span": np.array([[0, 20], [5, 25], [100, 128]])}
        row = (np.array([0.8, 0.9, 0.5]), np.zeros(3, int))
        self.assertEqual([p["span"] for p in events(x, {"alpha": row}, 0.5)], [[5, 25]])

    def test_approval(self):
        with self.assertRaises(ValueError):
            video(Path("missing.mp4"), Path("."))

    def test_perturb(self):
        z = np.zeros((11, 505), "f2")
        z[:, 76] = np.arange(11)
        z[:, 404:] = 1
        v = edit(z, [0, 3, 4], "wrist", "reverse")
        self.assertEqual(v[0, 76], 4)
        np.testing.assert_array_equal(v[:, 404:], z[:, 404:])
        np.testing.assert_array_equal(z[:, 76], np.arange(11))

    def test_pair(self):
        z = np.arange(12)
        a, b = intervene([z, z], 0, 8, "reverse")
        self.assertEqual(a.tolist()[:5], [3, 2, 1, 0, 4])
        np.testing.assert_array_equal(a, b)

    def test_gate(self):
        from unittest.mock import patch

        f = Filter.__new__(Filter)
        f.model = Mock()
        f.model.infer.return_value = {"gap": 0.8, "consensus": "x", "hypothesis": "x"}
        f.info = {"base": 0.1, "global": 0.8, "by_name": {"x": 0.8}}
        f.weights = {"mean": 0, "scale": 1, "w": np.ones(1), "bias": [0.0]}
        with patch.object(
            __import__(Filter.__module__, fromlist=["features"]),
            "features",
            side_effect=lambda m, x: (None, np.array([x])),
        ):
            a = f.call([1.0, -0.1])
            b = f.call([1.0, 0.1])
        self.assertFalse(a["G"] or a["R"] or a["global_cut"] or b["subtitle"])
        self.assertEqual(b["G"], "x")
