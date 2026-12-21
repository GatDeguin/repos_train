"""Frame selection, missingness, interventions, labels and rejection of shortcuts."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .test_v14 import clip
from .v17 import clock, probe, run
from .v17_attribute import choose, freeze
from .v17_features import features, measure, smooth
from .v17_infer import variants
from .v17_local import context, loss, target
from .v17_score import compare, credit, stats
from .v17_stability import distances, summarize
from .v17_train import Head, infer, local_matrix, window_weights


class Tests(unittest.TestCase):
    def test_floor(self):
        np.testing.assert_array_equal(clock(8, 30, 4), [0, 1, 3, 5])

    def test_bad_rate(self):
        for f in [0, 15, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                clock(8, f, 4)

    def test_duration_drift(self):
        with self.assertRaises(ValueError):
            clock(8, 30, 5)

    def test_width(self):
        x = clip()
        np.testing.assert_array_equal(features(x), features(x[:, :505]))
        self.assertEqual(features(x).shape, (6, 432))

    def test_bad_shape(self):
        for x in [clip(23), clip()[:, :504], clip()[:, :506]]:
            with self.assertRaises(ValueError):
                features(x)

    def test_mask_mass(self):
        a = np.full((20, 2), 3.0)
        a[8, 1] = np.nan
        np.testing.assert_allclose(smooth(a), 3)
        a[4:12, 1] = np.nan
        self.assertTrue(np.isnan(smooth(a)[8, 1]))

    def test_boundaries(self):
        a = np.random.default_rng(123).normal(size=(72, 72))
        old = measure(a)[0]
        a[24:] = 1000
        np.testing.assert_array_equal(measure(a)[0], old)

    def test_static(self):
        v = variants(np.zeros((64, 72)), True)
        for x in v.values():
            self.assertEqual(abs(x).max(), 0)

    def test_invalid_marker(self):
        x = clip()
        x[1, 405] = 0.5
        with self.assertRaises(ValueError):
            features(x)

    def test_freeze(self):
        x = np.random.default_rng(0).normal(size=(42, 72))
        x[11:17, 15:] = np.nan
        y = freeze(x, 1, "hands")
        np.testing.assert_array_equal(np.isfinite(y), np.isfinite(x))
        np.testing.assert_array_equal(x[:, :14], y[:, :14])
        np.testing.assert_array_equal(x[25:], y[25:])
        self.assertLess(np.max(np.nanstd(y[1:25, 14:], axis=0)), 1e-12)

    def test_short_control(self):
        self.assertIsNone(choose(np.zeros((40, 72)), [0, 8, 16], [2, 1, 2])[1])

    def test_control_disjoint(self):
        a, b, _ = choose(np.zeros((96, 72)), [0, 16, 32, 56, 72], [0, 1, 3, 1, 0])
        self.assertGreaterEqual(abs(a - b), 24)

    def test_containment(self):
        np.testing.assert_allclose(
            window_weights([0, 8, 16, 24], [8, 40]), [0, 0.5, 0.5, 0]
        )
        with self.assertRaises(ValueError):
            window_weights([0, 8, 16], [0, 23])

    def test_pair(self):
        c = {"group": 5, "fold": 3, "key": "a", "y": [1, 0], "samples": 56}
        q = dict(c, target=[0, 24], control=[32, 56])
        self.assertEqual(tuple(local_matrix([c], [q]).shape), (1, 5))
        for bad in [dict(q, group=2), dict(q, control=[8, 32]), dict(q, fold=0)]:
            with self.assertRaises(ValueError):
                local_matrix([c], [bad])

    def test_split(self):
        torch.manual_seed(0)
        net = Head().eval()
        inputs = [features(clip(52)), features(clip(40))]
        _, a = infer(net, inputs)
        _, b = infer(net, inputs[::-1])
        np.testing.assert_allclose(a, b[::-1], atol=1.0e-6)

    def test_no_collapse(self):
        x = np.ones((4, 10))
        self.assertIsNone(summarize([distances(x, x)]))
        self.assertIsNone(distances(x[:1], x[:1]))

    def test_identity(self):
        a = np.eye(5)
        d = summarize([distances(a, a)])
        self.assertEqual((d["nearest"], d["ratio"], d["win"]), (1.0, 0.0, 1.0))

    def test_wrong_order(self):
        a = np.eye(8)
        b = np.roll(a, 4, 0)
        self.assertEqual(distances(a, b)["win"].sum(), 0)

    def test_tie(self):
        self.assertEqual(credit(-1e-6), 0.5)
        self.assertEqual(credit(1e-6), 0.5)

    def test_inference_not_constant(self):
        p = {
            "starts": [0, 24],
            "archive": {"stable": {"curve": [[4, 0], [3, 0]], "margin": [-1, 1]}},
        }
        q = {"target": [0, 24], "control": [24, 48], "target_span": [0, 24]}
        d = compare(p, q, 0, "archive", "stable")
        self.assertTrue(d["hit"] and not d["positive"])

    def test_unit(self):
        self.assertAlmostEqual(stats([1, 1, 0], [0, 0, 1], True)["mean"], 0.5)
        self.assertAlmostEqual(stats([1, 1, 0], [0, 0, 1])["mean"], 2 / 3)
        self.assertIsNone(stats([1], [4])["interval"])

    def test_distribution(self):
        np.testing.assert_array_equal(
            target([0, 8, 16, 24], [12, 28]), [0.5, 0.5, 0, 0]
        )

    def test_neighborhood(self):
        a = context(np.ones((4, 5)), 0, 1)
        np.testing.assert_allclose(a, 1 / np.sqrt(5))

    def test_gradient(self):
        a = np.random.default_rng(24).normal(size=(8, 3))
        samples = [(a, np.ones(8) / 8)]
        w = np.array([0.2, -0.1, 0.5])
        _, g = loss(w, samples)
        for e in np.eye(3):
            y = (loss(w + e * 1e-5, samples)[0] - loss(w - e * 1e-5, samples)[0]) / 2e-5
            self.assertAlmostEqual(y, e @ g, places=7)

    def test_unknown(self):
        with patch("slt_lsa.v17.lookup", return_value=None):
            v = run(Path("."), pose=Path("other.npz"))
            self.assertEqual(v["status"], "abstencion")

    def test_abstain(self):
        v = probe(None, np.zeros((60, 505)), [0])
        self.assertFalse(v["release"])
        self.assertIsNone(v["text"])

    def test_fail_closed(self):
        for opt in [
            {},
            {"pose": Path("."), "native": True},
            {"pose": Path("."), "video": Path(".")},
        ]:
            with self.assertRaises(ValueError):
                run(Path("."), **opt)
