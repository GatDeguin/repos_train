"""Regression checks for pose windows, MIL derivatives, the guard and free generation."""

import unittest

import numpy as np
import torch

from .test_v14 import clip
from .v15 import motion_score, quality
from .v15_model import TAU, combine, describe, extract, objective, predict, train
from .v15_score import credit, peaks
from .v15_text import Generator, generate, tokens


class MotionTest(unittest.TestCase):
    def test_detector_jitter(self):
        x = np.repeat(clip()[:1], 32, axis=0)
        x[::2, 0] += 0.0005
        r = quality(x)
        self.assertEqual(r["status"], "abstencion")
        self.assertEqual(r["operators"], {})
        self.assertFalse(r["release"])

    def test_interruptions(self):
        x = clip()
        x[10:27, 421:463] = 0
        self.assertEqual(quality(x)["reason"], "interrupcion_de_seguimiento")
        x[0, 421] = 0.5
        with self.assertRaises(ValueError):
            motion_score(x)

    def test_admission_is_not_a_translation(self):
        r = quality(clip())
        self.assertEqual(r["status"], "movimiento_observable")
        self.assertFalse(r["operators"])
        self.assertIsNone(r["text"])

    def test_hand_offsets(self):
        x = np.zeros((24, 508))
        x[:, 421:442] = 1
        x[:, 36:76:2] = np.arange(24)[:, None] * 0.03
        self.assertAlmostEqual(motion_score(x), 0.04)
        x[::3, 421] = 0
        self.assertEqual(motion_score(x), 0.0)

    def test_gap_is_not_a_displacement(self):
        v = np.ones((2, 24, 1))
        v[:, 10:] *= 5
        ok = np.ones_like(v, dtype=bool)
        ok[:, 9] = False
        self.assertFalse(describe(v, ok).any())

    def test_no_stale_velocity(self):
        x = clip()
        fields, norm = extract(x)
        x[:, 202:404] = 9
        replica, _ = extract(x)
        self.assertEqual(len(norm), 406)
        for m, a in fields.items():
            np.testing.assert_array_equal(a, replica[m])
        self.assertFalse(fields["static"].any())
        self.assertFalse(fields["blank"].any())
        self.assertTrue(fields["v15"].any())

    def test_direct_clip_has_no_external_context(self):
        x = clip(41)
        full, _ = extract(x)
        part, _ = extract(x[8:32])
        np.testing.assert_allclose(full["v15"][1], part["v15"][0], atol=1e-10)
        self.assertEqual(len(full["v15"]), 4)


class MultipleInstanceTest(unittest.TestCase):
    def test_analytic_gradient(self):
        rng = np.random.default_rng(15)
        z = rng.normal(size=(10, 6))
        sizes = np.array([2, 3, 5])
        w = rng.normal(size=7)
        for tau in (0.0, TAU):
            args = (z, sizes, np.array([1, 0, 1]), np.array([0.25, 0.5, 0.25]), tau)
            _, grad = objective(w, *args)
            approx = []
            for h in np.eye(len(w)) * 1e-5:
                approx.append(
                    (objective(w + h, *args)[0] - objective(w - h, *args)[0]) / 2e-5
                )
            np.testing.assert_allclose(grad, approx, atol=1e-8)

    def test_stability(self):
        for tau in (0.0, TAU):
            y, g = combine(np.array([1000.0, 1000.0, -1000.0]), np.array([2, 1]), tau)
            np.testing.assert_allclose(y, [1000.0, -1000.0])
            np.testing.assert_allclose(g, [0.5, 0.5, 1.0])

    def test_partitions(self):
        x = [np.full((1, 2), float(k % 2)) for k in range(10)]
        y = np.tile(np.array([[0, 0], [1, 1]]), (5, 1))
        t = np.arange(6)
        c = np.array([6, 7])
        with self.assertRaises(ValueError):
            train(x, y, t, t, np.ones(2))
        a = train(x, y, t, c, np.ones(2))
        x[-1] *= 5000
        b = train(x, y, t, c, np.ones(2))
        for k in a:
            for field in a[k]:
                np.testing.assert_array_equal(a[k][field], b[k][field])
            self.assertTrue((predict(a[k], x[1])[0] > 0).all())

    def test_tie_and_timestamp(self):
        self.assertEqual(peaks([0, 8], [1, 1], (0.75, 1.25)), 0.5)
        self.assertEqual(peaks([0, 8], [1, 2], (0.75, 1.25)), 0)
        np.testing.assert_allclose(credit(np.array([1e-9, -0.1, 0.3])), [0.5, 0, 1])


class FreeTextTest(unittest.TestCase):
    def test_text_format(self):
        self.assertEqual(
            tokens(torch.eye(4), torch.tensor([3, 1]), ["¿", "dónde", "?", "aquí"]),
            ["¿dónde?", "aquí"],
        )

    def test_batch_independence(self):
        torch.manual_seed(15101)
        model = Generator(8, 5).eval()
        a, b = torch.randn(1, 8), torch.randn(12, 8)
        vocab = ["a", "b", "c", "d", "e"]
        double = generate([model], [a, b], vocab, False)["ensemble"]
        self.assertEqual(
            double,
            [generate([model], [x], vocab, False)["ensemble"][0] for x in (a, b)],
        )
