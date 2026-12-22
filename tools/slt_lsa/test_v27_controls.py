"""Regression tests for selective translation, visibility and lexical support."""

import unittest
from unittest.mock import Mock

import numpy as np

from .v27_context import windows
from .v27_controls import edits, equalize
from .v27_factor import Separate
from .v27_welcome import Welcome
from .v27b import combine, prefix


class TestDiagnostics(unittest.TestCase):
    def test_consensus_and_weakest_view(self):
        a = {"accepted": True, "text": "mensaje", "gap": 0.4}
        for delta, cut, target in [
            ({}, 0.1, "mensaje"),
            ({"accepted": False}, 0.1, ""),
            ({"text": "otro"}, 0.1, ""),
            ({"gap": 0.1}, 0.1, ""),
            ({"gap": 0.099}, 0.1, ""),
        ]:
            model = Welcome.__new__(Welcome)
            model.read = Mock(side_effect=[a, a | delta])
            out = model.infer([None, None], cut)
            self.assertEqual(out["hypothesis"], target)
            self.assertFalse(out["release"])
            self.assertIsNone(out["subtitle"])

    def test_equalize(self):
        x = np.zeros((32, 505), "f2")
        x[1:4:2, 404] = 1
        x[1:4:2, 0] = [2, 4]
        y = equalize(x)
        self.assertTrue((y[:, 404:] == 1).all())
        self.assertTrue((y[:, 2:404] == 0).all())
        self.assertEqual(y[2, 0], 3)
        self.assertEqual(y[31, 0], 4)
        self.assertEqual(x[2, 0], 0)

    def test_interventions(self):
        x = np.zeros((32, 505), "f2")
        x[:, 404:] = 1
        x[:, 0] = np.arange(32)
        v = dict(edits(x))
        for name in ("late_still", "late_reverse", "late_shuffle"):
            np.testing.assert_array_equal(x[:16], v[name][:16])
            np.testing.assert_array_equal(x[:, 404:], v[name][:, 404:])
        self.assertEqual(len(np.unique(v["late_still"][16:, 0])), 1)
        self.assertFalse(v["zero_positions"][:, :404].any())
        np.testing.assert_array_equal(v["late_reverse"][16:], x[16:][::-1])

    def test_article(self):
        frame = prefix(["bienvenidos al valle", "bienvenidos a la playa"])
        self.assertEqual(combine(frame, "el río"), "bienvenidos al río")
        self.assertEqual(combine(frame, "casa"), "bienvenidos a casa")

    def test_exact_support_range(self):
        z = np.zeros((32, 505), "f2")
        _, spans, valid = windows(z, [8, 12, 16], 0)
        self.assertFalse(valid.any())
        self.assertEqual(np.max(spans), 32)
        self.assertEqual(np.min(spans), 0)
        self.assertEqual(len(spans), 63)

    def test_no_first_half_as_name(self):
        rng = np.random.default_rng(24)
        b = rng.normal(size=(80, 505)).astype("f2")
        b[:, 404:] = 1
        bank = Separate({1: b, 2: b[::-1]}, "factor")
        x = b[:32]
        r = bank.lookup(x, "a")
        self.assertTrue(all(s["query"][0] >= 16 for s in r.values()))
        self.assertTrue(all(0 <= s["similarity"] <= 1 for s in r.values()))
        self.assertEqual(len(r[2]["reference"]), 4)
