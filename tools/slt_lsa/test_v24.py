"""V24 tests. Never turn a rejected, reversed or repeated label into a success."""

import unittest

import numpy as np

from . import v24_motion as m
from .test_v14 import clip
from .v24_extent import change, comparator, extent
from .v24_paths import summarize
from .v24_stability import counts, edit, stable
from .v24_transfer import adapt, gate, quantity


class V24Test(unittest.TestCase):
    def setUp(self):
        self.x = clip()[:, :505]

    def test_reject(self):
        for v in (-1.0, 0.0):
            self.assertEqual(m.readout(np.full((20, 2), v))["word"], "")
            self.assertIsNone(extent(np.full((20, 2), v)))
        with self.assertRaises(ValueError):
            m.readout(np.full((24, 2), np.nan))

    def test_symmetry(self):
        a = self.x
        np.testing.assert_array_equal(m.mirror(m.mirror(a)), a)
        np.testing.assert_allclose(
            m.features(a, "M"), m.features(a[::-1], "M")[::-1], atol=1e-7
        )
        for kind in ["M", "C"]:
            self.assertTrue(np.isfinite(m.features(np.zeros_like(a), kind)).all())

    def test_missing(self):
        a = self.x
        z = m.hide(a, [5, 14])
        for i in [17, 38]:
            np.testing.assert_array_equal(
                z[:, i * 2 : i * 2 + 2], a[:, i * 2 : i * 2 + 2]
            )
            np.testing.assert_array_equal(z[:, 404 + i], a[:, 404 + i])
        self.assertFalse(z[5:14, 404 + 18 : 404 + 38].any())
        self.assertFalse(m.block(z)[5:14].any())
        np.testing.assert_array_equal(z[:5], a[:5])
        np.testing.assert_array_equal(z[14:], a[14:])

    def test_bridge(self):
        a = self.x
        a[8, 422] = 0
        z = change(a, [7, 13], "bridge")
        np.testing.assert_array_equal(z[:, 404:], a[:, 404:])
        np.testing.assert_array_equal(z[8, 36:38], a[8, 36:38])
        self.assertFalse(np.array_equal(z[9, 36:38], a[9, 36:38]))
        self.assertIsNone(change(a, [0, 13], "bridge"))
        self.assertIsNone(change(a, [13, len(a)], "bridge"))

    def test_centers(self):
        logits = np.full((60, 2), -1.0)
        logits[7:13, 0] = 1.0
        logits[36:41, 0] = 2.0
        rec = extent(logits)
        self.assertEqual(len(rec["groups"]), 2)
        self.assertEqual(rec["base"]["word"], "cuatro")
        a, b = rec["span"]
        c, d = comparator(self.x, rec)["control"]
        self.assertEqual(b - a, d - c)
        self.assertTrue(b <= c or d <= a)
        self.assertFalse(set(range(c, d)) & set(rec["centers"]))
        self.assertIsNone(comparator(self.x, {"span": [0, 60], "centers": []}))

    def test_signal(self):
        w = np.eye(2)
        v = np.arange(7.0)
        np.testing.assert_array_equal(adapt(v, w, [0, -1]), v)
        np.testing.assert_array_equal(adapt(v, w, [3.0, 0]) - v, [0, 1, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(adapt(v, w, [0, 1]) - v, [0, 0, 1, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            gate([np.inf, 0])

    def test_distinct_groups(self):
        a = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]], bool)
        t = np.column_stack([a, np.ones(len(a), bool)])
        w = np.ones((2, 3))
        np.testing.assert_array_equal(stable(w, a, [0, 1, 2, 3, 4, 5], t), np.eye(2, 3))
        self.assertFalse(stable(w, a, [0, 0, 0, 2, 2, 2], t).any())

    def test_measures(self):
        self.assertFalse(quantity("", 0)["clean"])
        self.assertFalse(quantity("cuatro y seis", 0)["clean"])
        self.assertFalse(quantity("seis horas", 0)["clean"])
        self.assertTrue(quantity("6 horas", 1)["hours"])
        self.assertFalse(quantity("seis años", 1)["hours"])
        self.assertFalse(counts("6 seis", 1)["single"])
        self.assertFalse(counts("4 y 5", 0)["single"])
        self.assertTrue(counts("cuatro", 0)["single"])
        self.assertEqual(edit(["el", "sol"], ["la", "luna"]), 2)

    def test_path(self):
        d = {
            k: "seis"
            for k in (
                "real",
                "control_both",
                "control_generator",
                "control_reader",
                "span_generator",
                "span_reader",
                "span_both",
            )
        }
        self.assertFalse(summarize(d, 1)["selective"])
        d["span_reader"] = d["span_both"] = ""
        self.assertTrue(summarize(d, 1)["selective"])
        d["control_reader"] = ""
        self.assertFalse(summarize(d, 1)["selective"])
        self.assertFalse(summarize(d, 0)["selective"])
