import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import v25
from . import v25_local as loc
from . import v25_train as train


def predictions(left=0.9, right=0.75):
    return {
        k: {"word": "cuatro" if x > 0 else "", "scores": [x, -0.6]}
        for k, x in zip(train.KINDS, (left, right), strict=True)
    }


class TestBinding(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((80, 505), dtype="f2")
        self.x[:, :202] = np.random.default_rng(66).normal(size=(80, 202))
        self.x[:, 404:] = 1

    def test_blank(self):
        self.assertFalse(loc.tracks(self.x * 0).any())

    def test_shape(self):
        with self.assertRaises(ValueError):
            loc.tracks(self.x[:, :500])

    def test_nonfinite(self):
        self.x[3, 1] = np.inf
        with self.assertRaises(ValueError):
            loc.tracks(self.x)

    def test_locality(self):
        y = self.x.copy()
        y[:18] = 0
        y[64:] = 0
        for d in (False, True):
            a, b = [loc.encode(loc.tracks(z, d), [40]) for z in [y, self.x]]
            np.testing.assert_allclose(a, b, atol=1e-11)

    def test_ignored_derivatives(self):
        y = self.x.copy()
        y[:, 202:404] = 22
        np.testing.assert_array_equal(loc.tracks(self.x, True), loc.tracks(y, True))

    def test_abstain(self):
        self.assertEqual(train.decision(predictions(0.3), 0.3), "")
        p = predictions()
        p["C"]["word"] = "seis"
        self.assertEqual(train.decision(p, 0.3), "")
        self.assertFalse(loc.pair("", "a", {}))

    def test_oof(self):
        p = {1: predictions(), 2: predictions(0.21)}
        self.assertEqual(train.calibrate(p, {1: "cuatro", 2: ""})[1], 0.3)
        with self.assertRaises(ValueError):
            train.calibrate(p, {1: ""})

    def test_mask(self):
        raw = np.full((80, 2), -0.2)
        raw[35:39, 0] = 0.9
        views, meta = v25.probes(self.x, {"M": v25.m.readout(raw)}, raw)
        a, b = meta["mask_span"]
        c, d = meta["mask_control"]
        self.assertTrue(b <= c or d <= a)
        self.assertEqual(b - a, d - c)
        np.testing.assert_array_equal(views["removed"][c:d], self.x[c:d])
        np.testing.assert_array_equal(views["control"][a:b], self.x[a:b])
        self.assertTrue((views["removed"][a:b, 421] == 1).all())
        self.assertFalse(views["removed"][a:b, 422:442].any())

    def test_mirror_shape(self):
        with self.assertRaises(ValueError):
            loc.Unit({"a": self.x}, {"a": ["uno", 0, 10]})
        with self.assertRaises(ValueError):
            loc.exemplar(self.x, -1, 3)

    def test_order(self):
        t = {
            "texts": {"a": "marca 14", "b": "dos cajas"},
            "units": {"a": ["marca"], "b": ["cajas"]},
        }
        pos = loc.order(t)
        self.assertEqual(loc.pair("seis", "marca", pos), "marca seis")
        self.assertEqual(loc.pair("cuatro", "cajas", pos), "cuatro cajas")

    def test_unsupported(self):
        self.assertEqual(
            v25.constrained(None, "unos 14 libros dos veces", ""), "unos libros veces"
        )
        self.assertEqual(v25.constrained(None, "¿un texto?", ""), "¿ un texto ?")

    def test_support(self):
        t = {
            "support": {"a": ["días", 10, 24]},
            "templates": {"a": ["tres", "casas"]},
            "texts": {"a": "casas en tres días"},
            "objects": {"a": [["casas", 1, 20]]},
        }
        a = loc.Support(t, {"a": self.x})
        est = {"unit": "días", "ref": "árboles"}
        self.assertEqual(a.render("cuatro", est), "árboles en cuatro días")
        self.assertFalse(a.render("", est))
        self.assertFalse(a.render("seis", {"unit": "días", "ref": ""}))

    def test_immutable(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "model.safetensors"
            train.write_arrays(p, {"x": self.x})
            with self.assertRaises(ValueError):
                train.write_arrays(p, {"x": self.x * 0})


class TestAlignment(unittest.TestCase):
    def test_distance(self):
        from .v25_sequence import dtw, normalize

        a = normalize(np.arange(20)[:, None])
        self.assertEqual(dtw(a, a), 0)
        self.assertGreater(dtw(a, a[::-1]), 0)
        with self.assertRaises(ValueError):
            dtw(a, a[1:])

    def test_center_is_excluded(self):
        from .v25_sequence import distance, sides

        a = np.zeros((100, 505))
        b = a.copy()
        b[44:57] = 1
        self.assertEqual(distance(sides(a, 50), sides(b, 50)), 0)

    def test_phase(self):
        from .v25_sequence import windows

        q = windows(95, 0.3)
        self.assertTrue(q)
        self.assertTrue(
            all(0 <= a < b <= 95 and abs((a + b) / 190 - 0.3) <= 0.22 for a, b in q)
        )

    def test_perturb(self):
        from .v25_sequence import perturb

        a = np.arange(20)
        for k in ["mix", "invert"]:
            b = perturb(a, [4, 12], k)
            self.assertEqual(sorted(a), sorted(b))
            self.assertTrue(np.array_equal(a[12:], b[12:]))
            self.assertTrue(np.array_equal(a[:4], b[:4]))

    def test_bad_object(self):
        from .v25_objects import Detector

        with self.assertRaises(ValueError):
            Detector({"i": np.zeros((45, 505))}, {"i": [("class", 40, 60)]})

    def test_reject(self):
        from .v25_guard import require

        with self.assertRaises(ValueError):
            require(False)
