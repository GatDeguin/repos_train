"""Mechanics only. These cases are never used to support linguistic claims."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .v21_data import save
from .v30_blind import KEYS, inputs
from .v30_data import DEV, TRAIN
from .v30_decode import alter, spans
from .v30_open import NULL, clean, gate
from .v30_probe import evaluate
from .v30_score import assess, markers, select


class Tests30(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(28, len(set(TRAIN + DEV + KEYS)))

    def test_coverage(self):
        for n in (30, 43, 45, 46, 105, 1200, 1407):
            for w in (45, 63, 86):
                self.assertEqual(
                    list(range(n)), [i for a, b in spans(n, w) for i in range(a, b)]
                )

    def test_masks(self):
        x = np.arange(505 * 100).reshape(100, 505)
        for mode in ("prior", "zero"):
            self.assertFalse(alter([x], mode)[0].any())
        self.assertEqual(alter([x], "reverse")[0][0, 0], x[-1, 0])
        self.assertTrue((alter([x], "static")[0] == x[50]).all())
        self.assertTrue((alter([x], "mask")[0][:, 404:] == x[:, 404:]).all())
        self.assertFalse(alter([x], "mask")[0][:, :404].any())
        self.assertFalse((alter([x], "shuffle")[0] == x).all())

    def test_outside(self):
        a = assess("No hay tren. Tren.", "Tren tren tren.", {"tren"})
        self.assertEqual(a["outside"], 2)
        self.assertEqual(a["unmatched"], 1)
        self.assertEqual(a["f1"], 4 / 6)
        self.assertFalse(clean(a))

    def test_order(self):
        t = "Hola. El patio. La ventana. Saludos."
        self.assertEqual(assess(t, "la ventana el patio", set())["exact"], 1)
        self.assertTrue(clean(assess(t, t, set())))
        self.assertFalse(clean(assess(t, "", set())))
        self.assertEqual(assess("Uno. Mar. Mar. Fin.", "mar", set())["exact"], 1)

    def test_markers(self):
        m = markers("¿Nunca hubo 3 viajes a Bahía Lapataia?")
        self.assertEqual(
            (m["names"], m["digits"], m["questions"], m["neg"]),
            (["bahía lapataia"], ["3"], 1, ["nunca"]),
        )

    def test_seals(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "tracks30").mkdir()
            x = np.ones((100, 505), dtype=np.float16)
            np.savez(root / "tracks30/z.npz", even=x, odd=x)
            meta = root / "tracks30/z.json"
            h = save(meta, {"streams": [{"sha": "wrong", "length": 100}] * 2})
            with self.assertRaises(ValueError):
                inputs(root, "z", h)
            with self.assertRaises(ValueError):
                save(meta, {})

    def test_no_gain(self):
        r = {"wer": 0.5, "f1": 0.3}
        c = {"wer": 0.6, "f1": 0.25}
        by = {k: dict.fromkeys((*NULL, "video"), r) for k in KEYS}
        crosses = {k: {"video": {"alt": c}} for k in KEYS}
        self.assertFalse(gate(by, crosses, "")["passed"])
        self.assertEqual(select({"x": {"a": r}, "y": {"a": c}})[0], "x")

    def test_probe(self):
        cues = [{"text": "mar", "frames": [0, 20]}, {"text": "sol", "frames": [20, 40]}]
        for expected, z in [(1, [1, 0]), (0.5, [1, 1]), (0, [0, 1])]:
            d = evaluate(cues, 10, ["mar"], [4], np.array([1, 3]), np.array(z)[:, None])
            self.assertEqual(d["auc"], expected)


class TestsAfterOpening(unittest.TestCase):
    def test_writable(self):
        from .decode_pieces_v30 import join, possible

        units = {"▁", "n", "o", "▁n", "▁ño", "▁el", "ñ"}
        self.assertTrue(possible("no", units))
        self.assertTrue(possible("ño", units))
        self.assertFalse(possible("ñoñi", units))
        self.assertEqual(join(["▁el", "▁n", "o"]), "el no")

    def test_flat_scores_abstain(self):
        from .localize_v30 import grade

        t = np.array([0, 1, 2, 3])
        z = (np.ones(4), 1)
        a = grade((t, {"uno": z, "dos": z}), [(0, 2, {"uno"}), (2, 4, set())], set())
        self.assertEqual(a["hits"], 0)
        self.assertEqual(a["auc"], 0.5)
        self.assertEqual(a["detail"]["uno"]["same_profile"], ["dos", "uno"])
        self.assertIsNone(a["detail"]["uno"]["time"])

    def test_intervention(self):
        from .ablate_v30 import change

        x = np.arange(100)
        y = change([x], 2, "reverse")[0]
        self.assertEqual(list(y[19:32]), list(x[19:32][::-1]))
        self.assertTrue(np.array_equal(x[32:], y[32:]))
        self.assertTrue(np.array_equal(x[:19], y[:19]))
        with self.assertRaises(ValueError):
            change([x], 0, "reverse")
