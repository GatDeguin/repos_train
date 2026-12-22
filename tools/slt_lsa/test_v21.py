"""Adversarial checks of the offline translation feedback loop."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from .test_v14 import clip
from .v21_data import change, save, separated
from .v21_kernel import Decoder, describe, fit
from .v21_score import CONTROLS, contrast, gate, summary
from .v21_select import assess, better, predict, propose, words


class LoopTest(unittest.TestCase):
    def test_separation(self):
        row = {k: "a" for k in ("group", "episode", "pose", "key", "video")}
        other = dict.fromkeys(row, "b")
        separated([row], [other])
        for k in row:
            with self.assertRaises(ValueError):
                separated([row], [{**other, k: "a"}])

    def test_no_rewritten_seal(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.json"
            self.assertEqual(save(p, [1]), save(p, [1]))
            with self.assertRaises(ValueError):
                save(p, [0])

    def test_feedback(self):
        s = {"qualified": True, "gaps": {"shuffle": 0}, "copies": 0.7, "score": 0.1}
        self.assertEqual(propose(s, {}), "direction")
        s["gaps"]["shuffle"] = 0.03
        self.assertEqual(propose(s, {}), "lexical")
        s["copies"] = 0
        self.assertEqual(propose(s, {}), "focus")
        self.assertIsNone(propose(s, {"direction", "lexical", "focus"}))
        self.assertFalse(better({**s, "score": 0.1009}, s, 0.001))
        self.assertTrue(better({**s, "score": 0.102}, s, 0.001))
        self.assertFalse(better({**s, "qualified": False, "score": 1}, s, 0.001))

    def test_invariant_and_empty(self):
        rows = [{"episode": 0, "key": str(i), "samples": 10 + i} for i in range(2)]
        refs = ["vino temprano", "volvió tarde"]
        for answers in [refs, ["", ""], [refs[0]] * 2]:
            packet = dict.fromkeys(["real", "blank", "shuffle", "static"], answers)
            self.assertFalse(assess(rows, refs, refs, packet)["qualified"])

    def test_score_and_pairs(self):
        gold = ["no vino nadie", "llegó temprano"]
        pairs = {"neg": [(0, 1)]}
        known = {words(gold[0])}
        s = summary(gold, gold, known, pairs)
        self.assertEqual(s["unseen_exact"], 1)
        self.assertEqual(s["content"], 1)
        self.assertEqual(s["bilateral"]["neg"], [0])
        self.assertEqual(
            summary(gold, gold[::-1], known, pairs)["bilateral"]["neg"], []
        )

    def test_visual_gate(self):
        s = {
            "real": {
                "abstentions": 0,
                "wer": 0.1,
                "unseen_exact": 1,
                "bilateral": {"neg": [0], "question": [0]},
            },
            "v15": {"wer": 1},
        }
        natural = {"pairs": {"strict": 1}}
        gaps = {k: {"lo": 0.02} for k in CONTROLS}
        self.assertTrue(all(gate(s, gaps, natural).values()))
        for bad in CONTROLS:
            with self.subTest(bad=bad):
                change = {**gaps, bad: {"lo": 0.0}}
                self.assertFalse(gate(s, change, natural)["visual"])
        self.assertFalse(gate(s, gaps, {"pairs": {"strict": 0}})["natural_pairs"])
        self.assertEqual(contrast([1, -1], ["a", "b"])["lo"], -1.0)

    def test_raw_interventions(self):
        x = clip()
        self.assertTrue(np.array_equal(change(x, "reverse")[::-1], x))
        self.assertFalse(change(x, "blank").any())
        self.assertFalse(change(x, "no_face")[:, 463:505].any())
        self.assertFalse(change(x, "no_hands")[:, 421:463].any())
        self.assertTrue(
            np.allclose(describe(x)["posture"], describe(x[::-1])["posture"])
        )
        self.assertFalse(
            np.allclose(describe(x)["velocity"], describe(x[::-1])["velocity"])
        )

    def test_no_neighbor_or_length_leakage(self):
        xs = [clip(32), clip(50), clip(63), clip(57)]
        targets = ["buen día", "¿quién llegó?", "hola", "buenas tardes"]
        with tempfile.TemporaryDirectory() as folder:
            for recipe in ["joint", "duration", "direction"]:
                fit(xs, targets, recipe, Path(folder))
                model = Decoder(Path(folder))
                pred = predict(model, xs)
                self.assertEqual(pred, predict(model, xs, 1, True))
                self.assertEqual(pred, predict(model, [x[:, :505] for x in xs]))
                self.assertEqual(
                    set(model.vocab), {w for y in targets for w in words(y)}
                )
                if recipe == "duration":
                    self.assertEqual(
                        pred, predict(model, [np.zeros_like(x) for x in xs])
                    )
