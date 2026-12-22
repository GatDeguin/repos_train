"""Mechanics and guards only. These are not additional linguistic observations."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .v29_data import CAL, GREET, STUDY, TEST, UNSEEN, resample
from .v29_discriminative import decide, infer
from .v29_model import agree
from .v29_motion import encode
from .v29_observed import Viewed
from .v29_probe import change, other
from .v29_score import edits, tally
from .v29_video import run


class TestV29(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(96)
        self.x = rng.normal(0, 0.2, (75, 505))
        self.x[:, 404:] = 1
        self.y = Viewed(self.x)
        self.d = Viewed(self.x[::-1])

    def test_groups(self):
        keys = CAL + GREET + TEST + STUDY + UNSEEN
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(keys), 25)

    def test_frames(self):
        pair = [np.arange(k, 160, 2) for k in (0, 1)]
        for a, b in [(25, 100), (27, 102), (0, 150), (3, 11)]:
            self.assertEqual(
                sorted(np.concatenate(resample(pair, a, b))), list(range(a, b))
            )

    def test_wer(self):
        self.assertEqual(edits("a bahía", "A Bahia."), 1)
        self.assertEqual(edits("¡Bienvenidos a Laguna Negra!", ""), 4)
        self.assertEqual(edits("pampa linda", "Pampa Linda:"), 0)
        self.assertEqual(tally([("a b", "a b"), ("c d", "")])["wer"], 0.5)
        self.assertEqual(tally([("a b", "a x")])["wrong"], 1)

    def test_agreement(self):
        self.assertEqual(agree([{"said": "a"}, {"said": "b"}]), "")
        self.assertEqual(agree([{"said": "a"}, {"said": ""}]), "")

    def test_review(self):
        with self.assertRaises(ValueError):
            run(Path("x.mp4"), Path("."))

    def test_shape_and_values(self):
        with self.assertRaises(ValueError):
            infer(None, [self.x])
        with self.assertRaises(ValueError):
            infer(None, [self.x[:74], self.x])
        self.x[4, 7] = np.nan
        with self.assertRaises(ValueError):
            infer(None, [self.x, self.x])

    def test_nonoverlap(self):
        for span in ([0, 9], [22, 31], [66, 75]):
            a, b = other(self.y, span)
            self.assertTrue(b <= span[0] or a >= span[1])
            self.assertEqual(b - a, 9)

    def test_preserved(self):
        for m in ("motion", "reverse", "shuffle", "wrist", "digits", "flat"):
            y = change(self.y, [19, 28], self.d, [45, 54], m)
            for before, after in zip(self.y.hands[1], y.hands[1], strict=True):
                np.testing.assert_array_equal(before[:19], after[:19])
                np.testing.assert_array_equal(before[28:], after[28:])
                np.testing.assert_allclose(
                    before[19:28].mean(0), after[19:28].mean(0), atol=1e-8
                )
            np.testing.assert_array_equal(y.hands[1][2], self.y.hands[1][2])

    def test_motion_really_transfers(self):
        y = change(self.y, [19, 28], self.d, [45, 54], "motion")
        np.testing.assert_allclose(
            encode(y, np.array([[19, 28]]))[0],
            encode(self.d, np.array([[45, 54]]))[0],
            atol=1e-8,
        )
        z = change(self.y, [19, 28], self.d, [45, 54], "mean")
        np.testing.assert_allclose(
            encode(z, np.array([[19, 28]]))[0],
            encode(self.y, np.array([[19, 28]]))[0],
            atol=1e-8,
        )

    def test_unique_or_silent(self):
        z, _ = encode(self.y, np.array([[19, 28]]))
        params = {
            "templates": np.repeat(z, 4, 0),
            "cutoff": np.array([0.01, 0.01]),
            "coef": None,
            "bias": [0],
        }
        meta = {
            "lengths": [9],
            "labels": ["uno", "dos"],
            "stem": "bienvenidos a",
            "welcome_min": 2.2,
            "ref": {"uno": ["l", 0, 18], "dos": ["k", 0, 18]},
        }
        with patch.object(
            __import__(decide.__module__, fromlist=["prefix2"]),
            "prefix2",
            return_value=(9, [0, 8], 1),
        ):
            self.assertFalse(decide(params, meta, self.y)["said"])
            params["cutoff"][1] = 1.2
            self.assertEqual(decide(params, meta, self.y)["said"], "bienvenidos a uno")
            self.assertFalse(decide(params, meta, np.zeros_like(self.x))["said"])
