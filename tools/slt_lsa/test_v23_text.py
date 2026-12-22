"""Tests on synthetic clips. No labels or recorded videos required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .v23_text import STEPS, _clock, _features, fit, load, tokens


def synthetic(n, seed):
    x = np.zeros((n, 505), dtype="f2")
    x[:, :202] = np.random.default_rng(seed).normal(0, 0.1, (n, 202))
    x[:, 14:18] = [0.5, 0, -0.5, 0]
    x[:, 404:] = 1
    return x


class FreeText(unittest.TestCase):
    def test_clock_and_motion(self):
        x = synthetic(97, 7)
        self.assertEqual(_clock(x).shape, (STEPS, 88))
        a = _features(x)
        b = _features(x[::-1])
        self.assertFalse(np.array_equal(a["path"], b["path"]))
        x[:, 202:404] = 12
        np.testing.assert_array_equal(a["motion"], _features(x)["motion"])

    def test_absence_and_length(self):
        a = _features(np.zeros((24, 505), "f2"))
        b = _features(np.zeros((200, 505), "f2"))
        for key, value in a.items():
            np.testing.assert_array_equal(value, b[key])
        x = synthetic(STEPS, 89)
        # A strictly longer input with the same normalized samples cannot
        # change a prediction by revealing the original number of frames.
        y = np.repeat(x, 2, axis=0)[:-1]
        np.testing.assert_array_equal(_clock(x), _clock(y))
        with self.assertRaises(ValueError):
            _clock(np.zeros((8, 505), "f2"))
        with self.assertRaises(ValueError):
            _clock(np.zeros((26, 508), "f2"))

    def test_predictions(self):
        xs = [synthetic(25 + i, seed) for i, seed in enumerate([3, 4, 5, 6, 7])]
        with TemporaryDirectory() as d:
            p = Path(d) / "model"
            train = ["va a casa", "¿quieres ir?", "a casa"]
            fit(xs[:3], train, p)
            m = load(p)
            self.assertEqual(set(m.vocab), set(tokens(" ".join(train))))
            predictions = m.predict(xs)
            self.assertEqual(predictions, load(p).predict(xs[::-1])[::-1])
            self.assertEqual(len(predictions), len(xs))
            self.assertEqual(m.predict([]), [])
            for text in predictions:
                self.assertTrue(set(tokens(text)) <= set(m.vocab))
            q = Path(d) / "replica"
            fit(xs[:3], train, q)
            for name in ("state.npz", "config.json"):
                self.assertEqual((q / name).read_bytes(), (p / name).read_bytes())
            (p / "state.npz").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                load(p)

    def test_single_word_only(self):
        with TemporaryDirectory() as d:
            xs = [synthetic(34, 5), synthetic(42, 9)]
            fit(xs, ["vas", "vas"], d)
            self.assertEqual(load(d).predict(xs), ["vas", "vas"])

    def test_reject(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                fit([], [], d)
            with self.assertRaises(ValueError):
                fit([None, None], ["texto", ""], d)
