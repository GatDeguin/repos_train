"""Tests exercise toy strings only, never a prediction or reference file."""

import itertools
import unittest
from functools import cache

from .v30_independent import measure


@cache
def _toy(a, b):
    if not a or not b:
        return max(len(a), len(b))
    return min(
        _toy(a[1:], b) + 1,
        _toy(a, b[1:]) + 1,
        _toy(a[1:], b[1:]) + int(a[0] != b[0]),
    )


class Verify30(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(measure("", "", set()), {"wer": 0.0, "f1": 0.0, "edits": 0})
        self.assertEqual(
            measure("¿?", "a b", set()), {"wer": 2.0, "f1": 0.0, "edits": 2}
        )
        self.assertEqual(measure("u v", "", set()), {"wer": 1.0, "f1": 0.0, "edits": 2})

    def test_normalization(self):
        self.assertEqual(
            measure("¿ÁRBOL_123, ñ?", "a\u0301rbol 123—Ñ!", set()),
            {"wer": 0.0, "f1": 1.0, "edits": 0},
        )
        self.assertEqual(measure("él", "el", set())["edits"], 1)

    def test_content(self):
        self.assertEqual(
            measure("la a b a", "un a a a", {"la", "un"}),
            {"wer": 0.5, "f1": 2 / 3, "edits": 2},
        )
        self.assertEqual(measure("a b", "b a", set())["f1"], 1.0)
        self.assertEqual(measure("a b", "b a", set())["edits"], 2)
        self.assertEqual(measure("la", "la", {"la"})["f1"], 0.0)

    def test_bit_boundary(self):
        for n in (63, 64, 65, 127, 128, 129, 350):
            q = ["a", "b", "c"] * n
            y = ["x", *q[1:-1], "z", "k"]
            self.assertEqual(measure(" ".join(q), " ".join(y), set())["edits"], 3)

    def test_exhaustive_binary(self):
        words = [v for n in range(7) for v in itertools.product(("p", "q"), repeat=n)]
        for r, h in itertools.product(words, repeat=2):
            self.assertEqual(
                measure(" ".join(r), " ".join(h), set())["edits"], _toy(r, h)
            )


if __name__ == "__main__":
    unittest.main()
