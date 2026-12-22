"""Synthetic checks for the experimental temporal generator. No corpus required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import v22_text as v22


class TestV22Text(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name)
        rng = np.random.default_rng(19)
        self.xs = [rng.normal(size=(n, 9)) for n in [2, 5, 8, 100]]
        self.texts = ["Un sol", "¿Un sol?", "No veo el sol", "No veo"]

    def test_codec(self):
        codec = v22.Codec.train(self.texts)
        other = v22.Codec.train(self.texts[::-1])
        self.assertEqual(codec.rules, other.rules)
        self.assertTrue(codec.rules)
        for text in ["¿Mañana habría pingüinos? ¡Sí!", " áéíóú ́\n", "🙃", ""]:
            ids = codec.encode(text)
            self.assertNotIn(v22.EOS, ids)
            self.assertEqual(codec.decode(ids), text)
        self.assertEqual(v22.normalize(" ¿Árbol, mañana? "), "¿árbol mañana?")
        word = v22.Codec.train(["un sol"], "word")
        with self.assertRaises(ValueError):
            word.encode("un sol nuevo")
        self.assertEqual(
            word.encode("un sol nuevo", known_only=True), word.encode("un sol")
        )

    def test_utf8(self):
        for text in ["¿ñ?", "€", "🦜"]:
            state = 0
            for byte in text.encode():
                state = v22._advance(state, bytes([byte]))
                self.assertGreaterEqual(state, 0)
            self.assertEqual(state, 0)
        for bad in [b"\x80", b"\xc0", b"\xed\xa0", b"\xf4\x90", b"\xe0\x81"]:
            self.assertEqual(v22._advance(0, bad), -1)

    def test_penalty(self):
        scores = torch.zeros(2, 6)
        v22._penalize(scores, torch.tensor([[1, 2, 4, 1, 2], [1, 2, 4, 2, 1]]))
        self.assertEqual(scores[0, 4], -v22.PENALTY)
        self.assertEqual(torch.count_nonzero(scores), 1)

    @patch.object(v22, "EPOCHS", 2)
    def test_generators(self):
        for unit in ("piece", "word"):
            path = self.path / unit
            v22.fit(self.xs, self.texts, 22, path, unit)
            model = v22.load(path)
            self.assertEqual(model.unit, unit)
            texts = model.predict(self.xs)
            self.assertTrue(all(isinstance(s, str) for s in texts))
            self.assertEqual(texts, [model.predict([x])[0] for x in self.xs])
            self.assertEqual(model.predict(self.xs[::-1] * 10), texts[::-1] * 10)
            rev = self.xs[0][::-1]
            self.assertEqual(model.predict([rev]), model.predict([rev.copy()]))
            self.assertEqual(model.predict([]), [])
            model.diagnose_bow(self.xs, ["otra frase"] * len(self.xs))
            self.assertEqual(texts, model.predict(self.xs))
            with self.assertRaises(TypeError):
                model.predict(self.xs, self.texts)
            with self.assertRaises(ValueError):
                model.predict([np.zeros((3, 4))])
            with self.assertRaises(ValueError):
                model.predict([np.full((3, 9), np.nan)])
            with self.assertRaises(FileExistsError):
                v22.fit(self.xs, self.texts, 22, path, unit)

    @patch.object(v22, "EPOCHS", 1)
    def test_repeatability(self):
        for folder in ["one", "two"]:
            v22.fit(self.xs, self.texts, 31, self.path / folder)
        left = self.path / "one"
        right = self.path / "two"
        for filename in ("config.json", "model.safetensors"):
            self.assertEqual(
                (left / filename).read_bytes(), (right / filename).read_bytes()
            )

    @patch.object(v22, "EPOCHS", 1)
    def test_integrity(self):
        v22.fit(self.xs, self.texts, 23, self.path)
        config = self.path / "config.json"
        raw = config.read_bytes()
        cfg = json.loads(raw)
        cfg["limit"] += 1
        config.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "configuration"):
            v22.load(self.path)
        config.write_bytes(raw)
        with (self.path / "model.safetensors").open("ab") as f:
            f.write(b"corruption")
        with self.assertRaisesRegex(ValueError, "invalid neural model"):
            v22.load(self.path)


if __name__ == "__main__":
    unittest.main()
