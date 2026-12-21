"""Synthetic tests for the frozen concept-to-Spanish model."""

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from .model import BOS, EOS, PAD
from .train import write
from .transfer import digest
from .v8_data import MANIFEST
from .v10_spanish import UNK, Decoder, Spanish, corrupt, names_hash, prepare


class SpanishTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"split": "train", "text": s} for s in ("¿Busco agua?", "No canto", "Agua")
        ]
        self.concepts = ["@neg", "@q", "agua", "canto"]
        self.vocab, self.seq, self.y = prepare(self.rows, self.concepts)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(193)
            self.net = Decoder(self.vocab, self.concepts, torch.ones(4)).eval()

    def test_training_contract(self):
        self.assertEqual(self.y.tolist(), [[0, 1, 1, 0], [1, 0, 0, 1], [0, 0, 1, 0]])
        self.assertIn("¿", self.vocab)
        self.assertIn("?", self.vocab)
        for split in ("test", "dev"):
            with self.assertRaises(ValueError):
                prepare([*self.rows, {"split": split, "text": "agua"}], self.concepts)
        with self.assertRaises(ValueError):
            prepare(self.rows, self.concepts + ["leche"])
        with self.assertRaises(ValueError):
            prepare(self.rows, self.concepts[::-1])

    def test_noise_seed_and_gradients(self):
        def noise():
            return corrupt(self.y, self.net.prior, torch.Generator().manual_seed(419))

        torch.testing.assert_close(noise(), noise())
        self.assertFalse(torch.equal(noise(), self.y))
        z = noise()
        y = torch.nn.utils.rnn.pad_sequence(self.seq, batch_first=True)
        loss = self.net.loss(z, y)
        padded = torch.nn.functional.pad(y, (0, 4))
        torch.testing.assert_close(loss, self.net.loss(z, padded))
        loss.backward()
        for w in (
            self.net.gru.weight_ih_l0,
            self.net.copy_bias[0].weight,
            self.net.length.weight,
            self.net.query.weight,
        ):
            self.assertTrue(torch.isfinite(w.grad).all())
            self.assertGreater(w.grad.norm().item(), 0.0)

    def test_autoregressive_cache(self):
        z = self.y * 10 - 5
        mem = self.net.encode(z)

        def init():
            return mem[0][None].contiguous(), torch.zeros_like(mem[1])

        y = torch.nn.utils.rnn.pad_sequence(self.seq, batch_first=True)
        full, _, _ = self.net.step(y, mem, *init())
        past, count = init()
        steps = []
        for prefix in y.split(1, 1):
            score, past, count = self.net.step(prefix, mem, past, count)
            steps.append(score)
        torch.testing.assert_close(full, torch.cat(steps, 1), atol=1e-5, rtol=1e-5)

    def test_input_shape_and_finiteness(self):
        for z in (
            self.y[:, 1:],
            self.y[0],
            self.y[:0],
            torch.full_like(self.y, torch.nan),
        ):
            with self.assertRaises(ValueError):
                self.net.generate(z)
        with self.assertRaises(ValueError):
            self.net.train().generate(self.y)

    def test_free_generation_and_checkpoint_integrity(self):
        z = self.y * 10 - 5
        batch = self.net.generate(z, limit=7)

        def trim(x):
            return x[: x.index(EOS) + 1] if EOS in x else x

        for i, ids in enumerate(batch):
            self.assertFalse(set(ids) & {PAD, BOS, UNK})
            self.assertEqual(
                trim(ids), trim(self.net.generate(z[i : i + 1], limit=7)[0])
            )
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "decoder.safetensors"
            save_file(self.net.state_dict(), str(path))
            cfg = {
                "version": 10,
                "manifest": MANIFEST,
                "vocab": self.vocab,
                "concepts": self.concepts,
                "concept_hash": names_hash(self.concepts),
                "vocab_hash": names_hash(self.vocab),
                "weights": digest(path),
            }
            write(root / "model.json", cfg)
            sp = Spanish(root)
            expected = sp.generate(z)
            self.assertEqual(expected[::-1], sp.generate(z.flip(0)))
            self.assertEqual(set(expected[0]), {"text", "terminated"})
            write(root / "model.json", {**cfg, "concepts": self.concepts[::-1]})
            with self.assertRaises(ValueError):
                Spanish(root)
            write(root / "model.json", cfg)
            path.write_bytes(path.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                Spanish(root)


if __name__ == "__main__":
    unittest.main()
