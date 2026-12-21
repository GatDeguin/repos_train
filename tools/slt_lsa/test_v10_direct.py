"""Synthetic sequence checks for the direct pose-to-Spanish control."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .train import write
from .transfer import digest
from .v10_direct import EPOCHS, SEED, TEXT_SHA, TRAIN_SHA, Direct, Temporal, encode_text
from .v10_loop import batch, cache
from .v10_spanish import RESERVED, Decoder, names_hash


class DirectTests(unittest.TestCase):
    def setUp(self):
        self.vocab = RESERVED + ["?", "agua", "casa", "no", "¿"]
        self.concepts = ["@neg", "@q", "agua", "casa"]
        rng = np.random.default_rng(61201)
        self.xs = [rng.normal(size=(n, 1276)).astype("f2") for n in (19, 33, 8)]
        for x in self.xs:
            x[:, 404:505] = 1
        self.z, self.n = batch(cache(self.xs), [0, 1, 2])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(667)
            self.net = Temporal(self.vocab, self.concepts).eval()

    def test_auxiliary_head_off_inference_path(self):
        ref = self.net.generate(self.z, self.n, limit=5)
        with torch.no_grad():
            self.net.aux.weight.zero_()
            self.net.aux.bias.fill_(-999.0)
        changed = self.net.generate(self.z, self.n, limit=5)
        self.assertEqual(ref, changed)

    def test_padding_and_order(self):
        state, _, values, valid = self.net.encode(self.z, self.n)
        perturbed = self.z.masked_fill(~valid[:, :, None], 777.0)
        a, _, b, _ = self.net.encode(perturbed, self.n)
        torch.testing.assert_close(a, state)
        torch.testing.assert_close(b, values)
        shuffled = self.z.clone()
        shuffled[1] = shuffled[1].flip(0)
        self.assertFalse(
            torch.allclose(state[1], self.net.encode(shuffled, self.n)[0][1])
        )
        for j, t in enumerate(self.n.tolist()):
            s = self.net.encode(self.z[j : j + 1, : (t + 3) // 4], self.n[j : j + 1])[
                0
            ][0]
            torch.testing.assert_close(s, state[j], rtol=1e-4, atol=1e-5)
        with self.assertRaises(ValueError):
            self.net.encode(self.z, self.n - 8)

    def test_gradient_and_source_copy(self):
        lm = Decoder(self.vocab, self.concepts, torch.zeros(4))
        self.net.initialize(lm)
        torch.testing.assert_close(self.net.embed.weight, lm.embed.weight)
        y = torch.ones(3, 4)
        refs = [{"split": "train", "text": t} for t in ("¿agua?", "no", "casa")]
        seq = torch.nn.utils.rnn.pad_sequence(
            encode_text(refs, self.vocab), batch_first=True
        )
        self.net.loss(self.z, self.n, seq, y, torch.ones(4)).backward()
        for w in (
            self.net.aux.weight,
            self.net.encoder.weight_ih_l0_reverse,
            self.net.embed.weight,
            self.net.key.weight,
            self.net.value.weight,
        ):
            self.assertTrue(torch.isfinite(w.grad).all())
            self.assertGreater(w.grad.norm().item(), 0.0)
        self.assertIsNone(lm.embed.weight.grad)
        for split in ("test", "dev"):
            with self.assertRaises(ValueError):
                encode_text([*refs, {"split": split, "text": "agua"}], self.vocab)

    def test_checkpoint_and_input_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "decoder.safetensors"
            save_file(self.net.state_dict(), str(path))
            cfg = {
                "version": 10,
                "arm": "direct",
                "seed": SEED,
                "epochs": EPOCHS,
                "language": TEXT_SHA,
                "training": TRAIN_SHA,
                "vocab": self.vocab,
                "concepts": self.concepts,
                "concept_hash": names_hash(self.concepts),
                "vocab_hash": names_hash(self.vocab),
                "weights": digest(path),
            }
            write(root / "model.json", cfg)
            m = Direct(root)
            a = m.generate(self.xs)
            self.assertEqual(a[::-1], m.generate(self.xs[::-1]))
            self.assertEqual(a, m.from_prepared(cache(self.xs)))
            self.assertEqual(set(a[0]), {"text", "terminated"})
            for x in self.xs:
                x[:, 505:] = 0
            self.assertEqual(a, m.generate(self.xs))
            with self.assertRaises(ValueError):
                m.generate([self.xs[0][:, :505]])
            write(root / "model.json", {**cfg, "language": "mismatch"})
            with self.assertRaises(ValueError):
                Direct(root)
            write(root / "model.json", cfg)
            path.write_bytes(path.read_bytes() + b"1")
            with self.assertRaises(ValueError):
                Direct(root)


if __name__ == "__main__":
    unittest.main()
