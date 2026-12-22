"""Private-model round trip and no dependence on evaluation companions."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from slt_lsa import v21_neural as neural
from slt_lsa.test_v14 import clip


class NeuralTest(unittest.TestCase):
    def test_word_generator(self):
        xs = [clip(48), clip(30)[:, :505], clip(22)]
        labels = ["¿Hace frío?", "Llueve.", "Hace sol."]
        with tempfile.TemporaryDirectory() as folder, patch.object(neural, "EPOCHS", 2):
            a, b = Path(folder) / "a", Path(folder) / "b"
            neural.fit(xs, labels, 123, a)
            neural.fit(xs, labels, 123, b)
            for name in ["config.json", "model.safetensors"]:
                self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())
            meta = json.loads((a / "config.json").read_bytes())
            self.assertEqual(
                meta["vocab"], sorted(["¿", "?", "hace", "frío", "llueve", "sol"])
            )
            self.assertFalse(meta["release"])
            model = neural.load(a)
            hyp = model.predict(xs)
            self.assertEqual(hyp, model.predict(xs[::-1])[::-1])
            self.assertEqual(hyp, [model.predict([x])[0] for x in xs])
            self.assertEqual(hyp, model.predict([x[:, :505] for x in xs]))
            self.assertTrue(
                all(set(neural.TOKEN.findall(s)) <= set(meta["vocab"]) for s in hyp)
            )
            self.assertEqual([], model.predict([]))
            with self.assertRaises(FileExistsError):
                neural.fit(xs, labels, 123, a)
            (a / "model.safetensors").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                neural.load(a)

    def test_invalid_training_examples(self):
        with tempfile.TemporaryDirectory() as folder:
            for poses, texts in [
                ([], []),
                ([clip()], []),
                ([clip()], ["..."]),
                ([clip(0)], ["a"]),
                ([clip()[:, :504]], ["a"]),
            ]:
                with self.assertRaises(ValueError):
                    neural.fit(poses, texts, 1, folder)
            self.assertEqual([], list(Path(folder).iterdir()))

    def test_sampling_and_full_vocabulary(self):
        # If the vocabulary exceeds the negative budget the estimator must
        # still keep both the last word in the vocabulary and the stop token.
        neural.configure()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            model = neural.VisualWords(360)
            rows = [neural._windows(clip()), neural._windows(clip(22))]
            state = model.encode(rows)
            gold = torch.tensor([[359, 123, 0], [42, 0, -1]])
            token = model.decode(state, torch.zeros_like(gold), gold=gold)
            self.assertTrue(torch.isfinite(token))
            token.backward()
            self.assertTrue(torch.all(model.out.bias.grad[[0, 42, 123, 359]] < 0))
            model.eval()
            scores, _ = model.decode(state, torch.zeros((2, 1), dtype=torch.long))
            self.assertEqual(scores.shape, (2, 1, 360))
            self.assertTrue(np.isfinite(scores.detach().numpy()).all())


if __name__ == "__main__":
    unittest.main()
