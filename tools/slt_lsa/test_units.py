"""Offline tests for weakly supervised, fixed-duration visual units."""

import functools
import operator
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .model import WIDTH, Predictor
from .unit_assessment import check_keys, exclusive, localize, rank, strict_pairs
from .unit_train import Sampler, chunks, consistency, fit, stage_for
from .units import FEATURES, UnitTranslator, bins, collate, neighbor, pool


class UnitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = np.zeros((33, WIDTH), "f")
        self.x[:, 404:505] = 1
        self.x[:, 36] = np.arange(33) / 33

    def test_last_bin(self):
        b = bins(self.x)
        self.assertEqual(tuple(b.shape), (9, FEATURES))
        self.assertAlmostEqual(b[-1, 36].item(), 32 / 33)
        self.assertTrue(torch.isfinite(bins(self.x[:1])).all())
        with self.assertRaises(ValueError):
            bins(self.x[:0])
        with self.assertRaises(ValueError):
            bins(self.x * np.nan)

    def test_neighbor_does_not_see_padding(self):
        a = torch.tensor([[[1.0], [2.0], [3.0], [44.0]]])
        b = neighbor(a, torch.tensor([3]))
        self.assertEqual(
            b[0, :3].tolist(), [[1.0, 1.0, 2.0], [1.0, 2.0, 3.0], [2.0, 3.0, 3.0]]
        )

    def test_pool_length_invariant(self):
        values = torch.ones(2, 5, 3)
        values[0, 2:] = 70
        valid = torch.arange(5)[None] < torch.tensor([[2], [5]])
        torch.testing.assert_close(pool(values, valid), torch.ones(2, 3))

    def test_locality_and_mask(self):
        m = UnitTranslator(15, [5, 6, 7]).eval()
        z = bins(self.x)
        other = z.clone()
        other[-1] += 3
        a = m.encode(*collate([z]))
        b = m.encode(*collate([other, torch.ones((21, FEATURES))]))
        torch.testing.assert_close(
            a[1][0, :-2], b[1][0, : len(z) - 2], atol=1e-5, rtol=1e-4
        )
        self.assertFalse(torch.allclose(a[1][0, -1], b[1][0, len(z) - 1]))
        c = m.encode(*collate([z, torch.ones((21, FEATURES))]))
        torch.testing.assert_close(a[2][0], c[2][0], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(a[0][2][0], c[0][2][0], atol=1e-5, rtol=1e-4)

    def test_gradient_path(self):
        for enabled in [True, False]:
            m = UnitTranslator(10, [4, 6], enabled)
            memory, *_ = m.encode(*collate([bins(self.x)]))
            memory[2].sum().backward()
            self.assertEqual(m.prototypes.grad is not None, enabled)

    def test_contrast(self):
        valid = torch.ones(3, 4, dtype=torch.bool)
        local = torch.ones(3, 4, 2)
        vectors = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])[:, None].expand(
            3, 4, 2
        )
        u = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        a = consistency(local, u, vectors, valid, [0])
        b = consistency(local, u[[0, 2, 1]], vectors[[0, 2, 1]], valid, [0])
        self.assertLess(a.item(), b.item())

    def test_triples(self):
        eps = ["a", "a", "b", "b", "c", "c"]
        sets = [{0}, set(), {0}, set(), {0}, set()]
        samples = Sampler(eps, [20] * 6, sets)
        for batch, queries in samples.batches(0, 1):
            for j, w in enumerate(queries):
                a, b, c = batch[3 * j : 3 * j + 3]
                self.assertNotEqual(eps[a], eps[b])
                self.assertEqual(eps[a], eps[c])
                self.assertIn(w, sets[a] & sets[b])
                self.assertNotIn(w, sets[c])
            parts = list(chunks(batch, queries, samples.sizes, 30))
            self.assertEqual(
                functools.reduce(operator.iadd, [x for x, y in parts], []), batch
            )
            self.assertEqual(
                functools.reduce(operator.iadd, [y for x, y in parts], []), queries
            )
            self.assertTrue(all(len(x) >= len(y) * 3 for x, y in parts))

    def test_stage_order(self):
        self.assertEqual(stage_for(0), 2000)
        self.assertEqual(stage_for(23), 4270)
        with self.assertRaises(ValueError):
            stage_for(24)
        with self.assertRaises(ValueError):
            stage_for(-1)

    def test_strict_criteria(self):
        rows = [
            {"id": "a", "text": "agua hola sol", "video_ref": "x"},
            {"id": "b", "text": "agua días", "video_ref": "x"},
        ]
        self.assertEqual(len(check_keys(rows)), 2)
        terms = exclusive(
            rows, {"agua", "hola", "sol", "días"}, {"hola": 12, "sol": 8, "días": 20}
        )
        self.assertEqual(terms, [["sol", "hola"], ["días"]])
        p = {"real": [{"hypothesis": "sol días"}, {"hypothesis": "días"}]}
        self.assertEqual(strict_pairs(p, terms)["both"]["real"], 0)
        p["real"][0]["hypothesis"] = "sol"
        self.assertEqual(strict_pairs(p, terms)["both"]["real"], 1)
        for i in range(4):
            p["erase" + str(i)] = [
                {"hypothesis": "sol" if i != 2 else ""},
                {"hypothesis": "días"},
            ]
        h = np.zeros((2, 4, 2))
        h[0, 2, 0] = 1
        loc = localize(rows, p, {"words": ["sol", "días"], "positions": h})
        self.assertEqual((loc["strict"], loc["exchanged"], loc["last"]), (1, 0, 0))
        rows[1]["video_ref"] = "y"
        with self.assertRaises(ValueError):
            check_keys(rows)

    def test_ties(self):
        q = rank(np.ones((2, 2)), ["sol", "agua"], [["agua"], ["sol"]])
        self.assertEqual(q["accuracy"], 0.5)
        self.assertEqual(q["joint"]["ties"], 1)
        self.assertIsNone(rank(np.ones((2, 2)), ["sol", "agua"], [[], []])["accuracy"])

    def test_train_and_reload(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "run"
            # Three episodes with positives and within-episode negatives.
            cases = [
                {"episode": str(i % 3), "key": str(i), "video": ""} for i in range(90)
            ]
            texts = [
                "agua" if i < 8 else "lluvia" if i < 16 else "casa" for i in range(90)
            ]
            x = [bins(self.x).half() for _ in texts]
            fit(x, cases, texts, root, epochs=1)
            model = Predictor(root)
            self.assertEqual(model.info["words"], ["agua", "lluvia"])
            a = model.infer([self.x])[0]
            b = model.infer([self.x, self.x[:9]])[0]
            self.assertEqual(a["text"], b["text"])
            np.testing.assert_allclose(a["aux_logits"], b["aux_logits"], atol=1.0e-5)
            (root / "training.json").write_text("[]")
            with self.assertRaises(ValueError):
                Predictor(root)


class RecoveryTest(unittest.TestCase):
    def test_restore_epoch(self):
        from unittest.mock import patch

        from safetensors.torch import load_file

        from . import unit_train as trainer

        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            captions = [
                "agua" if i % 25 < 2 else "fuego" if i % 25 < 4 else "casa"
                for i in range(2474)
            ]
            records = [
                {"key": str(i), "episode": str(i % 3), "video": "", "pose": str(i)}
                for i in range(2474)
            ]
            data = [
                torch.ones(2, FEATURES).half() * (i % 90) / 100 for i in range(2474)
            ]

            def replay(out, resume=False):
                fit(
                    data.copy(),
                    records.copy(),
                    captions.copy(),
                    out,
                    staged=(base, []),
                    resume=resume,
                )

            actual = trainer.Sampler.batches

            def fail_after_first(self, e, seed):
                if e == 1:
                    raise InterruptedError()
                return actual(self, e, seed)

            with patch.object(trainer, "SCHEDULE", ((0, 2),)):
                with (
                    patch.object(trainer.Sampler, "batches", fail_after_first),
                    self.assertRaises(InterruptedError),
                ):
                    replay(base / "restored")
                self.assertTrue((base / "restored" / "progress.pt").exists())
                replay(base / "restored", True)
                replay(base / "clean")
            clean = load_file(str(base / "clean" / "adapter.safetensors"))
            restored = load_file(str(base / "restored" / "adapter.safetensors"))
            for name, t in clean.items():
                torch.testing.assert_close(t, restored[name], rtol=0, atol=0)
