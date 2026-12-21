"""Synthetic checks for V9 adaptation, data controls and paired scoring."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import torch

from .camera import split_screen
from .model import BOS, EOS, WIDTH
from .units import collate
from .v6 import assemble
from .v8 import VideoTranslator
from .v9 import BASE, Pipeline, Readout, extension
from .v9_data import save, transform
from .v9_score import exact
from .v9_swap import fields, swap


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(991)
            self.base = VideoTranslator(2502, [4, 5], [6, 7], [4] * 8, "V")
            self.head = Readout(self.base, 2)
            self.net = Pipeline(self.base, self.head).eval()
            self.items = [assemble(torch.randn(i, WIDTH)) for i in (12, 39)]
        x, self.n = collate(self.items)
        self.memory = self.base.encode(x, self.n)[0]

    def test_initial_passthrough_and_old_logits(self):
        mem = self.head.encode(self.memory, self.n)[0]
        for i in (0, 1, 3):
            self.assertTrue(torch.equal(mem[i], self.memory[i]))
        self.assertTrue(torch.equal(mem[2][:, :BASE], self.memory[2]))
        self.assertEqual(mem[2].shape, (2, BASE + 2))
        self.assertEqual(mem[2][:, BASE:].count_nonzero().item(), 0)
        start = torch.full((2, 1), BOS)
        state = mem[1][None].contiguous()
        old = self.base.step(start, self.memory, state)[0]
        new = self.head.step(start, mem, state)[0]
        torch.testing.assert_close(new[..., :BASE], old)

    def test_frozen_base_and_trainable_residual(self):
        self.assertFalse(any(p.requires_grad for p in self.base.parameters()))
        self.assertFalse(any(p.requires_grad for p in self.head.length.parameters()))
        self.assertTrue(self.head.decoder.weight_ih_l0.requires_grad)
        before = self.memory[1].clone()
        mem = self.head.encode(self.memory, self.n)[0]
        mem[1].sum().backward()
        layer = self.head.change
        self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            layer.weight.sub_(0.01 * layer.weight.grad)
        after = self.head.encode(self.memory, self.n)[0][1]
        self.assertFalse(torch.allclose(before, after))
        self.assertTrue(torch.equal(self.memory[1], before))

    @torch.no_grad()
    def test_tuple_generation_matches_single_clips_with_active_branch(self):
        for layer in (self.head.change, self.head.frame, self.head.shift):
            layer.weight.diagonal().fill_(0.25)
        ids, logs, ordered = self.head.generate(self.memory, self.n, limit=6)
        self.assertEqual(len(ids), 2)
        self.assertEqual(logs.shape, (2, len(ids[0])))
        self.assertEqual(ordered.shape[0], 2)
        for i, item in enumerate(self.items):
            x, n = collate([item])
            mem = self.base.encode(x, n)[0]
            single, scores, units = self.head.generate(mem, n, limit=6)
            self.assertEqual(ids[i][: len(single[0])], single[0])
            self.assertTrue(all(t == EOS for t in ids[i][len(single[0]) :]))
            torch.testing.assert_close(ordered[i], units[0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                logs[i, : scores.shape[1]], scores[0], atol=1e-5, rtol=1e-5
            )


class ControlTests(unittest.TestCase):
    def test_exact_preserves_questions_and_negations(self):
        ref = ["¿Venís?", "No voy."]
        self.assertEqual(exact(ref, ["¿ VENÍS ?", "NO VOY!"]), (2, 1))
        for text in ("Venís", "Venís?", "¿Venís", "¿Venis?"):
            self.assertEqual(exact(ref, [text, "No voy"]), (1, 0))
        self.assertEqual(exact(ref, ["¿Venís?", "voy"]), (1, 0))
        self.assertEqual(exact(["", "..."], ["", "..."]), (0, 0))
        for a, b in (([], []), (ref[:1], ref[:1]), (ref, ref * 2)):
            with self.assertRaises(ValueError):
                exact(a, b)

    def test_training_only_extension(self):
        base = SimpleNamespace(table=["¿", "?", "auto"])
        rows = [{"split": "train", "text": "¿Auto Yaris, Etios o Yaris?"}]
        self.assertEqual(extension(base, rows), ["etios", "o", "yaris"])
        for split in ("test", "dev", "unseen"):
            with self.assertRaises(ValueError):
                extension(base, [*rows, {"split": split, "text": "filtración"}])
        with self.assertRaises(ValueError):
            extension(base, [])

    def test_concurrent_immutable_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.json"
            record = {"keys": list(range(100))}
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs = [pool.submit(save, path, record) for _ in range(12)]
                for job in jobs:
                    job.result()
            with self.assertRaises(ValueError):
                save(path, {"keys": []})
            self.assertEqual(json.loads(path.read_bytes()), record)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_control_alignment(self):
        items = [torch.arange(i).reshape(i, 1).half() for i in (3, 6, 9, 13)]
        self.assertEqual([len(x) for x in transform(items, "equal")], [5, 5, 11, 11])
        for a, b, x in zip(
            transform(items, "shuffle"), transform(items, "shuffle"), items, strict=True
        ):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(a.sort(dim=0).values, x))
        with self.assertRaises(ValueError):
            transform(items[:3], "equal")

    def test_swap_only_selected_frames_and_landmarks(self):
        regions = fields()
        self.assertEqual(
            sorted(regions["body"] + regions["hands"] + regions["face"]),
            regions["geometry"],
        )
        x = torch.zeros(8, 1276)
        y = torch.arange(1, 4).float()[:, None].expand(-1, 1276)
        hands = regions["hands"]
        expected = torch.zeros_like(x)
        expected[2:4, hands] = 2
        torch.testing.assert_close(swap(x, y, hands, q=1), expected)
        self.assertEqual(x.count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            swap(x[:, :505], y, hands)


class SplitScreenTests(unittest.TestCase):
    def test_separate_sides_and_reject_unknown(self):
        x = torch.arange(110).reshape(10, 11)
        a, b = (split_screen(x, side) for side in ("left", "right"))
        torch.testing.assert_close(a, x[2:8, :5])
        torch.testing.assert_close(b, x[2:8, 5:])
        with self.assertRaises(ValueError):
            split_screen(x, "unknown")


if __name__ == "__main__":
    unittest.main()
