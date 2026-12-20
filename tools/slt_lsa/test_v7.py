import importlib.util
import unittest

import torch

from .model import BOS, EOS, WIDTH
from .units import collate
from .v6 import assemble
from .v7 import V7Translator
from .v7_folds import keep
from .v7_language import describe, kind, matches, parser
from .v7_predict import transform
from .v7_score import aligned, strict
from .v7_train import counterfactual, objective, tagloss


class ComponentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6)
        self.m = V7Translator(24, [4, 5], "T", 12, 9)
        self.items = [assemble(torch.randn(i, WIDTH)) for i in (13, 35)]

    def test_backbone_identity(self):
        x, n = collate(self.items)
        base, geom, _ = self.m.frozen(x, n)
        mem, aux = self.m.adapt(base, geom, n)
        for a, b in zip(base, mem, strict=True):
            self.assertTrue(torch.equal(a, b))
        for name, p in self.m.named_parameters():
            self.assertEqual(p.requires_grad, name.startswith("roles."))
        att = aux["attention"]
        torch.testing.assert_close(att.sum(-1), torch.ones(2, 2))
        self.assertEqual(att[0, :, n[0] :].count_nonzero(), 0)

    def test_padding_invariance_after_shift(self):
        with torch.no_grad():
            self.m.roles.shift.weight.normal_(std=0.15)
            self.m.roles.detail.weight.normal_(std=0.15)
        a = self.m.encode(*collate(self.items))[0]
        b = self.m.encode(*collate(self.items[:1]))[0]
        torch.testing.assert_close(a[0][0, :4], b[0][0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(a[2][0], b[2][0], atol=1e-5, rtol=1e-5)

    def test_missing_targets(self):
        x = torch.randn(5, 3, requires_grad=True)
        loss = tagloss(x, torch.zeros_like(x))
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(x.grad.count_nonzero(), 0)

    def test_heads_switch(self):
        x, n = collate(self.items)
        base, g, _ = self.m.frozen(x, n)
        tags = [torch.eye(s)[:2] for s in (12, 9, 12)]
        y = torch.tensor([[BOS, 4, 5, EOS], [BOS, 8, EOS, 0]])
        for arm in ("0", "N", "Q", "D", "T"):
            self.m.variant = arm
            self.m.zero_grad(set_to_none=True)
            loss, parts = objective(
                self.m, base, g, n, y, torch.eye(2), tags, torch.arange(24) > 3
            )
            loss.backward()
            for layer, arms in (
                ("scope", "NT"),
                ("interrogative", "QT"),
                ("topic", "QT"),
            ):
                self.assertEqual(
                    bool(getattr(self.m.roles, layer).weight.grad.abs().sum()),
                    arm in arms,
                )
            self.assertEqual(bool(parts[3]), arm in "DT")
            self.assertIsNone(self.m.decoder.weight_hh_l0.grad)

    def test_identical_input_counterfactual(self):
        mem = self.m.encode(*collate([self.items[0]] * 2))[0]
        y = torch.tensor([[BOS, 5, EOS], [BOS, 8, EOS]])
        loss = counterfactual(self.m, mem, y, torch.arange(24) > 3)
        torch.testing.assert_close(
            loss, torch.nn.functional.softplus(torch.tensor(0.5))
        )
        self.assertEqual(
            counterfactual(self.m, mem, y, torch.zeros(24, dtype=torch.bool)).item(), 0
        )

    def test_control_duration(self):
        a, b = [torch.full((n, 3), v) for n, v in [(3, 1.0), (7, -5.0)]]
        x, y = transform([a, b], "resampled")
        self.assertEqual(x.shape, a.shape)
        self.assertEqual(y.shape, b.shape)
        self.assertTrue((x == -5).all() and (y == 1).all())
        for orig, blank in zip([a, b], transform([a, b], "blank"), strict=True):
            self.assertEqual(len(orig), len(blank))
            self.assertFalse(blank.any())
        with self.assertRaises(ValueError):
            transform([a], "reverse")


class EvaluationTests(unittest.TestCase):
    def test_both_sides_removed(self):
        train = [
            {
                "text": "las ocho palabras que buscaré dentro de esta oración",
                "split": "train",
            }
        ]

        def make(t, i):
            return {"text": t, "video_ref": "x04042021", "id": "x_" + str(i)}

        good = make("bueno", 12)
        for bad in [
            make(train[0]["text"], 56),
            make("y las ocho palabras que buscaré dentro de esta", 23),
            make("a", 259),
            make("b", 369),
        ]:
            self.assertEqual(keep([good, bad, good, good], train), [2, 3])

    def test_complete_or_nothing(self):
        r = ["¿no llega el barco?", "viene un avión"]
        self.assertEqual(strict(r, r), [0])
        for s in [
            "no llega el barco",
            "¿llega el barco?",
            "¿no?",
            "¿no llega el barco",
        ]:
            self.assertEqual(strict(r, [s, r[1]]), [])

    def test_interrogative_kind(self):
        self.assertEqual(kind(["por", "qué", "viene"]), "why")
        self.assertEqual(kind(["llega", "mañana"]), "polar")
        self.assertEqual(kind(["de", "quién"]), "person")

    def test_dependent_topic(self):
        r = {"q": [("person", ["viajar"])], "n": ["comprar"]}
        h = {"q": [("where", ["viajar"])], "n": ["pagar"]}
        for mode in ("neg_head", "q_type", "q_topic"):
            self.assertEqual(matches([r], [h], mode)["hits"], 0)
            self.assertEqual(matches([r], [r], mode)["hits"], 1)

    def test_swap(self):
        ref = ["barco", "avión"]
        out = [{"text": q} for q in ref]
        self.assertEqual(aligned(ref, out, out[::-1])["gap"], 1.0)
        self.assertEqual(aligned(ref, out, out)["ties"], 1)

    @unittest.skipUnless(
        importlib.util.find_spec("es_core_news_sm"), "optional Spanish parser"
    )
    def test_syntax(self):
        nlp = parser()
        self.assertIn("comprar", describe(nlp("no compramos pan."))["n"])
        q = describe(nlp("¿quién compró pan? llegaron tarde."))["q"]
        self.assertEqual(q[0][0], "person")
        self.assertIn("pan", q[0][1])
        self.assertNotIn("llegar", q[0][1])
