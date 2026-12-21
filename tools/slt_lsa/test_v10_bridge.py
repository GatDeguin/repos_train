import unittest

import numpy as np
import torch

from .v8_contrast import _parser
from .v10_bridge import translate
from .v10_capacity import SEEDS, project


class CheckDiagnostics(unittest.TestCase):
    def test_clipping_only_for_generation(self):
        class TestLanguage:
            def generate(self, z):
                return z

        z = np.array([[-4.0, 0.0, 0.2, 1.0, 9.0]])
        old = z.copy()
        logits = translate(TestLanguage(), z)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(np.array_equal(z, old))
        self.assertAlmostEqual(float(logits.sigmoid()[0, 2]), 0.2)
        self.assertTrue(torch.equal(logits[:, 0], logits[:, 1]))

    def test_equal_budget_and_roles(self):
        sentence = "¿Quién trajo 3 libros? Pedro no quiere comer."
        doc = _parser()(sentence)
        projections, counts = project(doc, set(), set(), "x")
        self.assertEqual(projections["identity"], sentence)
        self.assertIn("comer", projections["operators"])
        self.assertIn("3", projections["structured"])
        self.assertNotIn("3", projections["lexical"])
        for s in SEEDS:
            self.assertEqual(counts["structured"], counts[f"random_{s}"])
        self.assertEqual((projections, counts), project(doc, set(), set(), "x"))
