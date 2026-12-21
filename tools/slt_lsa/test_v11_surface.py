"""Synthetic, parser-free regression checks for the V11 surface measures."""

import json
import unittest

from .v11_surface import surface


class SurfaceTests(unittest.TestCase):
    def test_wrong_structure(self):
        a = ["Eva llama a Ana", "Ana llama a Eva"]
        b = ["Ana llama a Eva", "Eva llama a Ana"]
        same = surface(a, a)
        other = surface(a, b)
        self.assertEqual(same["bigram"], 1)
        self.assertEqual(same["exact_pairs"], 1)
        self.assertEqual(same["both_prefer_own"], 1)
        self.assertEqual(same["bilateral"], 1)
        self.assertEqual(other["bigram"], 1 / 3)
        self.assertEqual(other["both_prefer_own"], 0)
        self.assertEqual(other["exact_pairs"], 0)
        self.assertEqual(other["wer"], 0.5)
        half = surface(a, [a[0], a[0]])
        self.assertEqual(half["both_prefer_own"], 0)
        self.assertEqual(half["exact"], 0.5)
        self.assertEqual(half["exact_pairs"], 0)

    def test_ties_never_win(self):
        panel = ["Alma viaja", "Alma viaja", "Ana", "Lola"]
        score = surface(panel, panel)
        self.assertEqual(score["bigram"], 0.5)
        self.assertEqual(score["bigram_eligible"], 2)
        self.assertEqual(score["exact_pairs"], 2)
        self.assertEqual(score["both_prefer_own"], 0)

    def test_bigrams_are_multisets_and_macro(self):
        refs = ["gato gato gato gato", "casa azul"]
        hyps = ["gato gato", "casa roja"]
        d = surface(refs, hyps)
        # F1 of first clip is 2/(3+1), the second contributes zero.
        self.assertEqual(d["bigram"], 0.25)
        self.assertEqual(d["words"], 6)
        self.assertEqual(d["edits"], 3)
        self.assertEqual(d["wer"], 0.5)

    def test_empty_and_formatting(self):
        d = surface(["", "¿?"], ["", "¿?"])
        self.assertIsNone(d["wer"])
        self.assertEqual(d["bigram"], 0)
        self.assertEqual(d["abstentions"], 2)
        self.assertEqual(d["exact"], 0)
        self.assertEqual(d["complete_question"]["n"], 0)
        self.assertEqual(surface(["sol", "nube"], ["", ""])["wer"], 1)
        self.assertGreater(
            surface(["sol", "nube"], ["sale el sol", "nube gris hoy"])["wer"], 1
        )
        json.dumps(d, allow_nan=False)

    def test_negation_collision(self):
        refs = ["No salió y entró", "Salió y no entró"]
        d = surface(refs, refs[::-1])
        self.assertEqual(d["neg"]["f1"], 1)
        self.assertEqual(d["neg_next"]["tp"], 0)
        self.assertEqual(d["neg_next"]["fp"], 2)
        self.assertEqual(d["neg_next"]["spurious"], 0)
        d = surface(["No sé y no sé", "Nada"], ["No sé", "Nunca jamás"])
        self.assertEqual(d["neg_next"]["n"], 2)
        self.assertEqual(d["neg_next"]["tp"], 1)
        self.assertEqual(d["neg_next"]["fn"], 1)
        self.assertEqual(d["neg"]["spurious"], 1)
        self.assertEqual(d["neg_next"]["spurious"], 1)

    def test_question_scope_no_fictitious_cross_span_ngrams(self):
        a = "¿Viene la niña? ¿Sale la maestra?"
        d = surface([a], [a.lower().replace("? ¿", " ")], False)
        self.assertEqual(d["wer"], 0)
        self.assertEqual(d["bigram"], 1)
        self.assertEqual(d["exact"], 0)
        self.assertEqual(d["q_topic"]["n"], 4)
        self.assertEqual(d["q_topic"]["emitted"], 5)
        self.assertEqual(d["q_topic"]["tp"], 4)
        self.assertAlmostEqual(d["q_topic"]["f1"], 8 / 9)
        d = surface(["¿CÓMO sigue?", "¿Hoy canta?"], ["¿cómo, sigue?", "Hoy canta?"])
        self.assertEqual(d["exact"], 0.5)
        self.assertEqual(d["wer"], 0)
        self.assertEqual(d["question"]["tp"], 2)
        self.assertEqual(d["complete_question"]["tp"], 1)
        self.assertEqual(d["q_topic"]["tp"], 1)
        self.assertEqual(d["q_topic"]["fn"], 1)

    def test_quantities_and_directed_attachment(self):
        refs = ["2 naranjas 3 peras", "caja 8"]
        d = surface(refs, ["3 naranjas 2 peras", "8 caja"])
        self.assertEqual(d["quantity"]["tp"], 3)
        self.assertEqual(d["quantity_neighbor"]["n"], 3)
        self.assertEqual(d["quantity_neighbor"]["tp"], 0)
        self.assertEqual(d["quantity_neighbor"]["fp"], 3)
        d = surface(["3"], ["3"], paired=False)
        self.assertEqual(d["quantity"]["f1"], 1)
        self.assertEqual(d["quantity_neighbor"]["f1"], 0)

    def test_counts_never_cross_clips(self):
        d = surface(["nunca vio", "dos ojos"], ["dos ojos", "nunca vio"])
        self.assertEqual(d["neg"]["tp"], 0)
        self.assertEqual(d["neg"]["fp"], 1)
        self.assertEqual(d["neg"]["spurious"], 1)
        self.assertEqual(d["neg_next"]["tp"], 0)
        self.assertEqual(d["neg_next"]["fn"], 1)

    def test_unsupported_panels(self):
        for a, b in (([], []), (["x"], ["x"]), (["x", "x"], ["x"]), ("xx", "xx")):
            with self.assertRaises(ValueError):
                surface(a, b)
        with self.assertRaises(TypeError):
            surface(["x", "x"], ["x", None])
        for n in [1, 2]:
            d = surface(["hoy viajó"] * n, ["hoy viajó"] * n, False)
            self.assertTrue(
                all(
                    d[k] is None
                    for k in ("both_prefer_own", "bilateral", "exact_pairs", "pairs")
                )
            )


if __name__ == "__main__":
    unittest.main()
