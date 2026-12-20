"""Tests of the automatic proxy. Fixtures below are not evaluation examples."""

import importlib.util
import json
import unittest

from .v8_contrast import describe_many, evaluate, pairs, successes


class PanelGuardTests(unittest.TestCase):
    def test_mixing_and_reuse(self):
        row = {"id": "i", "split": "test", "text": "A", "video_ref": "r"}
        with self.assertRaises(ValueError):
            pairs([row, {**row, "id": "j", "split": "dev"}])
        with self.assertRaises(ValueError):
            pairs([row, row])
        with self.assertRaises(ValueError):
            pairs([row])
        self.assertEqual(pairs([]), [])

    def test_controls_have_same_length(self):
        for refs, hyps in [(["a"], ["b"]), (["a", "b"], ["c"]), ([], [])]:
            with self.assertRaises(ValueError):
                evaluate(refs, hyps, {})
        self.assertEqual(describe_many([]), {})


@unittest.skipUnless(
    importlib.util.find_spec("es_core_news_sm"), "optional Spanish parser"
)
class ContrastTests(unittest.TestCase):
    examples = (
        ("El perro persigue al gato.", "El gato persigue al perro."),
        ("Ana lleva dos libros y tres cajas.", "Ana lleva tres libros y dos cajas."),
        ("Ana compra dos libros.", "Ana compra tres libros."),
        ("Ana compra dos libros.", "Luis compra dos libros."),
        ("Ana no compra libros.", "Ana no vende libros."),
        (
            "¿quiénes organizan el encuentro?",
            "¿cómo empezó este encuentro?",
        ),
        ("Juan cocina la sopa.", "Juan no cocina la sopa."),
    )

    @classmethod
    def setUpClass(cls):
        cls.refs = [t for x in cls.examples for t in x]
        cls.junk = [
            "",
            "libros",
            "¿encuentro?",
            "¿quiénes organizan el encuentro",
            "sin embargo, la niña compró libros.",
        ]
        cls.cache = json.loads(json.dumps(describe_many(cls.refs + cls.junk)))

    def test_identity_swap_and_abstention(self):
        n = len(self.examples)
        self.assertEqual(successes(self.refs, self.refs, self.cache), list(range(n)))
        swap = [self.refs[i ^ 1] for i in range(2 * n)]
        self.assertEqual(successes(self.refs, swap, self.cache), [])
        self.assertEqual(evaluate(self.refs, swap, self.cache)["frame_hits"], 0)
        abstained = evaluate(self.refs, [""] * (2 * n), self.cache)
        self.assertEqual((abstained["abstentions"], abstained["successes"]), (2 * n, 0))
        self.assertEqual(abstained["eligible_pairs"], n)
        self.assertTrue(
            all(isinstance(value, (int, float)) for value in abstained.values())
        )

    def test_one_side_or_one_token_is_not_enough(self):
        for a, b in self.examples:
            for x in [
                "",
                a,
                "libros",
                "¿encuentro?",
                "¿quiénes organizan el encuentro",
            ]:
                self.assertEqual(successes([a, b], [a, x], self.cache), [])

    def test_repeated_reference_and_unresolved_reference(self):
        a, b = self.examples[0]
        q = evaluate([a, a, b, "libros"], [a, a, b, "libros"], self.cache)
        self.assertEqual((q["pairs"], q["eligible_pairs"], q["successes"]), (2, 0, 0))

    def test_scope_and_markers(self):
        self.assertFalse(self.cache["sin embargo, la niña compró libros."]["negation"])
        changed = evaluate(self.refs, self.refs, self.cache)
        self.assertGreater(changed["subject_successes"], 0)
        self.assertGreater(changed["object_successes"], 0)
        self.assertGreater(changed["negation_successes"], 0)
        self.assertGreater(changed["referent_successes"], 0)
        self.assertGreater(changed["question_successes"], 0)
        self.assertGreater(changed["quantity_successes"], 0)
        self.assertGreater(changed["action_successes"], 0)
        self.assertEqual(changed["quantity_spurious"], 0)

    def test_secondary_pairs_are_distinct_and_within_episode(self):
        a, b = self.examples[5]
        rows = [
            {"text": t, "video_ref": "r", "id": str(i), "split": "dev"}
            for i, t in enumerate([a, b, b, a])
        ]
        self.assertEqual(pairs(rows[:2]), [])
        self.assertEqual(pairs(rows), [(0, 2, "question"), (1, 3, "question")])
        for row in rows[:2]:
            row["video_ref"] = "other"
        self.assertEqual(pairs(rows), [])


if __name__ == "__main__":
    unittest.main()
