"""Invariants of the unordered TRAIN representation and reference controls."""

import copy
import unittest

from .train import tokens
from .v8_contrast import _parser
from .v11_roles import MODES, ROLES, encode, intervene


class RolesTest(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(ROLES[0], "none")
        self.assertEqual(len(ROLES), len(set(ROLES)))
        self.assertEqual(len(ROLES), 20)

    def test_number_and_roles(self):
        actual = encode(_parser()("María compra tres manzanas."))
        self.assertEqual(
            actual,
            [
                ["compra", "root", ""],
                ["manzanas", "object", "compra"],
                ["maría", "subject", "compra"],
                ["tres", "quantity", "manzanas"],
            ],
        )

    def test_no_loss(self):
        texts = [
            "¿Quién llevó 2.000 libros?",
            "¿Qué? ¿Qué?",
            "Blanco, blanco y negro.",
            "Todo es un 50,3 % de lo que había antes.",
            "",
            "...",
        ]
        for doc in _parser().pipe(texts):
            events = encode(doc)
            self.assertEqual(events, sorted(events))
            self.assertEqual([e[0] for e in events], sorted(tokens(doc.text)))
            for _, role, head in events:
                self.assertIn(role, ROLES)
                self.assertTrue(head == "" or head in tokens(doc.text))

    def test_question_and_negated_head(self):
        events = encode(_parser()("¿Por qué no llegó el pedido?"))
        self.assertIn(["qué", "question", "llegó"], events)
        self.assertIn(["no", "neg", "llegó"], events)
        self.assertIn(["llegó", "question_root", ""], events)
        self.assertIn(["pedido", "subject", "llegó"], events)

    def test_no_phantom_binding(self):
        events = [
            ["ana", "subject", "habla"],
            ["pedro", "object", "canta"],
            ["no", "neg", "habla"],
            ["habla", "root", ""],
        ]
        for mode in ("swap_roles", "move_neg"):
            self.assertEqual(intervene(events, mode), sorted(events))

    def test_controls(self):
        events = [
            ["juan", "subject", "ama"],
            ["ama", "root", ""],
            ["a", "case", "pedro"],
            ["pedro", "object", "ama"],
            ["no", "neg", "ama"],
            ["odia", "verb", "ama"],
        ]
        previous = copy.deepcopy(events)
        for mode in MODES:
            new = intervene(events, mode)
            self.assertEqual(new, intervene(events[::-1], mode))
            self.assertEqual(sorted(e[0] for e in events), [e[0] for e in new])
            self.assertEqual(events, previous)
            self.assertEqual(sorted(new), new)
            self.assertTrue(all(a is not b for a in events for b in new))
        self.assertEqual(intervene(events, "real"), sorted(events))
        self.assertIn(["juan", "object", "ama"], intervene(events, "swap_roles"))
        self.assertIn(["pedro", "subject", "ama"], intervene(events, "swap_roles"))
        self.assertIn(["no", "neg", "odia"], intervene(events, "move_neg"))
        self.assertTrue(all(e[1:] == ["none", ""] for e in intervene(events, "bag")))
        self.assertIn(["juan", "subject", ""], intervene(events, "strip_heads"))
        with self.assertRaises(ValueError):
            intervene(events, "unknown")
