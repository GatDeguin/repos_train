"""Small fixtures, independent of the V11 weights and predictions."""

import json
import tempfile
import unittest
from pathlib import Path

from .corpus import key
from .transfer import digest
from .v11_text_score import SEEDS, decision, evaluate, overlap, read_sealed


def row(k, ep, text):
    return {
        "id": k,
        "video_ref": ep,
        "text": text,
        "fps": 30,
        "n_frames": 90,
        "split": "train",
    }


def panel():
    fit = [row("fit", "unused", "Mara come pan")]
    held = []
    events = {}
    for j in range(10):
        a = row(f"A{j}", str(j), "Mara come pan")
        b = row(f"B{j}", str(j), "Luis no llegó pero llamó")
        held.extend((a, b))
        events[key(a)] = sorted(
            [
                ["mara", "subject", "come"],
                ["come", "root", ""],
                ["pan", "object", "come"],
            ]
        )
        events[key(b)] = sorted(
            [
                ["luis", "subject", "llegó"],
                ["no", "neg", "llegó"],
                ["llegó", "root", ""],
                ["pero", "link", "llamó"],
                ["llamó", "verb", "llegó"],
            ]
        )
    texts = [r["text"] for r in held]
    mode = {
        "real": texts,
        "bag": [" ".join(reversed(t.split())) for t in texts],
        "swap_roles": [
            "pan come mara" if i % 2 == 0 else t for i, t in enumerate(texts)
        ],
        "move_neg": [
            "Luis llegó pero no llamó" if i % 2 else t for i, t in enumerate(texts)
        ],
        "strip_heads": list(texts),
    }
    return (
        fit,
        held,
        events,
        {
            "keys": [key(r) for r in held],
            "modes": mode,
            "seeds": {s: {"real": texts, "bag": mode["bag"]} for s in SEEDS},
        },
    )


class TextScoreTests(unittest.TestCase):
    def test_paired_metrics_and_leakage_filter(self):
        score = evaluate(*panel())
        self.assertTrue(score["passed"])
        self.assertFalse(score["release"])
        self.assertEqual(score["decision"]["episodes_won"], 10)
        self.assertEqual(score["paired"]["real"]["exact_pairs"], 10)
        self.assertEqual(score["clean"]["n"], 10)
        self.assertEqual(score["clean"]["pairs"], 0)
        self.assertIsNone(score["clean"]["paired"])
        self.assertEqual(score["sign_flip_tail"], 1 / 1024)
        self.assertEqual(score["seeds"]["61102"]["episodes_won"], 10)
        for item in score["episodes"].values():
            self.assertEqual(item["without"]["real"]["n"], 18)
            self.assertEqual(item["without"]["gain"], score["decision"]["gain"])
        json.dumps(score, allow_nan=False)

    def test_intervention_uses_only_eligible_rows(self):
        q = evaluate(*panel())["interventions"]
        self.assertEqual(q["swap_roles"]["n"], 10)
        self.assertEqual(q["swap_roles"]["changed_words"], 10)
        self.assertEqual(q["swap_roles"]["wins"], 10)
        self.assertEqual(q["move_neg"]["real"]["neg_next"]["tp"], 10)
        self.assertEqual(q["move_neg"]["altered"]["neg_next"]["tp"], 0)
        self.assertEqual(q["strip_heads"]["ties"], 20)
        self.assertEqual(q["strip_heads"]["bigram_drop"], 0)
        fit, held, ev, packet = panel()
        packet["modes"]["swap_roles"][1] = "Luis llegó pero no llamó"
        with self.assertRaisesRegex(ValueError, "unchanged"):
            evaluate(fit, held, ev, packet)

    def test_spellings_and_ngrams(self):
        selected, count = overlap(
            ["¿Cómo estás?", "hoy salimos a pasear al centro"],
            [
                "¡cómo estás!",
                "hoy salimos a pasear al parque",
                "salimos a pasear al parque",
                "salimos",
            ],
        )
        self.assertEqual(selected, {2, 3})
        self.assertEqual(count, {"identical": 1, "shared_five": 1, "either": 2})

    def test_marker_budget_and_order(self):
        for keyname in ("order", "seed", "word", "memory", "events"):
            fit, held, ev, packet = panel()
            if keyname == "order":
                packet["keys"].reverse()
            if keyname == "seed":
                packet["seeds"].pop("61103")
            if keyname == "word":
                packet["modes"]["bag"][0] += " pan"
            if keyname == "memory":
                fit[0]["video_ref"] = "1"
            if keyname == "events":
                ev[packet["keys"][0]][0][2] = "missing"
            with self.assertRaises(ValueError):
                evaluate(fit, held, ev, packet)

    def test_gate_and_ties(self):
        def rule(gain, wer, wins):
            d = {
                "real": {"words": 10, "bigram": 0.5 + gain, "wer": wer},
                "bag": {"words": 10, "bigram": 0.5, "wer": 0.3},
            }
            by_ep = {i: {"gain": 0.1 if i < wins else 0} for i in range(10)}
            return decision(d, by_ep)["passed"]

        self.assertTrue(rule(0.02, 0.29, 7))
        self.assertFalse(rule(0.0199, 0.29, 7))
        self.assertFalse(rule(0.02, 0.30, 7))
        self.assertFalse(rule(0.02, 0.29, 6))

    def test_seal_before_scoring(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            q = p / "holdout.json"
            q.write_text('{"fixture":1}')
            (p / "holdout_seal.json").write_text(json.dumps({"sha": digest(q)}))
            self.assertEqual(read_sealed(p)[0], {"fixture": 1})
            q.write_text("changed")
            with self.assertRaisesRegex(ValueError, "modified holdout"):
                read_sealed(p)


if __name__ == "__main__":
    unittest.main()
