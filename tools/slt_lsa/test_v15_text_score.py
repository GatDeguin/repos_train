"""Synthetic contracts for free Spanish text and adversarial correspondence probes."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import v15_text_score as audit
from .transfer import digest


def sample():
    rows = [
        {"key": str(i), "samples": s, "episode": e, "y": y}
        for i, (e, s, y) in enumerate(
            [
                ("a", 40, [1, 0]),
                ("a", 32, [0, 0]),
                ("b", 29, [0, 1]),
                ("b", 29, [0, 0]),
                ("c", 32, [0, 0]),
            ]
        )
    ]
    data = {"clips": rows, "pairs": {"neg": [[0, 1]], "question": [[2, 3]]}}
    refs = {
        "0": "no llegó el tren",
        "1": "vuelve el avión",
        "2": "¿cuánto sale el pan?",
        "3": "compro dos cosas",
        "4": "salen 3 vuelos",
    }
    vocab = sorted({w for text in refs.values() for w in audit.SIGNED.findall(text)})
    packet = {
        k: {
            m: text if m.startswith("seed") or m == "real" else "?" for m in audit.MODES
        }
        for k, text in refs.items()
    }
    return data, packet, vocab, refs


def write(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return digest(path)


class TextProbeTest(unittest.TestCase):
    def test_literal_identity_and_seed(self):
        d, p, v, r = sample()
        result = audit.evaluate(d, p, v, r, True)
        real = result["modes"]["real"]
        self.assertEqual(real["content"], 1)
        self.assertEqual(real["wer"], 0)
        self.assertEqual(real["exact_clips"], 5)
        self.assertEqual(real["quantity"]["tp"], 1)
        self.assertEqual(real["quantity_neighbor"]["tp"], 1)
        self.assertEqual(real["neg_next"]["tp"], 1)
        self.assertEqual(real["q_topic"]["tp"], 3)
        self.assertEqual(real, result["modes"]["seed15102"])
        for axis in audit.LINKS:
            self.assertEqual(result["pairs"][axis]["real"]["strict"], 1)
            self.assertEqual(result["pairs"][axis]["blank"]["strict"], 0)
            self.assertEqual(result["pairs"][axis]["rotation"]["strict"], 0)
        self.assertTrue(result["passes"])
        self.assertTrue(result["transfer_signal"])
        self.assertFalse(result["release"])
        self.assertFalse(audit.evaluate(d, p, v, r, False)["transfer_signal"])

    def test_rotation_by_duration_with_ties_and_singleton(self):
        d, p, v, r = sample()
        self.assertEqual(audit.rotation(d["clips"]), {0: 1, 1: 0, 2: 3, 3: 2})
        result = audit.evaluate(d, p, v, r, True)
        self.assertEqual(result["rotation"]["excluded"], 1)
        self.assertEqual(result["rotation"]["matched_real"]["n"], 4)
        self.assertEqual(result["modes"]["rotation"]["n"], 4)
        self.assertEqual(result["vs"]["rotation"]["episodes"], 2)
        self.assertEqual(result["vs"]["rotation"]["n"], 4)
        self.assertEqual(result["vs"]["rotation"]["interval"], [1.0, 1.0])
        d["clips"][4]["episode"] = "a"
        self.assertEqual(audit.rotation(d["clips"]), {0: 1, 1: 4, 4: 0, 2: 3, 3: 2})

    def test_negation_requires_both_and_ordered_link(self):
        ref = ["no viene al cine hoy", "salgo a comprar comida"]
        wrong = ["no va al cine hoy", ref[1]]
        a = audit.pair_check("neg", ref, wrong)
        self.assertTrue(a["both_prefer_own"] and a["direction"])
        self.assertFalse(a["linked"] or a["strict"])
        self.assertFalse(
            audit.pair_check("neg", ref, [ref[0], "no " + ref[1]])["strict"]
        )
        self.assertFalse(audit.pair_check("neg", ref, [ref[0], ""])["strict"])
        self.assertFalse(audit.pair_check("neg", ref, ref[::-1])["strict"])
        self.assertTrue(audit.pair_check("neg", ref, ref)["strict"])

    def test_no_topic_from_outside_question(self):
        refs = ["¿cuándo llega el tren?", "pago el boleto"]
        out = ["cuándo llega el tren ¿mañana?", refs[1]]
        a = audit.pair_check("question", refs, out)
        self.assertTrue(a["direction"])
        self.assertTrue(a["both_prefer_own"])
        self.assertFalse(a["linked"] or a["strict"])
        self.assertFalse(
            audit.pair_check("question", refs, [refs[0], refs[1] + "?"])["strict"]
        )

    def test_missing_gold_is_visible(self):
        refs = ["¿qué?", "tengo hambre"]
        a = audit.contrasts("question", [[0, 1]], refs, refs)
        self.assertEqual(
            (a["n"], a["ref_link"], a["eligible"], a["strict"]), (1, 0, 0, 0)
        )
        self.assertEqual(a["exact"], 1)
        self.assertEqual(audit.contrasts("neg", [], [], [])["n"], 0)
        ref = ["hoy no", "come papa"]
        self.assertFalse(audit.pair_check("neg", ref, ref)["eligible"])

    def test_signs_only_cannot_claim_success(self):
        d, p, v, r = sample()
        for rec in p.values():
            rec["real"] = "¿?"
        out = audit.evaluate(d, p, v, r, True)
        m = out["modes"]["real"]
        self.assertEqual(m["abstentions"], 5)
        self.assertEqual(m["question"]["emitted"], 5)
        self.assertEqual(m["complete_question"]["emitted"], 0)
        self.assertEqual(m["wer"], 1.0)
        self.assertFalse(out["passes"])

    def test_reference_ceiling_and_token_limit(self):
        a = audit.vocabulary(["¿vino?", "vino", "vino mate", "vino " * 129], ["vino"])
        self.assertEqual((a["n"], a["complete"], a["complete_within_limit"]), (4, 2, 1))
        self.assertEqual(a["all_words"], 3)
        self.assertEqual(a["missing_types"], 3)
        self.assertEqual(a["words"] - a["known_words"], 1)

    def test_corrupt_pairs_missing_hypothesis_and_foreign_token(self):
        for fault in ("episode", "reverse", "duplicate", "mode", "vocab", "missing"):
            d, p, v, r = sample()
            if fault == "episode":
                d["clips"][0]["episode"] = "foreign"
            if fault == "reverse":
                d["pairs"]["neg"] = [[1, 0]]
            if fault == "duplicate":
                d["pairs"]["neg"] *= 2
            if fault == "mode":
                del p["0"]["shuffle"]
            if fault == "vocab":
                p["4"]["seed15101"] = "imposible"
            if fault == "missing":
                del r["3"]
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                audit.evaluate(d, p, v, r, True)

    def test_no_eligible_rotation_no_signal(self):
        d, p, v, r = sample()
        d["pairs"] = {"neg": [], "question": []}
        for row in d["clips"]:
            row["episode"] = row["key"]
        a = audit.evaluate(d, p, v, r, True)
        self.assertEqual(a["vs"]["rotation"]["n"], 0)
        self.assertIsNone(a["vs"]["rotation"]["interval"])
        self.assertFalse(a["passes"])

    def test_synthetic_seals_and_reference_order(self):
        d, p, v, r = sample()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "probe"
            out.mkdir()
            for folder in ["held15", "r14"]:
                (root / folder).mkdir()
            source = write(
                root / "r14/data.json", {"clips": [{"key": "old", "episode": "other"}]}
            )
            files = {"vocab.json": write(out / "vocab.json", v)}
            for name in ["norm.npz", "15101.safetensors", "15102.safetensors"]:
                files[name] = write(out / name, "dummy")
            fit = write(
                out / "fit.json",
                {
                    "release": False,
                    "data": source,
                    "protocol": digest(audit.RULE),
                    "files": files,
                    "seeds": [15101, 15102],
                    "epochs": 48,
                },
            )
            ds = write(root / "held15/data.json", d)
            pred = write(out / "dev.json", p)
            seal = {
                "pred": pred,
                "fit": fit,
                "vocab": files["vocab.json"],
                "data": ds,
                "release": False,
            }
            write(out / "dev_seal.json", seal)
            with patch.object(audit, "SOURCE", source):
                write(out / "dev.json", {})
                with self.assertRaisesRegex(ValueError, "unsealed input"):
                    audit.run(root, out, True)
                write(out / "dev.json", p)
                write(root / "held15/refs.json", r)
                first = audit.run(root, out, True)
                self.assertEqual(first, audit.run(root, out, True))
                write(out / "dev_seal.json", {**seal, "release": True})
                with self.assertRaisesRegex(ValueError, "wrong text"):
                    audit.run(root, out, True)


if __name__ == "__main__":
    unittest.main()
