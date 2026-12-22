"""No video data, network or project-specific files required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import v27_guard as audit
from .v25_train import write_arrays
from .v27_model import Translator


class TestGuard(unittest.TestCase):
    def setUp(self):
        self.rows = {
            k: {
                "frames": [i * 32, (i + 1) * 32],
                "fps": 25,
                "group": "A",
                "file": "test",
                "job": j,
                "text": t,
            }
            for i, (k, j, t) in enumerate(
                [
                    ("one", "a", "un destino"),
                    ("two", "b", "nos vemos"),
                    ("three", "", ""),
                ]
            )
        }
        self.views = {
            r: {k: np.zeros((32, 505), np.float16) for k in self.rows}
            for r in audit.ROUTES
        }
        self.secs = dict.fromkeys(self.rows, 32 / 25)
        self.pred = {
            m: {k: dict.fromkeys(audit.ROUTES, "") for k in self.rows}
            for m in audit.BASE
        }
        self.panel = self.pred["align"]

    def check(self):
        audit.check_data(self.rows, self.views, self.secs)

    def test_adjacent(self):
        self.check()

    def test_overlap(self):
        self.rows["one"]["frames"] = [1, 33]
        with self.assertRaises(ValueError):
            self.check()

    def test_file_leak(self):
        self.rows["two"]["group"] = "B"
        with self.assertRaises(ValueError):
            self.check()

    def test_wrong_rate(self):
        self.rows["one"]["fps"] = 30
        with self.assertRaises(ValueError):
            self.check()

    def test_invalid_dtype(self):
        self.views["native"]["one"] = np.zeros((32, 505), np.float32)
        with self.assertRaises(ValueError):
            self.check()

    def test_invalid_length(self):
        self.views["native"]["one"] = np.zeros((33, 505), np.float16)
        with self.assertRaises(ValueError):
            self.check()

    def test_nonfinite(self):
        self.views["fixed"]["one"][3, 8] = np.nan
        with self.assertRaises(ValueError):
            self.check()

    def test_coverage(self):
        audit.check_panel(self.pred, self.pred["words"], set(self.rows), "cn")
        self.pred["blank"].pop("two")
        with self.assertRaises(ValueError):
            audit.check_panel(self.pred, self.pred["words"], set(self.rows), "cn")

    def test_missing_control(self):
        self.pred.pop("permuted")
        with self.assertRaises(ValueError):
            audit.check_panel(self.pred, self.pred["words"], set(self.rows), "cn")

    def test_no_lone_route(self):
        self.panel["one"].pop("native")
        with self.assertRaises(ValueError):
            audit.check_panel(self.pred, self.pred["words"], set(self.rows), "cn")

    def test_explicit_silence(self):
        self.panel["one"]["fixed"] = None
        with self.assertRaises(ValueError):
            audit.check_panel(self.pred, self.pred["words"], set(self.rows), "cn")

    def test_one_route_wrong(self):
        self.panel["one"]["fixed"] = "un destino"
        self.panel["two"] = dict.fromkeys(audit.ROUTES, "nos vemos")
        self.panel["three"]["native"] = "nos vemos"
        v = audit.counts(self.rows, self.panel)
        self.assertEqual([v["exact"], v["pairs"], v["false_emissions"]], [1, 0, 1])
        self.panel["one"]["native"] = "un destino"
        self.assertEqual(audit.counts(self.rows, self.panel)["pairs"], 1)

    def test_reject_unsealed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "seal.json").write_text('{"release":true}')
            with self.assertRaises(ValueError):
                audit.audit(root, root, "cn")

    def test_no_publication_even_if_all_correct(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(
                audit,
                "audit",
                return_value={"exact": 6, "pairs": 3, "false_emissions": 0},
            ),
        ):
            audit.guard(d, d)
            r = json.loads((Path(d) / "decision.json").read_bytes())
            for flag in ["release", "promotion", "human_validation"]:
                self.assertIs(r[flag], False)
            self.assertIsNone(r["subtitle"])

    def test_no_decision_after_failed_audit(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(audit, "audit", side_effect=ValueError),
        ):
            with self.assertRaises(ValueError):
                audit.guard(d, d)
            self.assertFalse((Path(d) / "decision.json").exists())


class TestDestinations(unittest.TestCase):
    def setUp(self):
        self.rows = {
            0: {"job": "a", "text": "vamos al mar"},
            1: {"job": "a", "text": "vamos a casa"},
            2: {"job": "b", "text": "nos vemos"},
            3: {"job": "", "mention": "el lago", "lexical_support": True},
            4: {"job": "", "mention": "el mar", "lexical_support": True},
            5: {"job": "", "mention": "la costa", "lexical_support": True},
        }
        self.place = {
            "ids": [3, 5],
            "labels": {"3": "el lago", "4": "el mar", "5": "la costa"},
            "closing": {"2": "nos vemos"},
            "frame": "vamos a",
            "scale": [1.0] * 6,
            "baseline": {k: [0.0] * 75 for k in ["3", "4", "5"]},
        }
        cfg = {
            "cut": 0.5,
            "vocabulary": [["a", "b"], ["vamos"], ["a", "al"], ["mar", "casa"], [""]],
        }
        self.meta = {k: {"cfg": cfg} for k in audit.FRESH_KINDS}
        self.meta["place"] = self.place
        self.log = {}
        for k in audit.FRESH:
            swapped = k == "swap"
            scores = {
                "el lago": 0.0 if swapped else 1.0,
                "la costa": 1.0 if swapped else 0.0,
            }
            if k == "wide":
                scores["el mar"] = 0.5
            raw = "vamos a la costa" if swapped else "vamos al lago"
            self.log[k] = {
                "gate": 0.2,
                "cut": 0.5,
                "open": k == "ungated",
                "job": "a",
                "margin": 0.3,
                "name": "la costa" if swapped else "el lago",
                "scores": scores,
                "raw": "vamos a casa" if k == "words" else raw,
                "said": raw if k == "ungated" else "",
            }
        self.text = {k: v["said"] for k, v in self.log.items()}

    def check(self):
        audit.check_place(self.place, list(self.rows), self.rows)
        audit.check_fresh(self.log, self.text, self.meta)

    def test_unseen_destinations(self):
        self.check()

    def test_seen_contraction(self):
        self.place["ids"] = [3, 4]
        with self.assertRaises(ValueError):
            self.check()

    def test_incorrect_support(self):
        self.place["labels"]["3"] = "la montaña"
        with self.assertRaises(ValueError):
            self.check()

    def test_fake_swap(self):
        self.log["swap"] = self.log["local"]
        with self.assertRaises(ValueError):
            self.check()

    def test_missing_shuffle(self):
        self.log.pop("shuffle")
        with self.assertRaises(ValueError):
            self.check()

    def test_bypassed_gate(self):
        self.log["local"] = self.log["ungated"]
        self.text["local"] = self.text["ungated"]
        with self.assertRaises(ValueError):
            self.check()

    def test_foreign_text(self):
        self.log["mask"]["raw"] = "vamos al mar"
        with self.assertRaises(ValueError):
            self.check()


class TestReceipt(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.kind = "duration"
        names = ["uno", "dos", "", "uno", "dos", ""]
        tasks = ["a", "b", ""] * 2
        self.train = list(range(6))
        self.rows = {k: {"job": tasks[k], "text": names[k]} for k in self.train}
        self.centers = np.zeros((6, 32, 505), np.float16)
        self.record = Translator(
            self.centers,
            [1, 2, 3, 4, 5, 6],
            names,
            tasks,
            ["A"] * 3 + ["B"] * 3,
            self.kind,
        )
        cfg, weights = self.record.state()
        self.path = self.folder / "duration.safetensors"
        self.meta = {"cfg": cfg, "sha": write_arrays(self.path, weights)}

    def load(self):
        return audit.check_model(
            self.folder, self.kind, self.meta, self.train, self.rows, self.centers
        )

    def test_damaged_weights(self):
        self.path.write_bytes(b"")
        with self.assertRaises(ValueError):
            self.load()

    def test_bad_centers(self):
        self.centers[0, 1, 2] = 2
        with self.assertRaises(ValueError):
            self.load()

    def test_query_in_vocabulary(self):
        self.meta["cfg"]["vocabulary"][1].append("no-visto")
        with self.assertRaises(ValueError):
            self.load()

    def test_wrong_gate(self):
        model = self.load()
        trace = self.record.predict(self.centers[0], 2.5)
        audit.check_readout(trace, model)
        trace["open"] = not trace["open"]
        with self.assertRaises(ValueError):
            audit.check_readout(trace, model)

    def test_wrong_text(self):
        model = self.load()
        trace = self.record.predict(self.centers[0], 1.5)
        trace["words"] = "texto cambiado"
        with self.assertRaises(ValueError):
            audit.check_readout(trace, model)
