"""Exercise actual freeze guard without importing the unavailable local torch."""
import ast
import hashlib
import json
import pathlib
import tempfile
import unittest

SOURCE=pathlib.Path(__file__).resolve().parents[1]/"tools/t52_source_contrast.py"


class FreezeContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.out=pathlib.Path(self.temp.name)
        names={"sha","read","require_all_frozen"}
        tree=ast.parse(SOURCE.read_text())
        selected=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
        self.ns=dict(hashlib=hashlib,json=json,pathlib=pathlib,OUT=self.out,
                     SEEDS=(511203,511204),ARMS=("ce","contrast"),MODES=("relation","raw","nuisance"))
        exec(compile(selected,str(SOURCE),"exec"),self.ns)
        self.names={f"{s}_{a}_{m}" for s in self.ns["SEEDS"] for a in self.ns["ARMS"] for m in self.ns["MODES"]}
        (self.out/"protocol.json").write_bytes(b"{}")
        self.hist={}
        for n in self.names:
            binary=n.encode();(self.out/(n+".safetensors")).write_bytes(binary)
            self.hist[n]={"sha256":hashlib.sha256(binary).hexdigest()}
        self.frozen={"models":self.hist,"cal_free_generation_opened":False,
                     "protocol_sha256":hashlib.sha256(b"{}").hexdigest()}
        self.write()

    def write(self):
        (self.out/"frozen.json").write_text(json.dumps(self.frozen))

    def test_all12_exactly_required_before_opening(self):
        self.ns["require_all_frozen"]({n:object() for n in self.names},self.hist)
        missing=self.names.copy();missing.pop()
        with self.assertRaises(AssertionError):
            self.ns["require_all_frozen"]({n:object() for n in missing},self.hist)

    def test_changed_checkpoint_or_open_receipt_rejected(self):
        self.frozen["cal_free_generation_opened"]=True;self.write()
        with self.assertRaises(AssertionError):self.ns["require_all_frozen"](dict.fromkeys(self.names),self.hist)
        self.frozen["cal_free_generation_opened"]=False;self.write()
        (self.out/(next(iter(self.names))+".safetensors")).write_bytes(b"changed")
        with self.assertRaises(AssertionError):self.ns["require_all_frozen"](dict.fromkeys(self.names),self.hist)

    def test_main_evaluation_occurs_after_the_guard(self):
        tree=ast.parse(SOURCE.read_text()); main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
        calls=[n for n in ast.walk(main) if isinstance(n,ast.Call)]
        guard=next(n.lineno for n in calls if isinstance(n.func,ast.Name) and n.func.id=="require_all_frozen")
        evaluators=[n.lineno for n in calls if isinstance(n.func,ast.Name) and n.func.id in ("paired_cal","baseline_greedy","generation_metrics")]
        self.assertTrue(evaluators);self.assertTrue(all(n>guard for n in evaluators))
        self.assertFalse(any(isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=="prior" and n.func.attr=="main" for n in calls))


if __name__=="__main__":unittest.main()
