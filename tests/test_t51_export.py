"""Exercise the actual export/exception functions without importing torch locally.

The envelope is a recording stub here: actual cryptography is independently
tested. These contracts check failure recovery, archive boundaries and log privacy.
"""
import ast
import contextlib
import hashlib
import io
import json
import os
import pathlib
import tempfile
import types
import unittest
import zipfile


SOURCE=pathlib.Path(__file__).resolve().parents[1]/"tools/t51_direct_translation.py"


class ExportContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.cwd=os.getcwd();os.chdir(self.temp.name);self.addCleanup(os.chdir,self.cwd)
        pathlib.Path("requests").mkdir();pathlib.Path("requests/t50_recipient_public.pem").write_bytes(b"fixture public")
        self.out=pathlib.Path("audit_t51");self.out.mkdir()
        cache=pathlib.Path("_t51_private_cache");cache.mkdir();(cache/"coordinates.npz").write_bytes(b"NEVER_EXPORT_CACHE")
        self.archives=[];self.calls=0
        def pack(binary,pub):
            self.calls+=1;self.archives.append(binary)
            return {"plaintext_sha256":hashlib.sha256(binary).hexdigest(),"plaintext_bytes":len(binary)},["ciphertext fixture"]
        env=types.SimpleNamespace(pack=pack,emit_envelope=lambda meta,chunks:None)
        names={"sha","dump","emit","failure_record","export_private","entrypoint"}
        parsed=ast.parse(SOURCE.read_text(encoding="utf-8"))
        selected=ast.Module(body=[n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
        self.ns=dict(hashlib=hashlib,json=json,io=io,pathlib=pathlib,zipfile=zipfile,OUT=self.out,envelope=env)
        exec(compile(selected,str(SOURCE),"exec"),self.ns)

    def run_entry(self,main):
        self.ns["main"]=main;stdout=io.StringIO()
        with contextlib.redirect_stdout(stdout):code=self.ns["entrypoint"]()
        return code,stdout.getvalue()

    def test_partial_failure_preserves_written_evidence_without_plaintext_log(self):
        secret="PRIVATE_SYNTHETIC_REFERENCE_51"
        def fail():
            (self.out/"partial.safetensors").write_bytes(b"written checkpoint fixture")
            self.ns["dump"]("private_predictions.json",{"ref":secret})
            raise RuntimeError(secret)
        code,log=self.run_entry(fail)
        self.assertEqual(code,1);self.assertEqual(self.calls,1)
        self.assertNotIn(secret,log);self.assertNotIn("T51_COMPLETE",log)
        self.assertIn("T51_FAILURE",log);self.assertIn("partial_failure",log)
        with zipfile.ZipFile(io.BytesIO(self.archives[0])) as z:
            self.assertIn("partial.safetensors",z.namelist());self.assertNotIn("coordinates.npz",z.namelist())
            manifest=json.loads(z.read("SHA256SUMS.json"))
            for name,digest in manifest.items():self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),digest)
            self.assertEqual(json.loads(z.read("export_status.json"))["status"],"partial_failure")

    def test_success_is_announced_only_after_single_export(self):
        code,log=self.run_entry(lambda:{"models":6,"test_opened":False})
        self.assertEqual(code,0);self.assertEqual(self.calls,1)
        self.assertLess(log.index("T51_TRANSFER"),log.index("T51_COMPLETE"))
        self.assertNotIn("T51_FAILURE",log)

    def test_export_failure_never_retries_or_falls_back_to_plaintext(self):
        secret="PRIVATE_EXPORT_ERROR_FIXTURE"
        def broken(binary,pub):
            self.calls+=1
            raise ValueError(secret)
        self.ns["envelope"].pack=broken
        code,log=self.run_entry(lambda:{"models":6})
        self.assertEqual(code,1);self.assertEqual(self.calls,1)
        self.assertNotIn(secret,log);self.assertNotIn("T51_COMPLETE",log)
        self.assertIn("complete_export",log)


if __name__=="__main__":unittest.main()
