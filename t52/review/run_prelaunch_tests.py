"""Run T52's real local contracts against the unchanged T51 dependency overlay."""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    root = Path(__file__).resolve().parents[2]
    paths = [root / "t52/repo_files/tools", root / "t51/repo_files/tools"]
    sys.path[:0] = list(map(str, paths))
    suite = unittest.defaultTestLoader.discover(str(root / "t52/repo_files/tests"), "test_t52*.py")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    log = stream.getvalue().encode()
    out = Path(__file__).parent
    (out / "local_contracts.log").write_bytes(log)
    report = {"successful": result.wasSuccessful(), "tests_run": result.testsRun,
              "failures": len(result.failures), "errors": len(result.errors),
              "skipped": len(result.skipped), "scope": "synthetic software contracts only",
              "python_version": sys.version, "torch_executed": False,
              "dependency_overlay": "unchanged T51 tools used for the T52 delta directory",
              "log_sha256": sha(log),
              "source_hashes": {str(p.relative_to(root)): sha(p.read_bytes())
                                for p in sorted((root / "t52/repo_files").rglob("*.py"))}}
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    (out / "local_contracts.json").write_bytes(payload)
    print(json.dumps({"successful": result.wasSuccessful(), "tests_run": result.testsRun,
                      "output": str(out / "local_contracts.json"), "sha256": sha(payload)}))
    return int(not result.wasSuccessful())


if __name__ == "__main__":
    raise SystemExit(main())
