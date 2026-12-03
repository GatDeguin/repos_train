"""Check T52's six pinned T51 identities without opening captions or poses."""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    root = Path(__file__).resolve().parents[2]
    source = root / "t52/repo_files/tools/t52_source_contrast.py"
    constants = {}
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = value
    paths = {
        "PRIOR_SOURCE_SHA": "t51/repo_files/tools/t51_direct_translation.py",
        "PRIOR_FEATURES_SHA": "t51/repo_files/tools/t51_features.py",
        "BASE_SOURCE_SHA": "t51/repo_files/tools/t50_fit_probe.py",
        "PRIOR_SELECTION_SHA": "t51/recovery/artifact/selection.json",
        "PRIOR_SCHEDULE_SHA": "t51/recovery/artifact/schedules.json",
        "PRIOR_TOKENIZER_SHA": "t51/recovery/artifact/text.model",
    }
    matches = {}
    for key, relative in paths.items():
        digest = sha((root / relative).read_bytes())
        assert digest == constants[key], key
        matches[key] = {"sha256": digest, "matched": True, "path": relative}
    report = {"status": "PASS", "prior_provenance": matches,
              "T52_source_sha256": sha(source.read_bytes()),
              "no_caption_or_pose_file_read": True}
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    output = Path(__file__).with_name("prior_identity.json")
    output.write_bytes(payload)
    print(json.dumps({"status": "PASS", "prior_identities": len(matches),
                      "source_sha256": report["T52_source_sha256"],
                      "report_sha256": sha(payload)}))


if __name__ == "__main__":
    main()
