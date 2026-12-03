"""Independent local checks for T51 inputs/features before a real run.

No Torch, training, corpus download, CAL text, or test data is used. The receipt
files are previously recovered public evidence. Synthetic feature tests do not
measure recognition or translation performance.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

EXPECTED = {
    "fit": ("t41/fit_acquisition.json", 4150,
            "1590c744cc90a3b880e13035ca58b76df5a4771cc708396fb4792bf9d07c75bd"),
    "cal": ("t42_frozen/cal_acquisition.json", 144,
            "e3c9972cb44bfd9302b6c45484a5b261a6842f185e2d1c7fd231e465d3fc3e24"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def audit(repo_files, recovered_inputs):
    checks, records, reports = 0, {}, {}
    for bank, (relative, count, digest) in EXPECTED.items():
        data = (recovered_inputs/relative).read_bytes()
        assert sha(data) == digest, "unexpected recovered receipt hash"
        rows = json.loads(data)
        assert len(rows) == count == len({row["id"] for row in rows})
        assert all(row["status"] == "admitted" and row["split"] == "train" and
                   row["sha256"] == row["expected_sha256"] for row in rows)
        records[bank] = rows
        reports[bank] = {
            "clips": len(rows), "recordings": len({row["episode"] for row in rows}),
            "receipt_sha256": digest,
            "ids_sorted_sha256": sha(json.dumps(sorted(row["id"] for row in rows), separators=(",", ":")).encode()),
            "native_frame_min": min(row["frames"] for row in rows),
            "native_frame_max": max(row["frames"] for row in rows),
            "native_frames_under48": sum(row["frames"] < 48 for row in rows),
        }
        checks += 3
    assert not ({row["id"] for row in records["fit"]} & {row["id"] for row in records["cal"]})
    assert not ({row["episode"] for row in records["fit"]} & {row["episode"] for row in records["cal"]})
    checks += 2

    path = repo_files/"tools/t51_features.py"
    spec = importlib.util.spec_from_file_location("t51_audit_features", path)
    f = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f)
    assert f.FD == 873 and f.STEPS == 48 and f.K == 104 and len(f.EDGES) == 82
    checks += 1
    rng = np.random.default_rng(51)
    feature_checks = 0
    for n in (1, 2, 3, 17, 31, 47, 48, 49, 72, 129):
        x = rng.normal(size=(n, 104, 2)).astype(np.float32)
        m = rng.random((n, 104)) > .3
        q, receipt = f.sampled_arrays(x, m, 25., n/25.)
        hidden = x.copy()
        hidden[~m] = rng.uniform(-1000, 1000, size=hidden[~m].shape)
        q2, _ = f.sampled_arrays(hidden, m, 25., n/25.)
        for mode in f.MODES:
            z, z2 = f.features(q, mode), f.features(q2, mode)
            assert np.array_equal(z, z2), "masked coordinates leak into features"
            bad = np.r_[True, np.diff(q[2]) == 0]
            assert np.all(z[bad, 3*104:6*104] == 0), "invalid velocity interval"
            observed = q[1]
            dm = np.zeros_like(observed)
            dm[1:] = observed[1:] & observed[:-1] & (np.diff(q[2]) > 0)[:, None]
            assert np.array_equal(z[:, 5*104:6*104], dm), "derivative mask mismatch"
            assert z.shape == (48, 873) and np.isfinite(z).all()
            feature_checks += 4
    checks += feature_checks
    # Lengths in this check are a synthetic fixture, not private target lengths.
    lengths = [2+(i*37)%177 for i in range(4150)]
    for seed in (511203, 511204):
        agenda = f.bucket_schedule(lengths, seed, 12, 32)
        assert agenda == f.bucket_schedule(lengths, seed, 12, 32)
        assert len(agenda) == 12 and all(len(epoch) == 130 for epoch in agenda)
        assert all(sorted(i for group in epoch for i in group) == list(range(4150)) for epoch in agenda)
        assert all(1 <= len(group) <= 32 and [lengths[i] for i in group] == sorted(lengths[i] for i in group)
                   for epoch in agenda for group in epoch)
        checks += 4
    return {
        "status": "PASS", "scope": "prelaunch input and synthetic feature contracts only",
        "checks": checks, "feature_checks": feature_checks,
        "cohorts": reports, "disjoint_clip_ids": True, "disjoint_recordings": True,
        "feature_source_sha256": sha(path.read_bytes()),
        "synthetic_native_frame_cases": 10, "synthetic_schedule_updates_per_model": 1560,
        "new_corpus_data_acquired": False, "translation_metrics_measured": False,
        "limits": ["This does not validate T51 main or workflow; those require separate source review.",
                   "No PyTorch inference or optimization was run locally.",
                   "CAL is historical and reused, not an untouched bank.",
                   "Recording separation does not certify signer separation."]}


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-files", type=Path, default=root/"t51/repo_files")
    parser.add_argument("--recovered-inputs", type=Path, default=root/"t50/cohort_audit/input")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("prelaunch_contracts.json"))
    args = parser.parse_args()
    report = audit(args.repo_files, args.recovered_inputs)
    payload = (json.dumps(report, indent=2, sort_keys=True)+"\n").encode()
    args.output.write_bytes(payload)
    print(json.dumps({"status": report["status"], "checks": report["checks"],
                      "output": str(args.output), "sha256": sha(payload),
                      "new_corpus_data_acquired": False, "translation_metrics_measured": False}))


if __name__ == "__main__":
    main()
