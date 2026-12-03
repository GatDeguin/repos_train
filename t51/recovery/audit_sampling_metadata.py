"""Audit T51 temporal sampling from pinned acquisition metadata, no pose arrays.

These are exposure/retention measurements, not semantic or model scores. Fixed48
and native16 parent receipts predate T51. No test/development data is loaded.
"""
import argparse
import hashlib
import json
import pathlib
import numpy as np


PINS = {
    "FIT": "1590c744cc90a3b880e13035ca58b76df5a4771cc708396fb4792bf9d07c75bd",
    "CAL": "e3c9972cb44bfd9302b6c45484a5b261a6842f185e2d1c7fd231e465d3fc3e24",
}


def quantiles(values):
    return dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"),
                    np.quantile(values, (0, .05, .25, .5, .75, .95, 1)).tolist()))


def audit(path, split):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PINS[split]
    rows = json.loads(raw)
    assert all(r["status"] == "admitted" for r in rows)
    checks = 0
    calculated = []
    for r in rows:
        n, fps = r["frames"], r["fps"]
        assert n > 1 and fps > 0
        ix = np.rint(np.linspace(0, n - 1, 48)).astype(int)
        unique = np.unique(ix)
        t = unique / fps
        effective_hz = (len(unique) - 1) / (t[-1] - t[0])
        expected = r["views"]["fixed48"]
        assert expected["sampled_frames"] == 48
        assert expected["distinct_sampled_frames"] == len(unique)
        assert np.isclose(expected["effective_hz"], effective_hz, rtol=0, atol=1e-10)
        assert np.isclose(expected["native_frames_retained_fraction"], len(unique) / n, rtol=0, atol=1e-10)
        assert expected["duplicate_samples"] == 48 - len(unique)
        calculated.append({"duration_span": (n - 1) / fps, "hz": effective_hz,
                           "fraction": len(unique) / n, "max_gap": float(np.diff(t).max()),
                           "native": n, "retained": len(unique),
                           "physical16_frames": r["views"]["physical16"]["sampled_frames"]})
        checks += 6
    hz = np.array([r["hz"] for r in calculated])
    return {
        "source_receipts_sha256": PINS[split], "clips": len(rows),
        "recordings": len({r["episode"] for r in rows}), "metadata_checks": checks,
        "native_frames": sum(r["native"] for r in calculated),
        "fixed48_slots": len(rows) * 48,
        "fixed48_distinct_frames": sum(r["retained"] for r in calculated),
        "clips_with_repeated_slots": sum(r["retained"] < 48 for r in calculated),
        "effective_unique_hz": quantiles(hz),
        "duration_span_seconds": quantiles([r["duration_span"] for r in calculated]),
        "native_fraction_retained_per_clip": quantiles([r["fraction"] for r in calculated]),
        "maximum_within_clip_gap_seconds": quantiles([r["max_gap"] for r in calculated]),
        "clips_below_5_unique_hz": int((hz < 5).sum()),
        "clips_below_10_unique_hz": int((hz < 10).sum()),
        "parent_physical16_total_slots": sum(r["physical16_frames"] for r in calculated),
        "parent_physical16_to_fixed48_slot_ratio": sum(r["physical16_frames"] for r in calculated) / (48 * len(rows)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", type=pathlib.Path, required=True)
    ap.add_argument("--cal", type=pathlib.Path, required=True)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    args = ap.parse_args()
    result = {
        "schema": 1, "stage": "T51 sampling diagnostic before results",
        "FIT": audit(args.fit, "FIT"), "CAL": audit(args.cal, "CAL"),
        "interpretation": "Fixed48 changes physical sampling rate with clip duration. Lost frames are measurable; semantic damage is not measured here.",
        "effective_hz_definition": "(number of distinct sampled native frames - 1) / native timestamp span; repeated slots add no observations",
        "next_hypothesis": "Test a learned encoder at fixed physical cadence with explicit valid-time masks, preserving the native temporal evidence before downsampling; no claim of gain until controlled training and evaluation.",
        "poses_loaded": False, "targets_loaded": False, "test_loaded": False,
        "production_changed": False, "model_selected": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      "checks": result["FIT"]["metadata_checks"] + result["CAL"]["metadata_checks"]}))


if __name__ == "__main__":
    main()
