"""Front door to the SLT-LSA pipeline. Invoke from the repository root."""

import os
import runpy
import sys

COMMANDS = (
    "corpus",
    "transfer",
    "prepare",
    "encode",
    "heldout",
    "train",
    "trajectory",
    "reserve",
    "pixels",
    "paircheck",
    "recheck",
    "series",
    "expand",
    "enrich",
    "language",
    "grounded",
    "assessment",
    "evidence",
    "temporal_panel",
    "temporal",
    "erase",
    "localization",
    "substitute",
    "check_localization",
    "unit_data",
    "unit_panel",
    "unit_train",
    "unit_assessment",
    "unit_audit",
    "unit_ablation",
    "v6_data",
    "v6_base",
    "v6_gnm",
    "v6_train",
    "v6_predict",
    "v6_pixels",
    "v6_score",
    "v6_replay",
    "v6_marks",
    "v7_panel",
    "v7_train",
    "v7_predict",
    "v7_score",
    "v7_diagnostic",
    "v8_data",
    "v8_cache",
    "v8_ssl",
    "v8_labels",
    "v8_teacher",
    "v8_train",
    "v8_reserve",
    "v8_predict",
    "v8_score",
    "v8_probe",
    "v8_assignment",
    "v8_localization",
    "v8_fit",
    "v8_controls",
    "evaluate",
    "benchmark",
    "probe",
    "contrast",
    "camera",
    "replay",
)
if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("python tools/slt_lsa_cli.py {" + ", ".join(COMMANDS) + "} --help")
        sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ["--help", "-h"] else 2)
    runpy.run_module("slt_lsa." + sys.argv.pop(1), run_name="__main__")
