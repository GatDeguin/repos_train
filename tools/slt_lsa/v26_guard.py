"""Refuse promotion unless the locked experiment and all its checks agree."""

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v26_data import RESEARCH, inputs, verify
from .v26_pairs import PROTOCOL, SEAL

PAIRS = "3f64ad6a14a55c575b66e0d27f2d1b51337f7bc5d6b6b5e4f7396a649f3232f6"
VIEW = "d54953b5a387e95d8fd205c86dcb8a3a3a980a0fbecc099536934d93d7edb67f"
METRIC = "c1be9e32e3ac7d804ff4712efbff7b787a3021303e3835a6bc1c3090ed2a9beb"
DIAG = "649d010a219929ac088c207ffd3238ff8c8babd5dd7835b115b74ea8ca8e1a20"


def criteria(stats, details):
    main = stats["free"]["summary"]["both"]
    strongest = max(
        stats[q]["summary"]["both"]["exact"]
        for q in ["static", "middle", "shuffled", "duration", "unordered"]
    )
    return {
        "exact": main["exact"] >= 6,
        "pairs": all(main["pairs"][q]["exact"] >= 3 for q in ["size", "object"]),
        "advantage": main["exact"] >= strongest + 2,
        "selective": len(
            {
                k[0]
                for k, z in details["selective"].items()
                if all(z[tag]["selective"] for tag in ("fixed", "native"))
            }
        )
        >= 2,
        "negative": all(
            v["free"] == 0
            for rows in details["negative"].values()
            for v in rows.values()
        ),
    }


def guard(root, out):
    t, _, _ = inputs(root)
    verify(digest(RESEARCH / "SLT_V26_PAIR_CHECK.md") == PROTOCOL)
    s = read(out / "seal.json", SEAL)
    l = read(out / "lock.json", s["lock"])
    verify(not l["release"] and not s["release"])
    for name, h in s["records"].items():
        read(out / (name + ".json"), h)
    read(out / "view.json", VIEW)
    for k in ["motion", "duration", "mask", "unordered"]:
        verify(digest(out / (k + ".safetensors")) == l[k])
    for f, d in l["folds"].items():
        folder = out / ("fold" + f)
        verify(
            sorted(k for k, v in t["grid"].items() if v["fold"] == int(f)) == d["held"]
        )
        verify(not set(d["held"]) & set(d["train"]) and len(d["train"]) == 6)
        verify(
            digest(folder / "spanish/state.npz") == d["free_model"]
            and digest(folder / "spanish/config.json") == d["free_config"]
        )
        for kind, m in d["readers"].items():
            verify(digest(folder / (kind + ".safetensors")) == m["weights"])
    b = read(out / "pairs/seal.json", PAIRS)
    verify(not b["release"] and b["parent"] == SEAL)
    files = {k: read(out / "pairs" / (k + ".json"), v) for k, v in b["files"].items()}
    for pair, d in files["outputs"].items():
        verify(
            set(d["training"]) == set(t["grid"]) - set(d["outputs"])
            and len(d["training"]) == 7
        )
        verify(digest(out / "pairs" / (pair + ".safetensors")) == d["weights"])
    metrics = read(root / "base26/results.json", METRIC)["models"]
    diag = read(root / "base26/diagnostics.json", DIAG)
    checks = criteria(metrics, diag)
    verify(
        checks == diag["checks"] and not all(checks.values()) and not diag["release"]
    )
    print(
        save(
            out / "decision.json",
            {
                "checks": checks,
                "release": False,
                "human_validation": False,
                "subtitle": None,
                "paired": PAIRS,
                "main": SEAL,
                "score": METRIC,
                "details": DIAG,
                "independent_after_fit": False,
                "next": "hold_out_a_recording_with_counterbalanced_sizes_and_reject_off_topic",
            },
        )
    )
