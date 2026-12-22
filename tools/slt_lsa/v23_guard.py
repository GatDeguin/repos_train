"""Fail-closed research decision from sealed, independently scored V23 panels."""

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v23 import ROUTES
from .v23_score import verified

# These are the original sealed evaluations. A new cohort needs a new contract.
MOTION = "3210e2ba309f244cbeb9af70ff0b135d48ae1219f588a75f028294565a161131"
TRANSFER = "43e09963eb34a307f69d6d43a1112c02b3faf558e2548443daab63f0ed0ed1a3"
FREE = "59d18ba74d62de8b7035664a058faf28afc7f98d04f2b1fe708fbb0b367bcd8e"
RECOUNT = "b45006165028f7368cc0c17773ac521cb4f7d41c7cd9f616fe8c6f18568f2cdc"


def decide(checks):
    for needed, action in (
        ("pair", "collect_continuous_pairs"),
        ("intent", "test_temporal_specificity"),
        ("local", "repeat_localization"),
        ("object", "cover_referent"),
        ("transfer", "repair_spanish_transfer"),
        ("beats_controls", "measure_false_content"),
        ("replication", "reserve_new_recording"),
    ):
        if checks[needed] is not True:
            return action
    return "independent_review"


def run(root, out):
    _, task, _, _ = verified(root, out)
    s = read(out / "summary.json", MOTION)
    x = read(out / "link.json", TRANSFER)
    folder = root / "open23"
    z = read(folder / "sealed.json", FREE)
    audit = read(folder / "audit.json", RECOUNT)
    t = read(
        folder / "summary.json",
        "436dbb07ee8acb2915bbc553fc2273a17749ed345bd5d1ea92fdb6a7a101c288",
    )
    u = read(
        folder / "reserve_summary.json",
        "38445e6c8220e364d0f01dfa73bb4686bcee0157daed305c226020b0f3a65425",
    )
    a, b = x["parent"]
    seal = read(out / "spanish_seal.json", b)
    read(out / "spanish.json", seal["spanish"])
    h = read(folder / "blind.json", z["historical"])
    read(folder / "reserve.json", z["reserve_predictions"])
    read(root / "fresh23/reserve.json", z["reserve_plan"])
    for k, stamp in h["outputs"].items():
        read(folder / (k + ".json"), stamp)
    for k, stamp in [*h["models"].items(), ("full", z["reserve_model"])]:
        f = folder / "models" / k
        r = read(f / "blind.json", stamp)["receipt"]
        if (
            digest(f / "state.npz") != r["weights"]
            or digest(f / "config.json") != r["config"]
        ):
            raise ValueError("decoder mismatch")
    if (
        a != MOTION
        or t["sealed"] != FREE
        or u["sealed"] != FREE
        or s["seal"] != digest(out / "seal.json")
        or seal["reader"] != s["seal"]
        or z["historical"] != seal["decoder"]
        or s["pair_admitted"] != x["continuous_pair"]
    ):
        raise ValueError("experiment mismatch")
    panel = audit["screened"]
    real = panel["real"]
    checks = {
        "pair": s["pair_admitted"],
        "intent": all(s["stats"][r]["superior"] for r in ROUTES),
        "local": all(
            s["locations"][str(i)]["admissible"]
            for i in task["pair"] + [task["paraphrase"]]
        ),
        "object": all(
            x["scores"][r]["real"]["pairs"]["primary"]["subject"] == 1 for r in ROUTES
        ),
        "transfer": x["passes_spanish_numerical"] and x["supported"],
        "beats_controls": real["silent"] == 0
        and real["wer"] < panel["duration"]["wer"]
        and all(
            real["content"] > panel[k]["content"]
            for k in ("duration", "shuffle", "blank", "static", "reverse")
        ),
        "replication": x["independent_confirmation"],
    }
    decision = {
        "v": 23,
        "checks": checks,
        "next": decide(checks),
        "failed": [k for k, v in checks.items() if not v],
        "full_refit": False,
        "reserve_diagnostic_fit": True,
        "public_translation": False,
        "validation_with_people": False,
        "release": False,
        "splits": ["train"],
        "seals": {
            "visual": MOTION,
            "transfer": TRANSFER,
            "decoder": FREE,
            "recount": RECOUNT,
        },
        "require": [
            "single_visible_signer",
            "no_internal_edit",
            "same_referent_both_intents",
            "covered_vocabulary",
            "natural_repeat",
            "held_out_recording",
        ],
    }
    print(decision["next"], decision["failed"])
    return save(out / "decision.json", decision)
