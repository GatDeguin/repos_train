"""Check every result against the independently scored, locked private run."""

from . import v25_objects as obj
from . import v25_sequence as seq
from . import v25_train as train
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v25 import ASSESS, SCORE, TRAINED

C = "cbc9c3f743684c9c8468eadb5052541f00a1496d4c93c24abf77d5dd3f4d9e64"
AUDIT = {
    "v25": "52eac400931e09416a3ddeb7a41649e40d1b5b63a344a7094598302031032cc2",
    "sequence": "920344fcd75eeb223989a42252eb03d0ca952b031e8caa4d1361c66cd4ba79e3",
    "postcheck": "b5cb6d06dc4c1bc2418b38d7a8446c8f3cdbef2495ee10b81d2712bf41f36cfa",
    "slots": "73614f41ff92699b44718762962771f672c9c195c56c53faa47541d52afca360",
    "margins": "65e1de9272eeb967cab15cb14318654e932f0d0342e28922f2a49547010df13a",
    "panel": "180d5d8945cf06ecce458936510e30f1082153c55e9bd7ebfffbbc3806c8593a",
}


def require(ok):
    if not ok:
        raise ValueError("inconsistent evidence")


def guard(root, out):
    train.intake(root)
    require(
        digest(root / "base25/evalrun.py") == ASSESS
        and digest(root / "base25/score.py") == SCORE
    )
    a = {k: read(root / "base25" / (k + ".json"), v) for k, v in AUDIT.items()}
    receipt = read(out / "seal.json", seq.PARENT)
    lock = read(out / "lock.json", receipt["lock"])
    require(
        not lock["release"]
        and not receipt["release"]
        and lock["trained"] == TRAINED
        and digest(out / "local.safetensors") == lock["weights"]
    )
    t = read(out / "train.json", TRAINED)
    read(out / "oof.json", t["oof"])
    for k, p in [("weights", "state.npz"), ("config", "config.json")]:
        require(digest(out / "spanish" / p) == t[k])
    for g, h in t["dev"].items():
        require(digest(out / f"g{g}.safetensors") == h)
    for k, h in receipt["records"].items():
        read(out / (k + ".json"), h)
    read(root / "lab25/align.json", seq.LABELS)
    for folder, h, doc in [
        ("b", obj.B, "SLT_V25_FOLLOWUP.md"),
        ("c", C, "SLT_V25_OBJECTS.md"),
    ]:
        d = out / folder
        seal = read(d / "seal.json", h)
        fit = read(d / "fit.json", seal["fit"])
        require(
            not fit["release"]
            and not seal["release"]
            and digest(train.DOC.with_name(doc)) == fit["contract"]
        )
        if folder == "c":
            require(digest(d / "detector.safetensors") == fit["weights"])
        for name, pin in seal["files"].items():
            read(d / (name + ".json"), pin)
    r = a["v25"]["full"]["free"]
    require(not a["v25"]["decision"]["continue_free"] and r["both"]["frame"] == 0)
    for k in ("b", "c"):
        data = a["sequence"][k]
        require(
            data["real"]["both"]["frame"] == 0
            and data["real"]["both"]["bound"] <= data["duration"]["both"]["bound"]
        )
    state = {
        "release": False,
        "human_validation": False,
        "subtitle": None,
        "independent": False,
        "next": "seek_new_recording_fixed_referent_and_equal_duration",
        "primary": seq.PARENT,
        "sequence": obj.B,
        "objects": C,
        "audit": AUDIT,
        "decision": a["v25"]["decision"],
        "free": r["both"],
        "alarms": r["archive"]["any_false_controls"],
    }
    print(save(out / "decision.json", state))
