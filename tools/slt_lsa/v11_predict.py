"""Freeze V11 and seal the complete visual task before the assisted experiment."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from .transfer import digest
from .v6_inputs import check_groups
from .v6_score import load
from .v8_contrast import _parser
from .v9_data import save
from .v10_loop import aligned
from .v10_predict import PANELS, panels, verify_media
from .v11 import Realizers, Translator
from .v11_realizer import PROTOCOL
from .v11_roles import MODES, encode
from .v11_text_score import CATALOG, read_sealed
from .v11_vision import Vision

VIDEO = (
    "real",
    "global",
    "availability",
    "prior",
    "permuted",
    "blank",
    "static",
    "reverse",
    "shuffle",
    "no_hands",
    "no_face",
)
SURFACE = "46a638b3da0dc4e760894b6a1ede277efeeae42b29634002d379d17561d27487"


def groups(a):
    if digest(a.csv) != CATALOG:
        raise ValueError("unrecognized catalog")
    cohorts = panels(SimpleNamespace(run9=a.run9, out=a.r10))
    train = load(a.training)
    dev = [r for k, v in cohorts.items() if k.endswith("dev") for r in v]
    test = [r for k, v in cohorts.items() if not k.endswith("dev") for r in v]
    check_groups([train, dev, test], prior=True)
    if len({d["key"] for d in dev + test}) != 493:
        raise ValueError("overlapping panels")
    return cohorts


def freeze(a):
    root = a.out
    fit = Vision(root / "vision")
    lang = Realizers(root)
    packet, h = read_sealed(root)
    metric = load(root / "text_summary.json")
    if (
        digest(a.training) != fit.config["training"]
        or packet["checkpoints"] != lang.cards
        or metric["hashes"]["surface"] != SURFACE
        or metric["hashes"]["protocol"] != digest(PROTOCOL)
        or metric["hashes"]["holdout"] != h
        or not metric["passed"]
    ):
        raise ValueError("language gate or provenance failed")
    save(
        root / "frozen.json",
        {
            "protocol": digest(PROTOCOL),
            "panels": PANELS,
            "modes": list(VIDEO),
            "text_result": digest(root / "text_summary.json"),
            "checkpoints": lang.cards,
            "vision": digest(root / "vision/model.json"),
            "holdout": h,
            "prior": digest(a.r10 / "summary.json"),
            "training": digest(a.training),
            "surface": SURFACE,
            "tie": 1e-9,
            "release": False,
        },
    )
    save(
        root / "model.json",
        {"version": 11, "release": False, "freeze": digest(root / "frozen.json")},
    )


def video_batch(net, xs, paired):
    events = {k: net.events(xs, k) for k in VIDEO}
    modes = {k: net.language.generate(e) for k, e in events.items()}
    modes["bag"] = net.language.generate(events["real"], "bag")
    if paired:
        modes["swap"] = [modes["real"][j ^ 1] for j in range(len(xs))]
    return {"modes": modes, "events": events}


def replay(net, xs, q):
    # Recheck all detector outputs and the primary Spanish strings in new batches.
    for start in range(0, len(xs), 17):
        indices = list(range(len(xs)))[::-1][start : start + 17]
        sample = [xs[j] for j in indices]
        for k in VIDEO:
            e = net.events(sample, k)
            if e != [q["events"][k][j] for j in indices]:
                raise ValueError("detector replay drift " + k)
            if k == "real":
                for m in ("real", "bag"):
                    out = net.language.generate([v[::-1] for v in e], m)
                    if out != [q["modes"][m][j] for j in indices]:
                        raise ValueError("language replay drift " + m)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = a.out
    cohort = groups(a)
    freeze(a)
    net = Translator(root)
    frozen = digest(root / "frozen.json")
    raw = root / "visual"
    raw.mkdir(exist_ok=True)
    seals = {}
    for panel, audit in cohort.items():
        path = raw / (panel + ".json")
        keys = [r["key"] for r in audit]
        xs = verify_media(a.data, audit)
        if a.replay:
            if digest(path) != load(raw / "seals.json")[panel]:
                raise ValueError("visual packet changed")
            q = load(path)
            if q["keys"] != keys or q["freeze"] != frozen:
                raise ValueError("wrong observations")
            replay(net, xs, q)
        else:
            q = video_batch(net, xs, panel != "novel")
            q.update(
                {
                    "keys": keys,
                    "freeze": frozen,
                    "support": [float(x[:, 421:463].astype("f").mean()) for x in xs],
                    "samples": list(map(len, xs)),
                }
            )
            save(path, q)
        seals[panel] = digest(path)
        print(
            "replay" if a.replay else "visual", panel, len(xs), seals[panel], flush=True
        )
    save(raw / "seals.json", seals)
    # Only now extract reference events. They are never given to the visual path.
    locked = {}
    for panel, audit in cohort.items():
        path = raw / (panel + ".json")
        if digest(path) != seals[panel]:
            raise ValueError("visual packet changed before assisted run")
        q = load(path)
        rows = aligned(a.csv, audit, "dev" if panel.endswith("dev") else "test")
        events = [
            encode(doc)
            for doc in _parser().pipe((r["text"] for r in rows), batch_size=64)
        ]
        if a.replay:
            target = root / (panel + ".json")
            if digest(target) != load(root / "seals.json")[panel]:
                raise ValueError("assisted output changed")
            expected = load(target)
            if expected["reference_events"] != events or any(
                q[k] != expected[k] for k in q
            ):
                raise ValueError("crossed paths")
            for k in MODES:
                result = net.language.generate([e[::-1] for e in events[::-1]], k)
                if result[::-1] != expected["assisted"][k]:
                    raise ValueError("assisted replay failed " + k)
        else:
            q["assisted"] = {k: net.language.generate(events, k) for k in MODES}
            q["reference_events"] = events
            target = root / (panel + ".json")
            save(target, q)
        locked[panel] = digest(target)
        print("complete", panel, locked[panel], flush=True)
    save(root / "seals.json", locked)


def main():
    p = argparse.ArgumentParser()
    for name in ("csv", "training", "run9", "r10", "data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
