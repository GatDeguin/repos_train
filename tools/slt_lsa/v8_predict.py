"""Free decoding and visual interventions. Seal outputs before any semantic scoring."""

import argparse
from pathlib import Path

import torch

from .corpus import catalog, key, sha
from .train import write
from .transfer import digest
from .v6 import SEEDS
from .v6 import Translator as Legacy
from .v6_score import load
from .v7 import Translator as V7
from .v7_predict import MODES, PANELS, equal, generate, load_inputs, transform
from .v8 import ARMS, CUTS, Translator
from .v8_reserve import RESERVE_SHA

PANELS8 = (*PANELS, "unseen")
REFS = ("B", "P", "T")
MODELS = (*REFS, *ARMS)


def select(a, panel):
    media = (
        a.unseen
        if panel == "unseen"
        else a.extra
        if panel.startswith("fresh")
        else a.root
    )
    by_key = {key(r): r for r in catalog(a.csv).values()}
    audit = load(
        a.unseen / "reserve.json"
        if panel == "unseen"
        else a.seven / panel / "audit.json"
    )
    rows = [by_key[r["key"]] for r in audit]
    if any(r["split"] == "train" for r in rows):
        raise ValueError("evaluation partition")
    if panel == "unseen" and sha("".join(map(key, rows)).encode()) != RESERVE_SHA:
        raise ValueError("reserve drift")
    items, seen = load_inputs(rows, media, panel, a.original)
    if seen != audit:
        raise ValueError("media mismatch")
    return rows, items, audit


def model(a, arm, seed):
    if arm == "T":
        p = a.seven / f"T{seed}"
    elif arm == "B":
        p = a.original / f"B{seed}"
    elif arm == "P":
        p = a.marks / f"B{seed}"
    elif arm in ARMS:
        p = a.out / f"{arm}{seed}"
    else:
        raise ValueError(arm)
    m = (V7 if arm == "T" else Legacy if arm in ("B", "P") else Translator)(p)
    tag = digest(p / "adapter.safetensors")
    if m.config["seed"] != seed or m.config["arm"] != ("B" if arm == "P" else arm):
        raise ValueError("wrong model identity")
    if arm in REFS and tag != load(a.seven / "test" / f"{arm}{seed}.json")["model"]:
        raise ValueError("reference model mismatch")
    if arm in ARMS and m.config["manifest"] != digest(a.out / "training.json"):
        raise ValueError("different training support")
    return m, tag


def path(a, panel, arm, seed):
    return (
        (a.seven if arm in REFS and panel != "unseen" else a.out)
        / panel
        / f"{arm}{seed}.json"
    )


def save(path, obj):
    if path.exists():
        if load(path) != obj:
            raise ValueError(f"changed predictions: {path}")
    else:
        write(path, obj)


def predict(a, panel):
    _, items, audit = select(a, panel)
    folder = a.out / panel
    folder.mkdir(exist_ok=True, parents=True)
    save(folder / "audit.json", audit)
    for s in a.seeds:
        for arm in a.arms:
            m, h = model(a, arm, s)
            p = path(a, panel, arm, s)
            if a.replay or (arm in REFS and panel != "unseen"):
                saved = load(p)
                if (
                    saved["audit"] != digest(folder / "audit.json")
                    or saved["model"] != h
                ):
                    raise ValueError("identity mismatch")
                if not equal(
                    generate(m, items[::-1], 7)[::-1], saved["outputs"]["real"]
                ):
                    raise ValueError(f"replay failed for {p}")
                print(panel, arm, s, len(items), "replayed", flush=True)
                continue
            outputs = {}
            for mode in MODES:
                if mode == "swap":
                    outputs[mode] = [outputs["real"][i ^ 1] for i in range(len(items))]
                else:
                    outputs[mode] = generate(m, transform(items, mode))
            if arm == "V" and panel in ("test", "unseen"):
                for cut in CUTS:
                    m.net.cut = cut
                    outputs[cut] = generate(m, items)
                m.net.cut = None
            save(
                p,
                {
                    "name": arm + str(s),
                    "model": h,
                    "audit": digest(folder / "audit.json"),
                    "outputs": outputs,
                },
            )
            print(panel, arm, s, len(items), digest(p), flush=True)


def args():
    p = argparse.ArgumentParser()
    for name in ("csv", "root", "extra", "unseen", "original", "marks", "seven", "out"):
        p.add_argument(name, type=Path)
    return p


def main():
    p = args()
    p.add_argument("--replay", action="store_true")
    p.add_argument("--arms", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    p.add_argument("--panels", choices=PANELS8, nargs="+", default=PANELS8)
    a = p.parse_args()
    torch.set_num_threads(1)
    for panel in a.panels:
        predict(a, panel)


if __name__ == "__main__":
    main()
