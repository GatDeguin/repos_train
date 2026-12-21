"""Predict without reference side information. Check exact V8 replay on historical clips."""

import argparse
from pathlib import Path

import torch

from .corpus import catalog, key, sha
from .encode import read
from .transfer import digest
from .v6 import SEEDS, assemble
from .v6_score import load
from .v7_predict import equal, generate
from .v8 import Translator as V8
from .v9 import ARMS, START, Translator
from .v9_data import HISTORY, groups, inputs, save, transform
from .v9_reserve import PROSPECT_SHA, RESERVE_SHA

MODELS = ("V", *ARMS)
PANELS = ("focus", "prospect", "train", *HISTORY)
MODES = ("real", "swap", "blank", "reverse", "shuffle", "equal")
STRESS = ("no_graphics", "no_clock", "no_overlays", "no_rgb", "trim", "raw_reverse")


def extra(root, audit):
    records = load(root / "audit.json")["inputs"]
    result = {}
    for mode in ("real", *STRESS):
        source = "reverse" if mode == "raw_reverse" else mode
        items = []
        for r, d in zip(records, audit, strict=True):
            if r["key"] != d["key"] or r["original_file"] != d["packed"]:
                raise ValueError("changed focal video")
            file = root / source / (d["key"] + ".npz")
            if digest(file) != r["views"][source]["npz_sha"]:
                raise ValueError("changed control input")
            items.append(assemble(read(file)["x"]))
        result[mode] = items
    return result


def setup(a):
    g, records = groups(a.csv, a.v8, a.root)
    file = a.root / "prospect.json"
    if digest(file) != PROSPECT_SHA:
        raise ValueError("new panel identity")
    rows = {key(r): r for r in catalog(a.csv).values()}
    new = load(file)
    g["prospect"] = [rows[d["key"]] for d in new]
    if sha("".join(map(key, g["prospect"])).encode()) != RESERVE_SHA or any(
        r["split"] != "test" for r in g["prospect"]
    ):
        raise ValueError("changed prospective sample")
    records.update({r["key"]: r for r in new})
    return g, records


def models(a, seed):
    src = a.v8 / "run8" / f"V{seed}"
    prev = V8(src)
    frozen = prev.net.state_dict()
    if digest(src / "adapter.safetensors") != START[SEEDS.index(seed)]:
        raise ValueError("wrong V8")
    for arm in MODELS:
        name = f"{arm}{seed}"
        model = prev if arm == "V" else Translator(a.out / name)
        if model.config["arm"] != arm or model.config["seed"] != seed:
            raise ValueError("wrong seed")
        if arm != "V":
            base = model.net.base.state_dict()
            if (
                model.config["manifest"] != digest(a.out / "training.json")
                or set(base) != set(frozen)
                or any(not torch.equal(v, base[k]) for k, v in frozen.items())
            ):
                raise ValueError("changed base or training cohort")
        yield name, model


def panel(a, p, rows, records, nets):
    items, audit = inputs(rows, a.root, records, a.wait)
    folder = a.out / p
    folder.mkdir(exist_ok=True)
    save(folder / "audit.json", audit)
    views = {"real": items}
    if not a.replay and p != "train":
        views.update({mode: transform(items, mode) for mode in MODES[2:]})
        if p == "focus":
            add = extra(a.stress, audit)
            if any(
                not torch.equal(x, y)
                for x, y in zip(items, add.pop("real"), strict=True)
            ):
                raise ValueError("stress control mismatch")
            views.update(add)
    for name, m in nets:
        dest = folder / (name + ".json")
        if a.replay:
            saved = load(dest)
            if (
                saved["model"] != m.config["hashes"]["adapter.safetensors"]
                or saved["audit"] != digest(folder / "audit.json")
                or not equal(
                    generate(m, items[::-1], 7)[::-1], saved["outputs"]["real"]
                )
            ):
                raise ValueError(f"replay failed {name} {p}")
            print("replay", p, name, len(items), flush=True)
            continue
        outputs = {mode: generate(m, x) for mode, x in views.items()}
        outputs["swap"] = [outputs["real"][j ^ 1] for j in range(len(items))]
        if name.startswith("V"):
            if p in HISTORY:
                historical = load(a.v8 / "run8" / p / (name + ".json"))["outputs"]
                for mode in ("real", "swap", "blank", "reverse"):
                    if outputs[mode] != historical[mode]:
                        raise ValueError(f"changed V8 {p} {name} {mode}")
            if (
                p == "train"
                and outputs["real"] != load(a.v8 / "run8" / "fitted.json")[name]
            ):
                raise ValueError("V8 fit replay failed")
        save(
            dest,
            {
                "name": name,
                "model": m.config["hashes"]["adapter.safetensors"],
                "audit": digest(folder / "audit.json"),
                "outputs": outputs,
            },
        )
        print("sealed", p, name, len(items), digest(dest), flush=True)


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "v8", "root", "stress", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--wait", type=int, default=0)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--panels", choices=PANELS, nargs="+", default=PANELS)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    g, records = setup(a)
    nets = [
        m for seed in SEEDS if a.seed is None or seed == a.seed for m in models(a, seed)
    ]
    for group in a.panels:
        panel(a, group, g[group], records, nets)


if __name__ == "__main__":
    main()
