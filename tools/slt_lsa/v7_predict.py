"""Seal free generations before scoring. Only the caller has access to the catalog."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .corpus import catalog, key, sha
from .encode import read
from .train import write
from .transfer import digest
from .v6 import SEEDS, assemble
from .v6 import Translator as BModel
from .v6_data import seconds
from .v6_inputs import check_groups, load_one, plan
from .v6_pixels import subset
from .v6_score import load
from .v7 import ARMS, BASE, START, Translator
from .v7_panel import fresh
from .visual import indices

PANELS = ("dev", "test", "pixels", "fresh_dev", "fresh_test")
MODELS = ("B", "P", *ARMS)
MODES = ("real", "swap", "blank", "reverse", "resampled")


def load_inputs(rows, root, panel, original):
    recorded = load(original / panel / "audit.json") if panel in PANELS[:3] else None
    audit = []
    items = []
    for i, r in enumerate(rows):
        k = key(r)
        video = digest(root / "rgb" / (k + ".mp4"))
        if panel == "pixels":
            path = root / "pixels" / (k + ".npz")
            d = read(path)
            rec = recorded[i]
            if (
                rec["key"] != k
                or rec["packed"] != digest(path)
                or d["video"].item() != video
            ):
                raise ValueError("tracker inputs changed")
            item = assemble(d["x"])
        elif recorded:
            item, rec = load_one(root, r)
            if (
                rec != recorded[i]
                or digest(root / "pose" / (k + ".pose")) != rec["pose"]
            ):
                raise ValueError("historical evidence drift")
        else:
            path = root / "packed" / (k + ".npz")
            feature = root / "features" / (k + ".npz")
            f, d = read(feature), read(path)
            pose = digest(root / "pose" / (k + ".pose"))
            fps = float(r["fps"])
            clock = indices(int(r["n_frames"]), fps) / fps
            if (
                digest(feature) != d["source"].item()
                or pose != f["pose_sha"].item()
                or video != f["video_sha"].item()
                or not np.allclose(clock, f["times"], atol=0.0001)
                or len(clock) != len(d["x"])
            ):
                raise ValueError("stale features or clock")
            rec = {
                "key": k,
                "video": video,
                "pose": pose,
                "episode": sha(r["video_ref"].encode()),
                "packed": digest(path),
                "source": digest(feature),
                "frames": len(clock),
                "seconds": seconds(r),
            }
            item = assemble(d["x"])
        if rec["video"] != video:
            raise ValueError("video hash mismatch")
        items.append(item)
        audit.append(rec)
    return items, audit


def transform(items, mode):
    if len(items) % 2 or not items:
        raise ValueError("incomplete pairs")
    if mode == "real":
        return items
    if mode == "blank":
        return [torch.zeros_like(x) for x in items]
    if mode == "reverse":
        return [x.flip(0) for x in items]
    if mode == "resampled":
        return [
            F.interpolate(
                items[i ^ 1].T[None].float(),
                size=len(x),
                mode="linear",
                align_corners=False,
            )[0].T.half()
            for i, x in enumerate(items)
        ]
    raise ValueError(mode)


def generate(m, items, bs=12):
    out = []
    for i in range(0, len(items), bs):
        out.extend(m.net.predict(items[i : i + bs], m.vocab))
    return [{"text": r["text"], "terminated": r["terminated"]} for r in out]


def equal(a, b):
    return all(
        (x["text"], x["terminated"]) == (y["text"], y["terminated"])
        for x, y in zip(a, b, strict=True)
    )


def models(a):
    for seed in SEEDS:
        for code in MODELS:
            name = f"{code}{seed}"
            baseline = code in ("B", "P")
            folder = (
                a.original if code == "B" else a.marks if code == "P" else a.out
            ) / f"{'B' if baseline else code}{seed}"
            model = (BModel if baseline else Translator)(folder)
            h = digest(folder / "adapter.safetensors")
            if baseline and h != (BASE if code == "B" else START)[SEEDS.index(seed)]:
                raise ValueError("changed baseline")
            if (
                model.config["manifest"] != digest(a.out / "training.json")
                or model.config["seed"] != seed
                or model.config["arm"] != ("B" if baseline else code)
            ):
                raise ValueError("wrong checkpoint provenance")
            yield name, model, h


def predict(a, panel, items, audit):
    dst = a.out / panel
    dst.mkdir(exist_ok=True)
    f = dst / "audit.json"
    if f.exists() and load(f) != audit:
        raise ValueError("audit mismatch")
    if not f.exists():
        write(f, audit)
    for name, model, h in models(a):
        dest = dst / (name + ".json")
        if a.replay:
            expected = load(dest)
            if expected["audit"] != digest(f) or expected["model"] != h:
                raise ValueError("replay identity")
            data = generate(model, items[::-1], 7)[::-1]
            if not equal(data, expected["outputs"]["real"]):
                raise ValueError(f"replay drift in {name} {panel}")
            print(panel, name, len(data), "replayed", flush=True)
            continue
        captures = {}
        for mode in MODES:
            if mode == "swap":
                captures[mode] = [captures["real"][i ^ 1] for i in range(len(items))]
            else:
                captures[mode] = generate(model, transform(items, mode))
        if panel in PANELS[:3] and name[0] in ("B", "P"):
            prev = a.original if name[0] == "B" else a.marks
            old = load(prev / panel / ("B" + name[1:] + ".json"))["outputs"]
            for mode in ("real", "swap", "blank"):
                if not equal(captures[mode], old[mode]):
                    raise ValueError("historical comparison changed")
        obj = {"name": name, "model": h, "audit": digest(f), "outputs": captures}
        if dest.exists() and load(dest) != obj:
            raise ValueError("refuse to change predictions")
        write(dest, obj)
        print(panel, name, len(items), digest(dest), flush=True)


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "prior", "root", "extra", "original", "marks", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    groups = plan(a.csv, a.root, a.prior)
    groups.update(fresh(catalog(a.csv), a.prior, groups))
    groups["pixels"] = subset(groups)
    prior = load(a.prior / "units5/training.json")
    for panel in a.panels:
        items, audit = load_inputs(
            groups[panel],
            a.extra if panel.startswith("fresh") else a.root,
            panel,
            a.original,
        )
        if panel != "pixels":
            check_groups([prior, audit], prior=True)
            check_groups([load(a.out / "training.json"), audit])
        predict(a, panel, items, audit)


if __name__ == "__main__":
    main()
