"""Score first, select without subtitle access and intervene with the other replica."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_train import configure
from .v14_local import windows
from .v17_attribute import choose, freeze
from .v17_features import REGIONS, WIDTH, measure, track
from .v17_infer import WEIGHTS as BASELINE
from .v17_infer import approved_views, checked_weights, local_pose
from .v17_train import FEATURE, PLAN, SEEDS, SOURCE, cohort, infer, part, pose, readnet
from .v18_train import MODES, RULE, STAMP

WEIGHTS = "dbf7f29cb1dd16266ff9e3274014cc2627c79aedbcd5e8150f2a3a64d33bc56c"
METHODS = ("v18", "v17", "sham")
REGIMES = (*REGIONS, "soft")


def validate(root, out):
    w = verified_json(out / "weights.json", WEIGHTS)
    if (
        w["protocol"] != STAMP
        or digest(RULE) != STAMP
        or w["train_code"] != digest(Path(__file__).with_name("v18_train.py"))
        or w["features"] != FEATURE
        or digest(Path(__file__).with_name("v17_features.py")) != FEATURE
        or w["source"] != SOURCE
        or w["plan"] != PLAN
        or w["release"]
        or len(w["cards"]) != 5
    ):
        raise ValueError("invalid weight manifest")
    rows = cohort(root)["clips"]
    for j, c in enumerate(w["cards"]):
        if c["fold"] != j or any(
            c[k] != v.tolist()
            for k, v in zip(("train", "cal", "eval"), part(rows, j), strict=True)
        ):
            raise ValueError("invalid split")
        for m in MODES:
            for seed in SEEDS:
                name = f"{j}-{m}-{seed}.safetensors"
                if digest(out / name) != c["models"][name]["sha"]:
                    raise ValueError("invalid parameters")
    return w["cards"]


class Detector:
    def __init__(self, root, out, compare=True):
        configure()
        self.cards = validate(root, out)
        self.old = checked_weights(root, root / "r17") if compare else None
        self.out = out
        self.root = root
        self.nets = {}

    def score(self, items, folds, mode):
        if mode not in METHODS or not len(folds):
            raise ValueError("unsupported readout")
        old = mode == "v17"
        m = "stable" if old else mode
        li, bag, joint, single = [], [], [], []
        for j in folds:
            card = (self.old if old else self.cards)[j]
            joint.append(card["cuts"][m])
            cs = card["seedcuts"]
            single.append([(cs if old else cs[m])[str(s)] for s in SEEDS])
            scores = []
            for seed in SEEDS:
                f = f"{j}-{m}-{seed}.safetensors"
                if f not in self.nets:
                    self.nets[f] = readnet((self.root / "r17" if old else self.out) / f)
                scores.append(infer(self.nets[f], items))
            l, b = zip(*scores, strict=True)
            li.append(l)
            bag.append(b)
        c = np.asarray(single)[:, :, None, :]
        t = np.asarray(joint)[:, None, :]

        def combine(v):
            return (
                np.mean(np.asarray(v) - c, axis=0),
                np.mean(np.mean(v, axis=1) - t, axis=0),
            )

        local, curve = combine(li)
        score, margin = combine(bag)
        if not all(np.isfinite(a).all() for a in (local, curve, score, margin)):
            raise ValueError("nonfinite prediction")
        return local, curve, score, margin


def attenuate(a, s):
    b = freeze(a, s, "all")
    weight = np.sin(np.linspace(0, np.pi, WIDTH))[:, None] ** 2
    weight[[0, -1]] = 0
    v = slice(s, s + WIDTH)
    b[v] = a[v] + (b[v] - a[v]) * weight
    return b


def propose(model, a, folds, methods=METHODS):
    grid = windows(len(a))
    feats = [measure(a), measure(np.random.default_rng(17020 + len(a)).permutation(a))]
    result = {}
    for m in methods:
        z, v, h, y = model.score(feats, folds, m)

        def select(i, z=z, h=h):
            u = z[i, : len(grid), 0]
            s, c, e = choose(a, grid, u)
            return {
                "start": s,
                "control": c,
                "activity": e,
                "base": float(h[1 - i, 0, 0]),
                "curve": u.tolist(),
            }

        result[m] = dict(
            **select(0),
            reverse_seeds=select(1),
            ensemble=v[: len(grid), 0].tolist(),
            shuffle=v[len(grid) :, 0].tolist(),
            margin=float(y[0, 0]),
            question=float(y[0, 1]),
        )
    return result


def probe(model, a, folds, proposals):
    # Shared cache across selectors. Remeasure each bounded support after editing.
    bank = [measure(a)]
    lookup = {}
    for record in proposals.values():
        for r in (record, record["reverse_seeds"]):
            if r["control"] is None:
                continue
            for s in (r["start"], r["control"]):
                for region in REGIMES:
                    if (s, region) in lookup:
                        continue
                    lookup[s, region] = len(bank)
                    edit = attenuate(a, s) if region == "soft" else freeze(a, s, region)
                    bank.append(measure(edit))
    for m, record in proposals.items():
        z = model.score(bank, folds, m)[2][:, :, 0]
        for i, r in enumerate((record, record["reverse_seeds"])):
            if abs(r["base"] - z[1 - i, 0]) > 1e-5:
                raise ValueError("drift on the original")
            r.update(effect={}, soft=None)
            if r["control"] is None:
                continue
            for region in REGIMES:
                drops = [
                    float(z[1 - i, 0] - z[1 - i, lookup[s, region]])
                    for s in (r["start"], r["control"])
                ]
                if region == "soft":
                    r["soft"] = drops
                else:
                    r["effect"][region] = drops
    return proposals


def inputs(root, dev):
    approval = approved_views(root, True) if dev else None
    for row in cohort(root, dev)["clips"]:
        tracks = {"archive": track(pose(root, row, dev))}
        if dev:
            tracks["mp4"] = track(local_pose(root, row, True, approval))
        yield row["key"], (range(5) if dev else [row["fold"]]), tracks


def run(root, out, stage):
    model = Detector(root, out)
    anchors = {}
    for tag in ("dev", "train"):
        dev = tag == "dev"
        blind = out / (tag + "_blind.json")
        if stage == "select":
            data = {}
            anchors[tag] = {}
            for key, folds, tracks in inputs(root, dev):
                data[key] = {"starts": windows(len(tracks["archive"]))}
                anchors[tag][key] = {}
                for route, a in tracks.items():
                    z = propose(model, a, folds)
                    data[key][route] = z
                    anchors[tag][key][route] = {
                        s: z["v18"][s] for s in ("start", "control")
                    }
            save(blind, data)
            print(tag, digest(blind), flush=True)
        else:
            from .v14_data import read

            data = read(blind)
            for key, folds, tracks in inputs(root, dev):
                for route, a in tracks.items():
                    probe(model, a, folds, data[key][route])
            dest = out / (tag + ".json")
            save(dest, data)
            print(tag, digest(dest), flush=True)
    if stage == "select":
        save(out / "anchors.json", anchors)
    else:
        files = [
            out / (tag + p + ".json")
            for tag in ("train", "dev")
            for p in ("", "_blind")
        ] + [out / "anchors.json"]
        save(
            out / "seal.json",
            {
                "weights": WEIGHTS,
                "baseline": BASELINE,
                "code": digest(Path(__file__)),
                "files": {p.name: digest(p) for p in files},
                "release": False,
            },
        )
        print(digest(out / "seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("stage", choices=["select", "probe"])
    run(**vars(p.parse_args()))
