"""Follow a local positive response through all overlapping windows. Post-hoc only."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from scipy.ndimage import uniform_filter1d

from . import v24_motion as m
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v24 import DOC, inputs
from .v24_score import TARGET

PARENT = "5f27f9b43bbfee856b1f9627e681ee9cdaba01d7a45e59f4041a2d22fea5eb35"
RULE = "61677cf789d2a14c36b7121494cbc2af835717fcad57c60e32a1d92765dc49d2"


def extent(raw):
    r = m.readout(raw)
    if not r["word"]:
        return None
    center = r["span"][0] + 4
    sm = uniform_filter1d(raw, size=3, axis=0, mode="nearest")
    pos = np.where(sm[4:-4, r["choice"]] > 0)[0] + 4
    runs = np.split(pos, np.flatnonzero(np.diff(pos) > 4) + 1)
    groups = [[int(a[0]), int(a[-1] + 1)] for a in runs]
    left, right = next(w for w in groups if w[0] <= center < w[1])
    return {
        "base": r,
        "centers": pos.tolist(),
        "groups": groups,
        "span": [max(0, left - 5), min(len(raw), right + 5)],
    }


def comparator(x, info):
    a, b = info["span"]
    n = b - a
    step = m.norm(np.nan_to_num(np.diff(m.arms(x)[:, 6:10], axis=0)))

    def energy(i):
        return float(step[i : i + n - 1].mean())

    def valid(i):
        return (i >= b or i + n <= a) and all(
            not i <= c < i + n for c in info["centers"]
        )

    options = [i for i in range(len(x) - n + 1) if valid(i)]
    if not options:
        return None
    at = min(options, key=lambda i: (abs(energy(i) - energy(a)), i))
    return {
        "control": [at, at + n],
        "energy": [energy(a), energy(at)],
        "choices": len(options),
    }


def change(x, w, op):
    a, b = w
    if not 0 <= a < b <= len(x):
        raise ValueError("outside")
    if op == "digits":
        return m.hide(x, w)
    sel = np.r_[18:38, 39:59]
    z = x.copy()
    if op == "bridge":
        if a == 0 or b == len(x):
            return None
        seen = x[:, 404 + sel].astype(bool)
        known = seen[a:b] & seen[a - 1] & seen[b]
        mix = np.arange(1, b - a + 1)[:, None] / (b - a + 1)
        ids = np.column_stack([sel * 2, sel * 2 + 1]).flatten()
        est = x[a - 1, ids] * (1 - mix) + x[b, ids] * mix
        z[a:b, ids] = np.where(known.repeat(2, 1), est, x[a:b, ids])
    elif op in ("track_0", "track_1"):
        q = sel[:20] if op == "track_0" else sel[20:]
        z[a:b, np.r_[q * 2, q * 2 + 1, 404 + q]] = 0
    else:
        raise ValueError("invalid intervention")
    return z


def examine(net, kind, x, y):
    def classify(a):
        return m.readout(m.raw(net, a, kind))

    info = extent(m.raw(net, x, kind))
    if not info:
        return {"emits": False}
    data = {"emits": True, **info}
    c = comparator(x, info)
    if not c:
        return data
    data.update(c)
    readings = {}
    for tag, u in [("archive", x), ("native", y)]:
        if u is None:
            continue
        r = classify(u)
        ix = r["span"][0] + 4
        readings[tag] = {
            "real": r,
            "peak_static": classify(np.repeat(u[ix : ix + 1], len(u), 0)),
        }
        for op in ("digits", "bridge", "track_0", "track_1"):
            for seg in ["span", "control"]:
                mod = change(u, data[seg], op)
                readings[tag][op + "_" + seg] = None if mod is None else classify(mod)
    data["views"] = readings

    def ok(t, op):
        w = info["base"]["word"]
        a = t[op + "_span"]
        b = t[op + "_control"]
        return (
            a is not None
            and b is not None
            and t["real"]["word"] == b["word"] == w
            and a["word"] != w
        )

    data["loss_with_stable_control"] = {
        op: all(ok(t, op) for t in readings.values())
        for op in ("digits", "bridge", "track_0", "track_1")
    }
    return data


def run(root, out):
    report = read(out / "report.json", PARENT)
    if digest(DOC.with_name("SLT_V24_FOLLOWUP.md")) != RULE:
        raise ValueError("changed contract")
    transfer = read(out / "transfer.json", report["transfer"])
    seal = read(out / "seal.json", transfer["reader"])
    fit = read(out / "fit.json", seal["fit"])
    if digest(out / "weights.safetensors") != fit["weights"]:
        raise ValueError("changed model")
    state = load_file(str(out / "weights.safetensors"))
    _, _, _, _, x, y = inputs(root)
    cases = {}
    for k in ("M", "C"):
        net = {p[2:]: v for p, v in state.items() if p.startswith(k + ".")}
        cases[k] = {}
        for i in sorted(set(TARGET) | set(map(int, report["false_alarms"][k]))):
            rec = examine(net, k, x[i], y.get(i))
            cases[k][i] = rec
            print(
                k,
                i,
                rec.get("span"),
                rec.get("control"),
                rec.get("loss_with_stable_control"),
            )
    print(
        save(
            out / "extent.json",
            {"parent": PARENT, "protocol": RULE, "cases": cases, "release": False},
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r24"))
    args = p.parse_args()
    run(args.root, args.out)
