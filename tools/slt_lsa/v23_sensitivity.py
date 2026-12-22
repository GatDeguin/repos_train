"""Post-hoc sensitivity, at one fixed interval only. Does not retrain Spanish."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import v23_motion as m
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v23 import ALERT, DOC, ROUTES, inputs
from .v23_score import iou, verified

CONTRACT = "070e5cde2b0b5aa5c07bddb1adc724ad9a9f9ff6a521b3e1931dadd603fe2e5e"
PARENT = "3210e2ba309f244cbeb9af70ff0b135d48ae1219f588a75f028294565a161131"
REGIONS = {
    "head": [*range(7), *range(59, 101)],
    "arms": list(range(9, 13)),
    "hands": list(range(17, 59)),
}


def partial(x, span, region):
    idx = np.array(REGIONS[region])
    cols = np.r_[idx * 2, idx * 2 + 1, 404 + idx]
    y = x.copy()
    a, b = span
    y[a:b, cols] = x[a:b][::-1][:, cols]
    return y


def perturbations(x, span, control):
    a, b = span
    width = b - a
    cases = {
        "real": x,
        "selected": m.intervene(x, span),
        "matched": m.intervene(x, control),
        "inner": m.intervene(x, [a + 1, b - 1]),
        "bridge": m.intervene(x, span, "bridge"),
    }
    for key in REGIONS:
        cases[key] = partial(x, span, key)
    for start in range(len(x) - width + 1):
        if start + width <= a or start >= b:
            cases["other_" + str(start)] = m.intervene(x, [start, start + width])
    return cases


def run(root, out):
    if (
        digest(DOC / "SLT_V23_SENSITIVITY.md") != CONTRACT
        or digest(out / "summary.json") != PARENT
    ):
        raise ValueError("post-hoc protocol")
    _, _, _, d = verified(root, out)
    rows, labels, tracks = inputs(root)
    pair = read(root / "lab23/sensitivity.json", SAMPLE)
    i, j = pair["focus"], pair["repeat"]
    if (
        rows[i]["group"] != rows[j]["group"]
        or labels[i] != labels[j]
        or i in ALERT
        or j in ALERT
    ):
        raise ValueError("unmatched sample")
    focus = d[i]["archive"]["window"]
    ctrl = d[i]["archive"]["control"]
    used = sorted(
        k for k in labels.keys() - ALERT if rows[k]["group"] != rows[i]["group"]
    )

    def segment(k, view=0):
        a, b, x, y = tracks[k]
        return [x, y][view][a:b]

    xs = [m.cues(segment(k), True)["v23"] for k in used]
    ys = [labels[k] for k in used]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    challenge = []
    for v in range(2):
        bank = perturbations(segment(i, v), focus, ctrl)
        bank["paraphrase"] = segment(j, v)
        names = list(bank)
        challenge.append(
            torch.tensor(np.stack([m.cues(x, True)["v23"] for x in bank.values()]))
        )
    detail = {}
    for seed in range(2310, 2342):
        model, _ = m.fit(xs, ys, seed)
        record = {}
        for v, route in enumerate(ROUTES):
            with torch.inference_mode():
                local = model(challenge[v])
                scores = m.aggregate(local).numpy()
            selected = m.locate(
                segment(i, v), local[0].numpy(), int(scores[0].argmax())
            )[0]
            record[route] = {
                "window": selected,
                "iou": iou(selected, focus),
                "logits": dict(zip(names, scores.tolist(), strict=True)),
            }
        detail[seed] = record
    sig = save(out / "sensitivity_raw.json", detail)
    cases = []
    for rec in detail.values():
        views = []
        for tag in ROUTES:
            q = rec[tag]["logits"]
            y = labels[i]
            margin = {
                k: p[y] - max(z for t, z in enumerate(p) if t != y)
                for k, p in q.items()
            }
            effect = {
                k: margin["real"] - t for k, t in margin.items() if k != "paraphrase"
            }
            other = [v for k, v in effect.items() if k.startswith("other_")]
            ok = margin["real"] > 0
            switched = bool(
                ok and np.argmax(q["selected"]) == 1 and margin["matched"] > 0
            )
            views.append(
                {
                    "correct": ok,
                    "flip": switched,
                    "kept": ok and margin["paraphrase"] > 0,
                    "localized": rec[tag]["iou"] >= 0.5,
                    "beats_all_disjoint": effect["selected"] > max(0, max(other)),
                    "flip_inner": bool(
                        ok and np.argmax(q["inner"]) == 1 and margin["matched"] > 0
                    ),
                    "effect": effect,
                }
            )
        cases.append(views)
    rates = {
        k: sum(all(v[k] for v in dual) for dual in cases)
        for k in cases[0][0]
        if k != "effect"
    }
    drops = {
        k: float(np.mean([v["effect"][k] for a in cases for v in a]))
        for k in cases[0][0]["effect"]
        if not k.startswith("other_")
    }
    print(rates, drops)
    return save(
        out / "sensitivity.json",
        {
            "n": len(cases),
            "parent": PARENT,
            "raw": sig,
            "contract": CONTRACT,
            "train": used,
            "both": rates,
            "mean_drop": drops,
            "focus": focus,
            "control": ctrl,
            "disjoint": len(other),
            "release": False,
        },
    )


SAMPLE = "efd6aa20c354428d502e93b2611b14db9d068ab9575737ae23309ed57f35744f"

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r23"))
    args = p.parse_args()
    print(run(args.root, args.out))
