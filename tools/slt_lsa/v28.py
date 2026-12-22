"""Two-view continuous scanning, evaluation and sealed private experiments."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import RESEARCH, verify
from .v27_welcome import weights
from .v28_data import audit, streams
from .v28_reject import PROTOCOL
from .v28_sequence import WEIGHTS, curves, encode, events, find, learn
from .v28_tasks import DEV, NEW, OLD, SUPPORT, config, external, interval

FIT = "5a9d42c8aef2400797065137e6cdc7a17ea29d1fffa6911c47b3c98e869a91f0"
VARIANTS = [*WEIGHTS, "dense"]


def setup(root):
    verify(digest(RESEARCH / "SLT_V28_PROTOCOL.md") == PROTOCOL)
    panel = read(root / "lab28/fit.json", FIT)
    verify(audit(root, panel) == panel)
    return panel


def model_input(pair, variant):
    return encode(pair, "joint" if variant == "dense" else variant)


def freeze(root):
    out = root / "r28/models"
    out.mkdir(parents=True, exist_ok=True)
    dev = setup(root)
    lock = {"release": False, "fit": FIT, "tasks": {}, "protocol": PROTOCOL}
    for variant in VARIANTS:
        ix = {k: model_input(streams(root, k), variant) for k in dev}
        for mode, groups in SUPPORT.items():
            tr, ca, _ = config(mode)
            patterns = learn(
                {k: ix[k] for k in tr}, groups, 8 if variant == "dense" else 4
            )
            peak = {
                k: max(float(x.max()) for x, _ in curves(patterns, ix[k]).values())
                for k in ca
            }
            name = f"{mode}_{variant}"
            sha = write_arrays(
                out / (name + ".safetensors"),
                {
                    str(j) + "_" + f: x
                    for j, d in enumerate(patterns.values())
                    for f, x in d.items()
                },
            )
            lock["tasks"][name] = {
                "labels": list(patterns),
                "train": tr,
                "calibration": peak,
                "cut": max(peak.values()),
                "sha": sha,
                "support": groups,
            }
        del ix
    print(save(out.parent / "models.json", lock))


def restore(root, name, config):
    raw = load(weights(root / "r28/models" / (name + ".safetensors"), config["sha"]))
    return {
        label: {key[2:]: x for key, x in raw.items() if key.startswith(str(j) + "_")}
        for j, label in enumerate(config["labels"])
    }


def summary(x, pattern, cut):
    q = curves(pattern, x)
    return events(x, q, cut), q


def score_peak(x, lines, a, b, cut):
    z = find(x, lines, a, b)
    y = sorted(z, key=lambda t: -z[t]["score"])
    best = z[y[0]]["score"]
    pred = y[0] if best > z[y[1]]["score"] else ""
    return {
        "raw": pred,
        "accepted": pred if best > cut else "",
        "candidates": z,
        "span": z[y[0]]["span"],
    }


def compare(key, rows, found):
    targets = [r for r in rows if r[0] == key]
    used = set()
    detail = []
    for e in sorted(found, key=lambda r: -r["score"]):
        center = np.mean(e["span"])
        which = None
        for i, r in enumerate(targets):
            a, b = interval(r, rows, True)
            if e["label"] == r[-1] and i not in used and a <= center < b:
                which = r[1]
                used.add(i)
                break
        detail.append({**e, "match": which})
    return detail


def alter(pair, control):
    z = []
    for x in pair:
        n = len(x)
        if control == "reverse":
            index = np.arange(n - 1, -1, -1)
        elif control == "shuffle":
            index = np.random.default_rng(281).permutation(n)
        elif control == "static":
            index = np.full(n, n // 2)
        elif control == "blank":
            z.append(x * 0)
            continue
        else:
            raise ValueError(control)
        z.append(x[index])
    return z


def inference(pattern, cut, pair, variant, controls):
    x = model_input(pair, variant)
    found, q = summary(x, pattern, cut)
    neg = {}
    if controls:
        for op in ("reverse", "shuffle", "static", "blank"):
            neg[op] = summary(model_input(alter(pair, op), variant), pattern, cut)[0]
    return (
        x,
        q,
        {
            "events": found,
            "controls": neg,
            "peak": find(x, q, 0, 2 * len(pair[0])),
            "frames": sum(map(len, pair)),
        },
    )


def measure(data, rows, cut):
    records = []
    for r in rows:
        k, a, b, target = r
        x, lines, _record = data[k]
        lit, late = [
            score_peak(x, lines, *interval(r, rows, s), cut) for s in (False, True)
        ]
        records.append(
            {
                "source": k,
                "frames": [a, b],
                "target": target,
                "delayed": interval(r, rows, True),
                "exact": lit,
                "lag": late,
            }
        )
    traces = {k: v[2] for k, v in data.items()}
    for k, rec in traces.items():
        rec["events"] = compare(k, rows, rec["events"])
    hits = sum(e["match"] is not None for v in traces.values() for e in v["events"])
    total = sum(len(v["events"]) for v in traces.values())
    counts = {}
    for tag in ("exact", "lag"):
        for f in ("raw", "accepted"):
            counts[tag + "_" + f] = sum(p[tag][f] == p["target"] for p in records)
            counts[tag + "_" + f + "_out"] = sum(bool(p[tag][f]) for p in records)
    return {
        "details": records,
        "scans": traces,
        "hits": hits,
        "unmatched": total - hits,
        "n": len(rows),
        "counts": counts,
        "minutes": round(sum(r["frames"] for r in traces.values()) / 1500, 5),
    }


def evaluate(root, stamp, new, all_sha):
    panel = setup(root)
    if new:
        entire = read(root / "lab28/all.json", all_sha)
        verify(
            entire == audit(root, OLD + NEW)
            and all(entire[k] == v for k, v in panel.items())
        )
        read(
            root / "reject28/duplicates.json",
            "7123b782253bdeb5e0f4de7080595d01f5907ac8b15c42412c253727438207ac",
        )
    lock = read(root / "r28/models.json", stamp)
    verify(lock["protocol"] == PROTOCOL and lock["fit"] == FIT)
    modes = ["transfer", "focused", "sites", "inverse"] if new else list(DEV)
    results = {}
    for mode in modes:
        tr, cal, test = config(mode)
        for variant in VARIANTS:
            name = f"{mode}_{variant}"
            spec = lock["tasks"][name]
            verify(spec["train"] == tr and sorted(spec["calibration"]) == sorted(cal))
            pattern = restore(root, name, spec)
            sources = NEW if new else test
            verify(not set(sources).intersection(tr + cal))
            data = {
                k: inference(
                    pattern, spec["cut"], streams(root, k), variant, variant == "joint"
                )
                for k in sources
            }
            # References only enter after full prediction. They define a diagnostic forced choice.
            rows = (
                (external(root) if mode in ("transfer", "focused") else [])
                if new
                else DEV[mode]
            )
            res = measure(data, rows, spec["cut"])
            del data
            results[name] = res
            c = res["counts"]
            print(
                name,
                c["exact_raw"],
                c["lag_raw"],
                c["lag_accepted"],
                res["hits"],
                res["unmatched"],
                flush=True,
            )
    filename = "external" if new else "narrative"
    print(
        save(
            root / f"r28/{filename}.json",
            {
                "models": stamp,
                "data": all_sha if new else FIT,
                "results": results,
                "release": False,
            },
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "dev", "test", "scan"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--stamp")
    p.add_argument("--all-sha")
    p.add_argument("--even", type=Path)
    p.add_argument("--odd", type=Path)
    p.add_argument("--reviewed-single", action="store_true")
    p.add_argument("--task", choices=list(SUPPORT), default="sites")
    a = p.parse_args()
    if a.action == "fit":
        return freeze(a.root)
    if not a.stamp:
        p.error("Falta la huella del modelo")
    if a.action == "scan":
        if not (a.reviewed_single and a.even and a.odd):
            p.error(
                "Revisar antes la continuidad y la presencia de una sola persona en la guía completa."
            )
        key = a.task + "_joint"
        spec = read(a.root / "r28/models.json", a.stamp)["tasks"][key]
        pattern = restore(a.root, key, spec)
        pair = []
        for file in (a.even, a.odd):
            with np.load(file, allow_pickle=False) as npz:
                x = npz["x"]
            verify(
                x.ndim == 2
                and x.shape[1] == 505
                and np.isfinite(x).all()
                and x.dtype == np.float16
                and np.isin(x[:, 404:], [0, 1]).all()
                and not x[:, 202:404].any()
            )
            verify(
                x[:, 463:].any(1).mean() >= 0.8
                and x[:, 411:413].all(1).mean() >= 0.8
                and x[:, 421:463].any(1).mean() >= 0.25
            )
            pair.append(x)
        verify(len(pair[0]) - len(pair[1]) in (0, 1))
        events_found = inference(pattern, spec["cut"], pair, "joint", False)[-1][
            "events"
        ]
        print(
            json.dumps(
                {"events": events_found, "release": False, "subtitle": None},
                ensure_ascii=False,
            )
        )
    else:
        evaluate(a.root, a.stamp, a.action == "test", a.all_sha)


if __name__ == "__main__":
    main()
