"""Export and seal V13 scores. Score files contain no evaluation labels."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .transfer import digest
from .v6_score import load
from .v9_data import save
from .v13_data import RULE
from .v13_extract import MODES, REGIONS, WIDTH, blocks, hide, historical
from .v13_model import predict, visible_only
from .v13_train import configure, data_for, restore, split, tensors


def pack(items):
    zz = [torch.from_numpy(blocks(x)) for x in items]
    return pad_sequence(zz, batch_first=True), torch.tensor([len(z) for z in zz])


def fold_models(out, j):
    root = out / f"fold-{j}"
    spec = load(root / "model.json")
    if (
        spec["plan"] != digest(root / "plan.json")
        or spec["protocol"] != digest(RULE)
        or spec["release"] is not False
    ):
        raise ValueError("bad detector")
    models = [
        restore(root / (k + ".safetensors"), spec["weights"][k]["hash"])
        for k in ("seed1301", "seed1302", "permuted")
    ]
    return models, np.array(spec["cut"])


def checked(m, x, n, idx, keep=False):
    z, loc = predict(m, x, n, idx, keep=keep)
    b, other = predict(m, x, n, idx[::-1].copy(), step=73, keep=keep)
    if not np.allclose(z, b[::-1], rtol=0, atol=1e-5) or any(
        not np.allclose(u, v, rtol=0, atol=1e-5)
        for u, v in zip(loc, other[::-1], strict=True)
    ):
        raise ValueError("batch dependence")
    return z, loc


def ensemble(models, x, n, ids):
    scores, curves = zip(*(checked(m, x, n, ids, True) for m in models), strict=True)
    local = [np.mean(v, axis=0) for v in zip(*curves, strict=True)]
    return np.mean(scores, axis=0), local, scores


def export(z):
    return np.round(z, 5).tolist()


def windows(x, samples, curve, axis):
    """Find an interior peak and disjoint matched interval. No labels are read."""
    complete = samples // WIDTH
    if complete < 6:
        return None
    peak = int(curve[1 : complete - 1, axis].argmax()) + 1
    offsets = np.asarray([k for k in range(1, complete - 1) if abs(k - peak) >= 3])
    if not len(offsets):
        return None

    # The last 8 mean columns measure availability. Six prior columns are speeds.
    def summary(k):
        u = x[k - 1 : k + 2]
        return np.array([u[:, 108:116].mean(), np.log1p(20 * u[:, 102:108].mean())])

    a = summary(peak)
    alt = np.stack([summary(k) for k in offsets])
    delta = np.abs(alt - a)
    valid = np.flatnonzero((delta[:, 0] <= 0.15) & (delta[:, 1] <= 0.3))
    if not len(valid):
        return None
    j = valid[np.argmin((delta[valid] / [0.15, 0.3]).sum(1))]
    return [
        peak,
        int(offsets[j]),
        round(float(delta[j, 0]), 6),
        round(float(delta[j, 1]), 6),
    ]


def occlusions(net, x, n, samples, first, base):
    out = []
    for axis in range(2):
        selected = [
            windows(q.numpy(), s, z, axis)
            for q, s, z in zip(x, samples, first, strict=True)
        ]
        ids = np.array([i for i, z in enumerate(selected) if z is not None], dtype=int)
        rows = [None] * len(n)
        if len(ids):
            for side in range(2):
                tmp = x[ids].clone()
                centers = torch.tensor([selected[i][side] for i in ids])
                tmp[
                    torch.arange(len(ids))[:, None],
                    centers[:, None] + torch.arange(-1, 2),
                ] = net.mu
                z, _ = checked(net, tmp, n[ids], np.arange(len(ids)))
                for i, d in zip(ids, base[ids, axis] - z[:, axis], strict=True):
                    if side == 0:
                        rows[i] = selected[i]
                    rows[i].append(round(float(d), 6))
                del tmp
        out.append(rows)
    return out


def transfer(prior, out, models, cuts):
    panel = load(out / "panel.json")
    result = {"keys": panel["keys"], "protocol": digest(RULE)}
    for name in ("archive", "mp4"):
        x, n = pack(historical(prior, name))
        z, curves, _ = ensemble(
            [m for pair in models for m in pair[:2]], x, n, np.arange(len(n))
        )
        result[name] = {
            "scores": {"real": export(z)},
            "local": [export(v) for v in curves],
            "cut": np.mean(cuts, 0).tolist(),
        }
    save(out / "transfer.json", result)
    print("transfer frozen", flush=True)


def run(prior, out):
    start = time.monotonic()
    data = data_for(out)
    groups = [fold_models(out, j) for j in range(5)]
    models, cuts = zip(*groups, strict=True)
    transfer(prior, out, models, cuts)
    results = []
    for j in range(5):
        t, c, v = split(data, j)
        plan = load(out / f"fold-{j}" / "plan.json")
        if [t.tolist(), c.tolist(), v.tolist()] != [
            plan[k] for k in ("fit", "cal", "eval")
        ]:
            raise ValueError("split drift")
        results.append(
            {
                "keys": [data["keys"][i] for i in v],
                "model": digest(out / f"fold-{j}" / "model.json"),
                "cut": cuts[j].tolist(),
                "scores": {},
            }
        )
    for name in MODES:
        feats = tensors(out, name, data)
        for j, (mods, result) in enumerate(zip(models, results, strict=True)):
            t, _, v = split(data, j)
            n = feats["lengths"][v]
            x = feats["values"][:, : int(n.max())][v]
            ids = np.arange(len(v))
            scores = result["scores"]
            if name == "real":
                raw, loc, each = ensemble(mods[:2], x, n, ids)
                scores[name] = export(raw)
                for k, z in enumerate(each):
                    scores[f"seed{1301 + k}"] = export(z)
                result["local"] = [export(z) for z in loc]
                scores["permuted"] = export(checked(mods[2], x, n, ids)[0])
                scores["availability"] = export(
                    visible_only(feats["control"].numpy(), np.asarray(data["y"]), t, v)
                )
                _, first = checked(mods[0], x, n, ids, True)
                result["occlusion"] = occlusions(
                    mods[1], x, n, np.array(data["samples"])[v], first, each[1]
                )
                for region in REGIONS:
                    a = torch.from_numpy(hide(x.numpy(), region))
                    scores[region] = export(
                        np.mean([checked(m, a, n, ids)[0] for m in mods[:2]], axis=0)
                    )
                    del a
            else:
                scores[name] = export(
                    np.mean([checked(m, x, n, ids)[0] for m in mods[:2]], axis=0)
                )
            del x
        del feats
        print(name, round(time.monotonic() - start, 2), flush=True)
    paths = ["transfer.json"]
    for j, result in enumerate(results):
        name = f"fold-{j}/pred.json"
        save(out / name, result)
        paths.append(name)
    save(out / "seals.json", {name: digest(out / name) for name in paths})
    print(
        "sealed",
        digest(out / "seals.json"),
        round(time.monotonic() - start, 2),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    configure()
    run(a.prior, a.out)


if __name__ == "__main__":
    main()
