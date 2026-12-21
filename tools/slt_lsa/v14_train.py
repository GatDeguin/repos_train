"""Train from scratch on the reviewed cohort. Seal held-group scores before analysis."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from safetensors.torch import save_file

from .transfer import digest
from .v9_data import save
from .v10 import transform
from .v13_extract import nuisance
from .v13_infer import checked, pack
from .v13_model import SEEDS, calibrate, fit, permute
from .v13_train import configure, restore, split
from .v14_data import RULE, load_pose, read
from .v14_model import PROBES, _features, features, load_model, score, train


def arrays(xs):
    _, norm = _features(xs[0])
    data = {}
    for key in PROBES:
        if key.startswith("no_"):
            data[key] = np.stack([features(x, key) for x in xs])
        else:
            data[key] = np.stack(
                [features(transform(x, "real" if key == "v14" else key)) for x in xs]
            )
    data["availability"] = np.stack([nuisance(x) for x in xs]).astype(float)
    if not all(np.isfinite(u).all() for u in data.values()):
        raise ValueError("invalid descriptors")
    return data, norm


def refit(folder, x, n, y, ep, t, c, v, check):
    outputs = []
    weights = {}
    for seed in SEEDS:
        p = folder / f"seed{seed}.safetensors"
        if not check:
            if p.exists():
                raise FileExistsError(p)
            m, _ = fit(x, n, t, y, ep, seed)
            save_file(m.state_dict(), str(p))
        weights[p.name] = digest(p)
        m = restore(p, weights[p.name])
        outputs.append(checked(m, x, n, np.r_[c, v])[0])
    logits = np.mean(outputs, 0)
    cut = calibrate(logits[: len(c)], y[c])
    return logits[len(c) :] - cut, weights, cut.tolist()


def projected(model, x):
    z = score(model, x)
    if not np.allclose(score(model, x[::-1])[::-1], z, rtol=0, atol=1e-10):
        raise ValueError("order dependence")
    return z


def fold(folder, arr, norm, x, n, y, ep, t, c, v, check):
    folder.mkdir(parents=True, exist_ok=True)
    weights = {}
    results = {}
    for key in ("model", "availability", "permuted"):
        p = folder / (key + ".npz")
        visual = key != "availability"
        data = arr["v14"] if visual else arr[key]
        if not check:
            if p.exists():
                raise FileExistsError(p)
            labels = y.copy()
            if key == "permuted":
                labels[t] = permute(y[t], ep[t], 1401)
            m = train(
                data,
                labels,
                t,
                c,
                norm if visual else np.full(data.shape[1], np.sqrt(data.shape[1])),
            )
            np.savez(p, **m)
        weights[p.name] = digest(p)
        m = load_model(p)
        if key == "model":
            for name in PROBES:
                results[name] = projected(m, arr[name][v])
        else:
            results[key] = projected(m, data[v])
    results["refit"], state, cut = refit(folder, x, n, y, ep, t, c, v, check)
    return results, {**weights, **state}, cut


def run(work, out, check):
    configure()
    tic = monotonic()
    meta = read(out / "data.json")
    if (
        digest(RULE) != meta["protocol"]
        or digest(work / "review.json") != meta["review"]
    ):
        raise ValueError("selection changed")
    clips = meta["clips"]
    reviews = read(work / "review.json")
    if any(reviews[r["key"]]["ok"] is not True for r in clips):
        raise ValueError("not admitted")
    if check and digest(out / "data.json") != read(out / "seal.json")["data"]:
        raise ValueError("snapshot changed")
    xs = [
        load_pose(work / "x" / (r["key"] + ".npz"), r["key"], r["pose"]) for r in clips
    ]
    y = np.array([d["y"] for d in clips])
    ep = np.array([d["episode"] for d in clips])
    meta_split = {
        "fold": [d["fold"] for d in clips],
        "groups": [d["group"] for d in clips],
    }
    arr, norm = arrays(xs)
    x, n = pack(xs)
    print(
        "features",
        len(xs),
        arr["v14"].shape[1],
        round(monotonic() - tic, 2),
        flush=True,
    )
    seals = {}
    for j in range(5):
        t, c, v = split(meta_split, j)
        folder = out / f"fold-{j}"
        result, weights, cut = fold(folder, arr, norm, x, n, y, ep, t, c, v, check)
        spec = {
            "fold": j,
            "fit": t.tolist(),
            "cal": c.tolist(),
            "eval": v.tolist(),
            "protocol": digest(RULE),
            "weights": weights,
            "release": False,
            "refit_cut": cut,
        }
        pred = {
            "keys": [clips[i]["key"] for i in v],
            "scores": {k: np.round(a, 8).tolist() for k, a in result.items()},
        }
        for name, obj in [("model.json", spec), ("pred.json", pred)]:
            p = folder / name
            if check and not p.is_file():
                raise ValueError("missing frozen file")
            save(p, obj)
            seals[str(p.relative_to(out))] = digest(p)
        print(
            "verified" if check else "trained",
            j,
            len(t),
            len(c),
            len(v),
            round(monotonic() - tic, 2),
            flush=True,
        )
    save(
        out / "seal.json",
        {"data": digest(out / "data.json"), "outputs": seals, "release": False},
    )
    print("sealed", digest(out / "seal.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
