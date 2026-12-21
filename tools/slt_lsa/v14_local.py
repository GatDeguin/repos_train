"""V14-L. Train paired local ranking on single-signer clips. No decoder."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_train import split
from .v14_data import RULE, load_pose
from .v14_model import _features, features, load_model, score

PROTOCOL = RULE.with_name("SLT_V14_LOCAL.md")
PLAN = "c9c8fdfac8e4478c7ee026964813de4f0750d21451f336fa76472f74f69d3a88"
BASE = "ca89fdc661106f3a550fc0f723ac40870a67689b3d6d433129df7164e6c838ad"
MEASURED = "0517d0b67efa5efde5ffd194ce547ac89cce652660da9f21c3e182df2492a60c"


def windows(n):
    if n < 24:
        raise ValueError("clip too short")
    return sorted(set(range(0, n - 23, 8)) | {n - 24})


def view(x, mode):
    if mode == "local":
        y = x.copy()
    elif mode == "shuffle":
        y = np.random.default_rng(61410 + len(x)).permutation(x)
    elif mode == "static":
        y = np.repeat(x[len(x) // 2 : len(x) // 2 + 1], len(x), axis=0)
    elif mode == "blank":
        y = np.zeros_like(x)
    else:
        raise ValueError(mode)
    y[:, 202:404] = 0
    return features(y)


def normalize(net, x):
    return np.clip((x - net["center"]) / net["scale"], -4, 4) / net["norm"]


def fit(arr, norm, signs):
    if (
        arr.ndim != 3
        or arr.shape[1] != 2
        or len(signs) != len(arr)
        or not np.isin(signs, [-1, 1]).all()
    ):
        raise ValueError("bad pairs")
    net = {
        "center": arr.mean((0, 1)),
        "scale": np.maximum(arr.std((0, 1)), 1e-5),
        "norm": norm,
    }
    z = normalize(net, arr)
    diff = z[:, 0] - z[:, 1]
    for name, orient in [("local", np.ones(len(arr))), ("random", signs)]:

        def loss(w, diff=diff * orient[:, None]):
            margin = diff @ w
            return np.logaddexp(0.0, -margin).mean() + 0.0125 * (
                w @ w
            ), -diff.T @ expit(-margin) / len(diff) + 0.025 * w

        opt = minimize(
            loss,
            np.zeros(arr.shape[2]),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-12, "maxiter": 300},
        )
        if not opt.success or not np.isfinite(opt.x).all():
            raise ValueError("fit failed")
        net[name] = opt.x
    return net


def scan(x, net, baseline):
    starts = windows(len(x))
    m = {}
    for mode in ("local", "shuffle"):
        a = np.stack([view(x[i : i + 24], mode) for i in starts])
        m[mode] = (normalize(net, a) @ net["local"]).tolist()
        if mode == "local":
            m["v14"] = score(baseline, a)[:, 0].tolist()
    return {"starts": starts, "scan": m}


def run(root, out, check=False):
    base = root / "r14"
    stamp = verified_json(base / "seal.json", BASE)
    data = verified_json(base / "data.json", stamp["data"])
    if data["protocol"] != digest(RULE) or stamp["release"]:
        raise ValueError("bad source")
    items = verified_json(root / "timing14/plan.json", PLAN)["items"]
    clips = data["clips"]
    keys = [c["key"] for c in clips]
    if set(keys) != set(items) or len(keys) != len(items):
        raise ValueError("wrong cohort")
    split_spec = {
        "fold": [c["fold"] for c in clips],
        "groups": [c["group"] for c in clips],
    }
    pos = sorted(k for k, v in items.items() if v["status"] == "positive")
    flips = dict(
        zip(pos, np.random.default_rng(14151).choice([-1, 1], len(pos)), strict=True)
    )
    poses = {}
    pairs = {}
    for c in clips:
        k = c["key"]
        if any(items[k][d] != c[d] for d in ["fold", "group", "samples", "episode"]):
            raise ValueError("wrong assignment")
        x = load_pose(root / "work/x" / (k + ".npz"), k, c["pose"])
        poses[k] = x
        if "pair" in items[k]:
            i, j, n = items[k]["pair"][:3]
            if abs(i - j) < n or min(i, j) < 0 or max(i, j) + n > len(x):
                raise ValueError("interval")
            pairs[k] = {
                m: np.stack([view(x[h : h + n], m) for h in (i, j)])
                for m in ("local", "shuffle", "blank", "static")
            }
    norm = _features(poses[keys[0]])[1]
    if not check:
        out.mkdir(parents=True, exist_ok=False)
    pred = {}
    cards = []
    for fold in range(5):
        train, _, test = split(split_spec, fold)
        name = f"fold-{fold}/model.json"
        card = verified_json(base / name, stamp["outputs"][name])
        if card["fit"] != train.tolist() or card["eval"] != test.tolist():
            raise ValueError("split drift")
        path = base / f"fold-{fold}/model.npz"
        if digest(path) != card["weights"]["model.npz"]:
            raise ValueError("weight drift")
        baseline = load_model(path)
        fit_keys = sorted(keys[i] for i in train if keys[i] in flips)
        net = fit(
            np.stack([pairs[k]["local"] for k in fit_keys]),
            norm,
            np.array([flips[k] for k in fit_keys]),
        )
        dst = out / f"fold-{fold}.npz"
        if not check:
            np.savez(dst, **net)
        with np.load(dst, allow_pickle=False) as f:
            if set(f) != set(net) or any(not np.array_equal(f[k], net[k]) for k in net):
                raise ValueError("fit changed")
        cards.append(
            {"fold": fold, "fit": fit_keys, "hash": digest(dst), "eval": test.tolist()}
        )
        for ix in test:
            k = keys[ix]
            result = scan(poses[k], net, baseline)
            if k in pairs:
                fixed = {
                    mode: (normalize(net, a) @ net["local"]).tolist()
                    for mode, a in pairs[k].items()
                }
                fixed["random"] = (
                    normalize(net, pairs[k]["local"]) @ net["random"]
                ).tolist()
                result["fixed"] = fixed
            pred[k] = result
        print("fold", fold, len(fit_keys), len(test), flush=True)
    if set(pred) != set(items):
        raise ValueError("missing observations")
    save(out / "pred.json", pred)
    save(
        out / "seal.json",
        {
            "protocol": digest(PROTOCOL),
            "plan": PLAN,
            "baseline": BASE,
            "weights": cards,
            "pred": digest(out / "pred.json"),
            "release": False,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.root, a.out, a.check)


if __name__ == "__main__":
    main()
