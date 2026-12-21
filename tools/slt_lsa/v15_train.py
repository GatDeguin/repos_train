"""Fit V15 and freeze its cross-fitted predictions. Never fit using DEV."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_extract import nuisance
from .v13_model import permute
from .v13_train import configure, split
from .v14_data import RULE, load_pose
from .v14_local import windows
from .v14_model import load_model, score
from .v14_model import train as fit_baseline
from .v15_model import MODES, extract, predict, train

PROTOCOL = RULE.with_name("SLT_V15_PROTOCOL.md")
SOURCE = "6a1835307943f9b58dc8b398c3f7cc36d07c5f54bb17b4725ac96b1eb703ec05"
PRIMARY = "ca89fdc661106f3a550fc0f723ac40870a67689b3d6d433129df7164e6c838ad"
DIRECTION = "d53d8654938d0bbf03c95d52f1f0dc9f82c2d6f1ac90987fa5fc176d5c295936"
ARCHIVE = "109686d377c76644ec750ab4d5bb28f5ca9163cbdefa13f4befd825504fdaed0"
CANDIDATES = "f70ccdca3e26b0ade255d663e3852aff8645c5fe627eee1502ec32f69f7de53a"
PLAN = "c9c8fdfac8e4478c7ee026964813de4f0750d21451f336fa76472f74f69d3a88"


def load_verified(folder, k, h):
    p = folder / k
    if digest(p) != h:
        raise ValueError("changed weights")
    with np.load(p, allow_pickle=False) as z:
        mat = dict(z)
    if not all(np.isfinite(v).all() for v in mat.values()):
        raise ValueError("bad weights")
    return mat


def get_nets(out, j, seal):
    if (
        seal["protocol"] != digest(PROTOCOL)
        or seal["data"] != SOURCE
        or seal["release"]
    ):
        raise ValueError("foreign experiment")
    return {
        k: load_verified(out, f"{j}-{k}.npz", seal["weights"][f"{j}-{k}.npz"])
        for k in ("v15", "mean", "permuted", "availability")
    }


def classify(nets, arr, quality):
    scores, scan = {}, {}
    for mode in (*MODES, "mean", "permuted"):
        net = nets.get(mode, nets["v15"])
        scores[mode], scan[mode] = predict(net, arr.get(mode, arr["v15"]))
    scores["availability"] = score(nets["availability"], quality)
    return scores, scan


def serial(samples, res):
    fields = {"starts": windows(samples)}
    for j, field in enumerate(("scores", "scan")):
        fields[field] = {
            k: np.mean([item[j][k] for item in res], axis=0).round(8).tolist()
            for k in res[0][j]
        }
    return fields


def baseline(root, fold):
    path = root / "r14"
    s = verified_json(path / "seal.json", PRIMARY)
    card = f"fold-{fold}/model.json"
    h = verified_json(path / card, s["outputs"][card])["weights"]["model.npz"]
    d = verified_json(path / "direction/seal.json", DIRECTION)
    filename = f"{fold}-forward.npz"
    orig = path / f"fold-{fold}/model.npz"
    arrowpath = path / "direction" / filename
    if digest(orig) != h or digest(arrowpath) != d["models"][filename]:
        raise ValueError("V14 drift")
    return load_model(orig), load_model(arrowpath)


def prepare(root, rows):
    data = []
    quality = []
    for c in rows:
        x = load_pose(root / "work/x" / (c["key"] + ".npz"), c["key"], c["pose"])
        if len(x) != c["samples"]:
            raise ValueError("wrong clock")
        a, norm = extract(x)
        quality.append(nuisance(x))
        data.append(a)
    return data, norm, np.stack(quality).astype(float)


def run(root, out, check):
    configure()
    if not check:
        out.mkdir(parents=True, exist_ok=False)
    rows = verified_json(root / "r14/data.json", SOURCE)["clips"]
    if len(rows) != 453 or len({r["key"] for r in rows}) != 453:
        raise ValueError("invalid sample")
    part = {"fold": [r["fold"] for r in rows], "groups": [r["group"] for r in rows]}
    y = np.array([r["y"] for r in rows])
    ep = np.array([r["episode"] for r in rows])
    data, norm, quality = prepare(root, rows)
    mats = [a["v15"] for a in data]
    print("Windows", sum(len(a) for a in mats), "features", len(norm), flush=True)
    pred = {}
    stamp = {
        "data": SOURCE,
        "protocol": digest(PROTOCOL),
        "weights": {},
        "splits": [],
        "release": False,
    }
    for fold in range(5):
        t, c, v = split(part, fold)
        nets = train(mats, y, t, c, norm)
        perm = y.copy()
        perm[t] = permute(y[t], ep[t], 1401)
        nets["permuted"] = train(mats, perm, t, c, norm)["v15"]
        nets["availability"] = fit_baseline(
            quality, y, t, c, np.full(quality.shape[1], np.sqrt(quality.shape[1]))
        )
        for k, d in nets.items():
            p = out / f"{fold}-{k}.npz"
            if not check:
                np.savez(p, **d)
            h = digest(p)
            old = load_verified(out, p.name, h)
            if set(old) != set(d) or any(not np.array_equal(old[k], d[k]) for k in d):
                raise ValueError("refit mismatch")
            stamp["weights"][p.name] = h
        stamp["splits"].append(
            {"fit": t.tolist(), "cal": c.tolist(), "eval": v.tolist()}
        )
        nets = get_nets(out, fold, stamp)
        for i in v:
            k = rows[i]["key"]
            r = classify(nets, data[i], quality[i])
            pred[k] = serial(rows[i]["samples"], [r])
        for i in v[::-1]:
            r = classify(nets, data[i], quality[i])
            if pred[rows[i]["key"]] != serial(rows[i]["samples"], [r]):
                raise ValueError("order drift")
        print("fold", fold, len(t), len(c), len(v), flush=True)
    # No baseline output is accessed before training and prediction finish.
    ref = verified_json(root / "report14.json", ARCHIVE)["clips"]
    b = verified_json(root / "r14/direction/seal.json", DIRECTION)
    f = verified_json(root / "r14/direction/pred.json", b["predictions"])
    for c, r, k, d in zip(rows, ref, f["keys"], f["scores"]["forward"], strict=True):
        if not c["key"] == k == r["key"]:
            raise ValueError("order changed")
        pred[k]["scores"].update({"v14": r["scores"]["v14"], "v14d": d})
    save(out / "pred.json", pred)
    stamp["pred"] = digest(out / "pred.json")
    save(out / "seal.json", stamp)
    print("sealed", digest(out / "seal.json"), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
