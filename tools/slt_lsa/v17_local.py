"""V17-L. Train a distribution over the entire track, without proposal intervals at test time."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_train import configure
from .v14_local import windows
from .v17_features import features
from .v17_infer import approved_views, checked_weights, local_pose
from .v17_score import stats
from .v17_train import PLAN, RULE, SEEDS, cohort, pose, readnet

LOCAL = "273fe97f32040ec001f0a309153f69d62fa1a339a6803b5b25748b2ce99cbe23"


def context(x, center, scale):
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("invalid emission")
    z = np.clip((x.astype(float) - center) / scale, -4, 4) / np.sqrt(x.shape[1])
    pos = np.arange(len(z))
    w = np.maximum(3 - abs(pos[:, None] - pos), 0)
    return (w @ z) / w.sum(1, keepdims=True)


def target(grid, span):
    ix = np.asarray(grid) + 12
    ok = (ix >= span[0]) & (ix < span[1])
    if not ok.any():
        raise ValueError("empty target")
    return ok / ok.sum()


def loss(w, examples):
    value = 0.01 * (w @ w)
    gradient = 0.02 * w
    for x, y in examples:
        z = x @ w
        b = logsumexp(z)
        value += (b - y @ z) / len(examples)
        gradient += x.T @ (np.exp(z - b) - y) / len(examples)
    return value, gradient


def predict(root, out):
    configure()
    if digest(RULE.with_name("SLT_V17_LOCAL.md")) != LOCAL:
        raise ValueError("changed design")
    cards = checked_weights(root, out)
    rows = cohort(root)["clips"]
    ref = verified_json(root / "refs17/plan.json", PLAN)["train"]["neg"]
    refs = {c["key"]: c for c in ref}
    trained = []

    def matrix(c, dev=False):
        p = pose(root, c, dev)
        perm = np.random.default_rng(17020 + len(p)).permutation(p)
        return {"archive": features(p), "shuffle": features(perm)}

    data = {c["key"]: matrix(c) for c in rows}
    report = []
    for j, card in enumerate(cards):
        net = readnet(out / f"{j}-stable-{SEEDS[0]}.safetensors")
        mu = net.center.numpy().astype(float)
        sd = net.scale.numpy().astype(float)
        examples = []
        for i in card["train"]:
            c = rows[i]
            k = c["key"]
            if k in refs:
                examples.append(
                    (
                        context(data[k]["archive"], mu, sd),
                        target(windows(c["samples"]), refs[k]["target_span"]),
                    )
                )
        if not examples:
            raise ValueError("no local training data")
        fit = minimize(
            loss,
            np.zeros(len(mu)),
            args=(examples,),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 300},
        )
        if not fit.success or not np.isfinite(fit.x).all():
            raise ValueError("failed optimization")
        trained.append((mu, sd, fit.x))
        report.append(
            {"fold": j, "n": len(examples), "loss": float(fit.fun), "w": fit.x.tolist()}
        )
    save(out / "local_weights.json", report)
    pred = {}
    for dev, tag in enumerate(["train", "dev"]):
        packet = {}
        panel = cohort(root, dev)["clips"]
        if dev:
            approved = approved_views(root, True)
        for c in panel:
            k = c["key"]
            inputs = matrix(c, True) if dev else data[k]
            if dev:
                inputs["mp4"] = features(local_pose(root, c, True, approved))
            models = trained if dev else [trained[c["fold"]]]
            packet[k] = {"starts": windows(c["samples"])}
            for mode, x in inputs.items():
                packet[k][mode] = np.mean(
                    [context(x, m, s) @ v for m, s, v in models], 0
                ).tolist()
        pred[tag] = packet
    f = out / "local_pred.json"
    save(f, pred)
    save(
        out / "local_seal.json",
        {
            "local": LOCAL,
            "weights": digest(out / "local_weights.json"),
            "pred": digest(f),
            "code": digest(Path(__file__)),
            "release": False,
        },
    )


def evaluate(root, out):
    seal = verified_json(out / "local_seal.json", digest(out / "local_seal.json"))
    if (
        seal["code"] != digest(Path(__file__))
        or seal["local"] != LOCAL
        or seal["weights"] != digest(out / "local_weights.json")
        or seal["release"]
    ):
        raise ValueError("invalid seal")
    pred = verified_json(out / "local_pred.json", seal["pred"])
    plan = verified_json(root / "refs17/plan.json", PLAN)
    results = {}
    for tag in ["train", "dev"]:
        ss = verified_json(
            out / (tag + "_seal.json"), digest(out / (tag + "_seal.json"))
        )
        base = verified_json(out / (tag + ".json"), ss["pred"])
        for route in ["archive", "mp4"] if tag == "dev" else ["archive"]:
            cases = plan[tag]["neg"]
            rows = []
            for c in cases:
                key = c["key"]
                packet = pred[tag][key]
                old = base[key][route]["stable"]
                grid = np.array(packet["starts"]) + 12
                hit = (grid >= c["target_span"][0]) & (grid < c["target_span"][1])
                before = c["target"][0] < c["control"][0]
                pos = old["margin"][0] > 0
                z = {
                    "local": int(hit[np.argmax(packet[route])]),
                    "prior": int(hit[np.argmax(np.array(old["curve"])[:, 0])]),
                    "uniform": float(hit.mean()),
                    "central": int(hit[np.argmin(abs(grid - c["samples"] / 2))]),
                    "positive": int(pos),
                    "first": int(before),
                }
                if route == "archive":
                    z["shuffle"] = int(hit[np.argmax(packet["shuffle"])])
                rows.append(z)
            g = [c["group"] for c in cases]
            scores = {k: np.array([r[k] for r in rows]) for k in rows[0]}
            local = scores["local"]
            d = {
                k: stats(v, g)
                for k, v in scores.items()
                if k not in ("first", "positive")
            }
            comparisons = {k: stats(local - scores[k], g) for k in d if k != "local"}
            orders = [local[scores["first"] == i] for i in (1, 0)]
            both = {k: int(scores[k] @ scores["positive"]) for k in ("local", "prior")}
            ok = (
                tag == "train"
                and comparisons["prior"]["mean"] >= 0.10
                and all(v["interval"][0] > 0 for v in comparisons.values())
                and all(len(a) > 0 and np.mean(a) > 0.50 for a in orders)
                and both["local"] > both["prior"]
            )
            results[tag + "_" + route] = {
                "scores": d,
                "comparison": comparisons,
                "both": both,
                "orders": [[int(v.sum()), len(v)] for v in orders],
                "passes": bool(ok),
            }
            print(
                tag,
                route,
                {k: round(v["mean"], 3) for k, v in d.items()},
                both,
                bool(ok),
            )
    save(out / "local_metrics.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--score", action="store_true")
    opt = p.parse_args()
    (evaluate if opt.score else predict)(opt.root, opt.out)
