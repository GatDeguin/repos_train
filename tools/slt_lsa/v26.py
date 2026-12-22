"""Crossed held-combination study. Private research command, never connected to live captions."""

import argparse
from pathlib import Path

import numpy as np

from . import v23_text as language
from . import v25 as parent
from . import v25_train as train
from . import v26_model as model
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v26_data import DOC, OLD, ROUTES, SCORE, TASK, inputs, verify

BASES = ("motion", "unordered", "duration", "mask", "frequency", "permuted")


def frozen(root):
    # Reuse the exact frozen V25 network, including its visual lexical lift.
    from . import v25_local as loc
    from .v25_sequence import PARENT

    receipt = read(root / "r25/seal.json", PARENT)
    lock = read(root / "r25/lock.json", receipt["lock"])
    tr = read(root / "r25/train.json", lock["trained"])
    d = root / "r25/spanish"
    verify(
        digest(d / "config.json") == tr["config"]
        and digest(d / "state.npz") == tr["weights"]
    )
    old = language.load(d)
    t, z, *_ = train.intake(root)
    unit = loc.Unit(z, t["units"])
    nets = train.nets(root / "r24/weights.safetensors")

    def infer(x):
        pred, _ = parent.evidence(nets, x)
        n = train.decision(pred, tr["floor"])
        w = unit.predict(x, pred["M"]["span"][0] + 4)[0]
        return parent.lexical(old, old.estimate(x), n, w)

    return infer


def fit(root, out, t, x, length):
    out.mkdir(exist_ok=True, parents=True)
    grid = t["grid"]
    attrs = [(x[k], length[k], w) for k, w in t["support"].items()]
    receipt = {
        "contract": DOC,
        "task": TASK,
        "score": SCORE,
        "parent": OLD,
        "folds": {},
        "release": False,
    }
    ready = {}
    for fold in range(3):
        fitkeys = sorted(k for k, d in grid.items() if d["fold"] != fold)
        testkeys = sorted(set(grid) - set(fitkeys))
        verify(len(fitkeys) == 6 and len(testkeys) == 3)
        examples = [(x[k], length[k], grid[k]["ref"]) for k in fitkeys]
        folder = out / f"fold{fold}"
        path = folder / "spanish"
        if not (path / "config.json").exists():
            language.fit([e[0] for e in examples], [e[2] for e in examples], path)
        dec = language.load(path)
        report = {
            "train": fitkeys,
            "held": testkeys,
            "free_model": digest(path / "state.npz"),
            "free_config": digest(path / "config.json"),
            "readers": {},
        }
        configs = {}
        for kind in BASES:
            if kind == "permuted":

                def reassign(seq):
                    order = np.random.default_rng(2602).permutation(len(seq))
                    return [
                        (row[0], row[1], seq[j][-1])
                        for row, j in zip(seq, order, strict=True)
                    ]

                learner = model.Reader(reassign(examples), reassign(attrs))
            else:
                learner = model.Reader(examples, attrs, kind)
            voc, arrays = learner.state()
            report["readers"][kind] = {
                "voc": voc,
                "weights": train.write_arrays(folder / (kind + ".safetensors"), arrays),
            }
            configs[kind] = learner
        ready[fold] = (dec, configs, testkeys)
        receipt["folds"][fold] = report
    aux = {}
    for kind in ("motion", "unordered", "duration", "mask"):
        m = model.Regression(
            [model.describe(a, kind, b) for a, b, _ in attrs],
            [[w] for _, _, w in attrs],
        )
        aux[kind] = m
        receipt[kind] = train.write_arrays(out / (kind + ".safetensors"), m.arrays())
    lock = save(out / "lock.json", receipt)
    return ready, aux, lock


def predict(x, dec, configs, old, aux, frames):
    r = {"old": old(x), "refit": dec.generate(dec.estimate(x))}
    predictions = {
        k: m.predict(x, frames if k == "duration" else None) for k, m in configs.items()
    }
    r.update({k: q["free"] for k, q in predictions.items() if k != "motion"})
    r.update({w: predictions["motion"][w] for w in ("free", "six", "composed")})
    trans = {
        k: q.score(model.describe(x, k, frames if k == "duration" else None))[0]
        for k, q in aux.items()
    }
    r["transfer"] = " ".join(
        [model.winner(predictions["motion"]["prefix"]), model.winner(trans["motion"])]
    )
    return r, predictions, trans


def repeated(task, xs, length):
    labels = task["repeat"]
    z = {}
    for q in labels:
        ids = sorted(set(labels) - {q})
        z[q] = {tag: {} for tag in ROUTES}
        for kind in ("motion", "unordered", "duration", "mask", "frequency"):
            r = model.Regression(
                [model.describe(xs["fixed"][k], kind, length[k]) for k in ids],
                [[labels[k]] for k in ids],
            )
            for tag, x in xs.items():
                for name, seq in [
                    ("real", x[q]),
                    ("static", np.repeat(x[q][16:17], 32, 0)),
                    ("shuffled", x[q][np.random.default_rng(2601).permutation(32)]),
                ]:
                    if kind != "motion" and name != "real":
                        continue
                    v = r.score(model.describe(seq, kind, length[q]))[0]
                    z[q][tag][kind if name == "real" else name] = model.winner(v)
    return z


def run(root, out):
    task, xs, length = inputs(root)
    old = frozen(root)
    ready, aux, lock = fit(root, out, task, xs["fixed"], length)
    print("lock", lock, flush=True)
    text = {}
    traces = {}
    neg = {}
    idx = {}
    for fold, (dec, configs, keys) in ready.items():
        m = configs["motion"]
        for k in keys:
            info = model.locate(xs["fixed"][k], m)
            traces[k] = {}
            idx[k] = info
            for tag, x in xs.items():
                seq = x[k]
                hyp, pred, trans = predict(seq, dec, configs, old, aux, length[k])
                variants = model.probes(seq, info)
                controls = {name: m.predict(z) for name, z in variants.items()}
                hyp.update({name: q["free"] for name, q in controls.items()})
                hyp.update(
                    {"closed_" + name: q["composed"] for name, q in controls.items()}
                )
                traces[k][tag] = {"base": pred, "transfer": trans, "controls": controls}
                for name, s in hyp.items():
                    text.setdefault(name, {}).setdefault(k, {})[tag] = s
        # Replay in reversed and interleaved order. The callable has no frame number or ID.
        for route in reversed(ROUTES):
            for k in keys[::-1]:
                s = xs[route][k]
                r, prd, scores = predict(s, dec, configs, old, aux, length[k])
                verify(
                    all(text[name][k][route] == w for name, w in r.items())
                    and traces[k][route]["base"] == prd
                    and traces[k][route]["transfer"] == scores,
                    "batch dependence",
                )
        # No negative contributes a training vector. Count each control once per fold.
        neg[fold] = {
            k: {tag: m.predict(x[k]) for tag, x in xs.items()} for k in task["negative"]
        }
        print("fold sealed", fold, flush=True)
    repeat = repeated(task, xs, length)
    rec = {
        k: save(out / (k + ".json"), v)
        for k, v in [
            ("text", text),
            ("trace", traces),
            ("localized", idx),
            ("negative", neg),
            ("repeat", repeat),
        ]
    }
    seal = save(out / "seal.json", {"lock": lock, "release": False, "records": rec})
    print("sealed", seal, rec["text"], flush=True)
    # Attach reference words for the private viewer only after the hypotheses are sealed.
    view = {}
    for k, row in task["grid"].items():
        view[k] = {}
        for tag in ROUTES:
            v = {
                "gold": row["ref"],
                "scores": traces[k][tag]["base"]["motion"]["scores"],
                "mask_span": idx[k]["mask_span"],
                "mask_control": idx[k]["mask_control"],
            }
            v.update(
                {
                    name: text[name][k][tag]
                    for name in ("old", "free", "composed", "six", "transfer", "refit")
                }
            )
            v.update(
                {name: q["composed"] for name, q in traces[k][tag]["controls"].items()}
            )
            view[k][tag] = v
    print("view", save(out / "view.json", view))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["replay", "guard"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r26"))
    a = p.parse_args()
    if a.action == "replay":
        run(a.root, a.out)
    else:
        from .v26_guard import guard

        guard(a.root, a.out)


if __name__ == "__main__":
    main()
