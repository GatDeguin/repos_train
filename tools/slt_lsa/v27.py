"""Frozen recognition of recurring complete messages, with off-domain rejection."""

import argparse
from pathlib import Path

import numpy as np

from .v21_data import save
from .v25_train import write_arrays
from .v26_data import ROUTES, verify
from .v27_data import DATA, HELD, PROTOCOL, SCORE, inputs, split
from .v27_model import Translator

KINDS = ["motion", "duration", "mask", "unordered", "permuted", "align"]


def fit(rows, train, views, seconds):
    xs = [views["fixed"][i] for i in train]
    times = [seconds[k] for k in train]
    sources = [rows[k]["group"] for k in train]
    models = {}
    for kind in KINDS:
        ids = (
            np.random.default_rng(2702).permutation(train)
            if kind == "permuted"
            else train
        )
        models[kind] = Translator(
            xs,
            times,
            [rows[k]["text"] for k in ids],
            [rows[k]["job"] for k in ids],
            sources,
            "motion" if kind == "permuted" else kind,
        )
    return models


def transform(x):
    return {
        "static": np.repeat(x[16:17], 32, 0),
        "reverse": x[::-1].copy(),
        "mix": x[np.random.default_rng(2701).permutation(32)],
        "blank": np.zeros_like(x),
    }


def classify(models, x, secs):
    z = {k: m.predict(x, secs if k == "duration" else None) for k, m in models.items()}
    a = z["align"]
    v = {k: z[k]["words"] if z[k]["open"] else "" for k in KINDS}
    v["words"] = v.pop("motion")
    v["always"] = a["words"]
    v["memory"] = a["nearest"] if a["open"] else ""
    v["prior"] = a["words"] if a["direct"] else ""
    for k, b in transform(x).items():
        z[k] = models["align"].predict(b)
        v[k] = z[k]["words"] if z[k]["open"] else ""
    return v, z


def run(root, out, bank):
    rows, x, d, _ = inputs(root, bank)
    out.mkdir(exist_ok=True, parents=True)
    records = {}
    ready = []
    for held in HELD[bank]:
        train, query = split(rows, held)
        models = fit(rows, train, x, d)
        meta = {}
        name = "-".join(held)
        path = out / name
        path.mkdir(exist_ok=True)
        for kind, m in models.items():
            cfg, weights = m.state()
            meta[kind] = {
                "cfg": cfg,
                "sha": write_arrays(path / (kind + ".safetensors"), weights),
            }
        if bank == "apn":
            from .v27_apn import Compose

            composer = Compose([x["fixed"][k] for k in train], [rows[k] for k in train])
            meta["compose"] = composer.receipt()
        else:
            composer = None
        records[name] = {"train": train, "query": query, "models": meta}
        ready.append((models, composer, query))
    lock = save(
        out / "lock.json",
        {
            "data": DATA[bank],
            "protocol": PROTOCOL,
            "folds": records,
            "release": False,
            "score": SCORE,
        },
    )
    print("lock", lock, flush=True)
    pred = {}
    trace = {}
    for models, composer, query in ready:
        for k in query:
            trace[k] = {}
            for tag in ROUTES:
                t = x[tag][k]
                hyps, detail = classify(models, t, d[k])
                if composer is not None:
                    more, log = composer.predict(t, detail)
                    hyps.update(more)
                    detail["compose"] = log
                for label, s in hyps.items():
                    pred.setdefault(label, {}).setdefault(k, {})[tag] = s
                trace[k][tag] = detail
        for k in query[::-1]:
            for tag in ROUTES[::-1]:
                t = x[tag][k]
                pr = models["align"].predict(t)
                verify(pr == trace[k][tag]["align"])
                if composer is not None:
                    check, _ = composer.predict(t, {"align": pr}, only=True)
                    verify(check["compose"] == pred["compose"][k][tag])
    fields = {
        name: save(out / (name + ".json"), data)
        for name, data in [("pred", pred), ("trace", trace)]
    }
    print(
        "seal",
        save(out / "seal.json", {"records": fields, "lock": lock, "release": False}),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["cn", "apn", "guard"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r27"))
    a = p.parse_args()
    if a.command == "guard":
        from .v27_guard import guard

        guard(a.root, a.out)
    else:
        run(a.root, a.out if a.command == "cn" else a.out / "apn", a.command)


if __name__ == "__main__":
    main()
