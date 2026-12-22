"""Development-only variant. Compare shape and trajectory separately in the second half."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import ROUTES, verify
from .v27 import transform
from .v27_context import DATA, Dictionary, context, locate, sentence, windows
from .v27_probe import alterations
from .v27b import HELD, fit, inputs, split

PARENT = "ab7cdb811d3b40230a5707dbfde0093860bbdc4c1e45c440d2cbcd852220f528"
CHANNELS = {
    "factor": [0.14, 0.21, 0.34, 0.31],
    "factor_shape": [0.0, 0.0, 1.0, 0.0],
    "factor_motion": [0.0, 0.5, 0.0, 0.5],
}


class Separate(Dictionary):
    def __init__(self, examples, kind):
        super().__init__(examples)
        self.weight = np.array(CHANNELS[kind])

    def lookup(self, x, role):
        q, spans, ok = windows(x, [8, 12, 16], self.side)
        keep = spans[:, 0] >= (16 if role == "a" else 0)
        answer = {}
        for j, (table, addresses, valid) in self.ref.items():
            miss = 0.85 * (2 - ok[keep, None] - valid[None, :])
            sim = np.stack(
                [
                    np.exp(-cdist(p[keep], u, "sqeuclidean") / s - miss)
                    for p, u, s in zip(q, table, self.scales, strict=True)
                ]
            )
            # Same query window, unconstrained time lag across training channels.
            peak = sim.max(2)
            vote = self.weight @ peak
            i = int(vote.argmax())
            answer[j] = {
                "similarity": float(vote.mean()),
                "query": spans[keep][i].tolist(),
                "reference": addresses[sim[:, i, :].argmax(1)].tolist(),
                "components": peak.mean(1).tolist(),
            }
        return answer


def run(root, out):
    prior = out / "context"
    prev = read(prior / "seal.json", PARENT)
    lock = read(prior / "lock.json", prev["lock"])
    rows, x, d = inputs(root)
    train, query = split(rows, HELD)
    verify(train == lock["train"] and query == lock["query"] and lock["data"] == DATA)
    m, _ = fit(rows, train, x, d, out / "fresh" / "-".join(HELD))
    refs, n = context(root, rows, train)
    verify(
        write_arrays(
            prior / "dictionary.safetensors",
            {f"prototype{j}": v for j, v in refs.items()},
        )
        == lock["weights"]
    )
    banks = {k: Separate(refs, k) for k in CHANNELS}
    banks["literal"] = Separate({k: v[: n[k]] for k, v in refs.items()}, "factor")
    folder = out / "factor"
    folder.mkdir(exist_ok=True)
    h = save(
        folder / "lock.json",
        {
            "parent": PARENT,
            "development": True,
            "train": train,
            "query": query,
            "channels": CHANNELS,
            "release": False,
        },
    )

    def infer(t, kind="factor"):
        return sentence(
            m.call(t), m, banks.get(kind, banks["factor"]), t, kind == "factor_wide"
        )

    pred = {}
    trace = {}
    tests = {}
    spans = {}
    for k in query:
        trace[k] = {}
        for tag in ROUTES:
            t = x[tag][k]
            arr = trace[k][tag] = {z: infer(t, z) for z in [*banks, "factor_wide"]}
            arr.update({kind: infer(u) for kind, u in transform(t).items()})
            for kind, pr in arr.items():
                pred.setdefault(kind, {}).setdefault(k, {})[tag] = pr["said"]
    for k in query[::-1]:
        for tag in ROUTES[::-1]:
            verify(infer(x[tag][k]) == trace[k][tag]["factor"])
    for k in query:
        if rows[k]["job"] != "a":
            continue
        u = spans[k] = locate(x["fixed"][k], trace[k]["fixed"]["factor"])
        tests[k] = {}
        for tag in ROUTES:
            tests[k][tag] = {
                "real": trace[k][tag]["factor"],
                **{op: infer(z) for op, z in alterations(x[tag][k], u)},
            }
    fields = {
        a: save(folder / (a + ".json"), data)
        for a, data in [
            ("pred", pred),
            ("trace", trace),
            ("spans", spans),
            ("probe", {"tests": tests}),
        ]
    }
    print(
        save(
            folder / "seal.json",
            {"lock": h, "records": fields, "release": False, "development": True},
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r27"))
    a = p.parse_args()
    run(a.root, a.out)
