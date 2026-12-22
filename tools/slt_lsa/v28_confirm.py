"""Corroborate the inverse search by independent scoring of centered temporal changes."""

import argparse
from pathlib import Path

import numpy as np

from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v27_context import channels
from .v28 import alter, model_input, restore, summary
from .v28_data import streams
from .v28_tasks import NEW

MODELS = "4fb911aaa80a610656c2d77425cb3228eea21eee7d2991c6f25322a2f6744106"
DEVHASH = "92e6d0fd070c9c1888ec2eb2bb48837a6f770115d4b1e9842f1eb323f6e01a27"


def consensus(a, b):
    return [
        p
        for p in a
        if any(
            p["label"] == q["label"] and abs(sum(p["span"]) - sum(q["span"])) <= 40
            for q in b
        )
    ]


class Search:
    def __init__(self, root):
        lock = read(root / "r28/models.json", MODELS)["tasks"]
        self.bank = []
        for kind in ("joint", "change"):
            k = "inverse_" + kind
            self.bank.append((kind, restore(root, k, lock[k]), lock[k]["cut"]))

    def __call__(self, pair):
        detections = [
            summary(model_input(pair, kind), pattern, cut)[0]
            for kind, pattern, cut in self.bank
        ]
        return consensus(*detections)


def activity(pair):
    out = []
    for x in pair:
        a, f, _ = channels(x, 1)
        out.append(
            np.column_stack(
                [np.linalg.norm(np.diff(z, axis=0), axis=1) for z in [a, f]]
            )
        )
    return (out[0][: min(map(len, out))] + out[1][: min(map(len, out))]) / 2


def intervene(pair, a, b, method):
    verify(a % 2 == b % 2 == 0)
    start, stop = a // 2, b // 2
    order = np.arange(start, stop)
    if method == "shuffle":
        order = np.random.default_rng(2829).permutation(order)
    elif method == "freeze":
        order[:] = (start + stop) // 2
    elif method == "reverse":
        order = order[::-1]
    else:
        raise ValueError(method)
    result = []
    for x in pair:
        z = x.copy()
        z[start:stop] = x[order]
        result.append(z)
    return result


def probes(search, pair, event):
    a, b = event["span"]
    energy = activity(pair)
    n = (b - a) // 2

    def feat(i):
        return energy[i : i + n - 1].sum(0)

    target = feat(a // 2)
    candidates = [
        i
        for i in range(0, len(energy) - n, 2)
        if i + n + 10 <= a // 2 or i >= b // 2 + 10
    ]
    rank = sorted(
        candidates,
        key=lambda i: np.linalg.norm((feat(i) - target) / np.maximum(target, 0.001)),
    )
    chosen = [a // 2]
    for j in rank:
        if all(abs(i - j) >= n for i in chosen):
            chosen.append(j)
        if len(chosen) == 11:
            break
    results = []
    for i in chosen:
        u, v = 2 * i, 2 * (i + n)
        rec = {"span": [u, v], "travel": feat(i).tolist()}
        for op in ("shuffle", "freeze", "reverse"):
            rec[op] = search(intervene(pair, u, v, op))
        results.append(rec)
    return results


def run(root, testhash=None):
    search = Search(root)
    data = read(root / "r28/narrative.json", DEVHASH)["results"]
    pair = streams(root, "na3")
    original = search(pair)
    verify(
        original
        == [
            {k: v for k, v in p.items() if k != "match"}
            for p in consensus(
                *[
                    data[f"inverse_{t}"]["scans"]["na3"]["events"]
                    for t in ("joint", "change")
                ]
            )
        ]
    )
    control = {
        op: search(alter(pair, op)) for op in ("blank", "shuffle", "reverse", "static")
    }
    print(
        save(
            root / "r28/confirmation.json",
            {
                "reference": DEVHASH,
                "original": original,
                "edits": [probes(search, pair, p) for p in original],
                "controls": control,
                "release": False,
            },
        )
    )
    if testhash:
        test = read(root / "r28/external.json", testhash)
        verify(test["models"] == MODELS)
        external = {}
        for k in NEW:
            matches = consensus(
                *[
                    test["results"][f"inverse_{kind}"]["scans"][k]["events"]
                    for kind in ("joint", "change")
                ]
            )
            external[k] = search(streams(root, k))
            verify(
                external[k]
                == [{a: b for a, b in e.items() if a != "match"} for e in matches]
            )
        print(
            save(
                root / "r28/rejection.json",
                {"test": testhash, "matches": external, "release": False},
            ),
            sum(map(len, external.values())),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test")
    run(Path("."), p.parse_args().test)
