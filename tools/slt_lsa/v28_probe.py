"""Within-clip counterfactual interventions on observed hand slots only."""

from pathlib import Path

import numpy as np

from .v15_text_score import read
from .v21_data import save
from .v24_motion import block
from .v26_data import verify
from .v28_confirm import Search
from .v28_data import streams

REF = "8aef01577b0acba0a3d44e98412492d3de9fe4ff574ccf8104d9a5c75ecead93"
COLUMNS = {"wrist": slice(76, 78), "digits": slice(78, 118), "both": slice(76, 118)}


def edit(x, ix, part, op):
    ix = np.asarray(ix)
    verify(len(ix) > 0)
    h = COLUMNS[part]
    z = x.copy()
    if op == "reverse":
        order = ix[::-1]
    elif op == "shuffle":
        order = np.random.default_rng(2829).permutation(ix)
    elif op == "freeze":
        order = np.full(len(ix), ix[len(ix) // 2])
    else:
        raise ValueError(op)
    z[ix, h] = x[order, h]
    verify(
        np.array_equal(z[:, 404:], x[:, 404:])
        and np.array_equal(block(z)[:, 1, -1], block(x)[:, 1, -1])
    )
    return z


def run(root):
    reference = read(root / "r28/confirmation.json", REF)
    pair = streams(root, "na3")
    ok = [block(x)[:, 1, -1] > 0 for x in pair]
    search = Search(root)
    base = search(pair)
    verify(base == reference["original"] and len(base) == 1)
    records = []
    for v in reference["edits"][0]:
        a, b = v["span"]
        ix = [np.flatnonzero(m[a // 2 : b // 2]) + a // 2 for m in ok]
        row = {"span": [a, b], "observed": [len(i) for i in ix], "edits": {}}
        for part in COLUMNS:
            for op in ("freeze", "reverse", "shuffle"):
                adjusted = [edit(x, i, part, op) for x, i in zip(pair, ix, strict=True)]
                row["edits"][part + "_" + op] = search(adjusted)
        records.append(row)
    print(
        save(
            root / "r28/probe.json",
            {"ref": REF, "base": base, "records": records, "release": False},
        )
    )
    for name in records[0]["edits"]:
        print(
            name,
            records[0]["edits"][name] == base,
            sum(v["edits"][name] == base for v in records[1:]),
        )


if __name__ == "__main__":
    run(Path("."))
