"""Intervene after interpolation and before temporal scoring. No query texts here."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v29 import restore
from .v29_data import STUDY, TEST, UNSEEN, data
from .v29_model import decide as a_call
from .v29_motion import FIT, OPEN, restore_b
from .v29_motion import decide as b_call
from .v29_observed import FIT_B, OPEN_B, Viewed, restore_c
from .v29_observed import decide as c_call

FIT_C = "6a7fe2c41e7251325cb8e423119eaf9e26596b934f0a921eaf511216334794d7"
OPEN_C = "85d3d8dfe4f0ea8461a8cd909010afb883180c03c1f756be29654fa04c1aca64"


def active(x, a, b):
    p, f, m = x.hands[1]
    d = np.hstack((p[a:b] / 0.4, f[a:b] / 1.6))
    return float(np.linalg.norm(np.diff(d, axis=0))), float(m[a:b].mean())


def other(x, span):
    a, b = span
    w = b - a
    energy, visible = active(x, a, b)
    options = []
    for j in range(len(x) - w + 1):
        if j < b and j + w > a:
            continue
        e, v = active(x, j, j + w)
        options.append((abs(v - visible) > 0.25, abs(e - energy), j))
    j = min(options)[2]
    return [j, j + w]


def translate(y, n):
    if len(y) == n:
        return y.copy()
    q = np.linspace(0, len(y) - 1, n)
    return np.stack([np.interp(q, np.arange(len(z)), z) for z in y.T], axis=1)


def change(x, span, d, donor, kind):
    y = deepcopy(x)
    a, b = span
    c, e = donor
    selected = [0, 1] if kind == "drop_prefix" else [1]
    for side in selected:
        for i in (0, 1):
            part = y.hands[side][i][a:b]
            src = translate(d.hands[side][i][c:e], b - a)
            if kind == "reverse":
                part[:] = part[::-1].copy()
            elif kind == "shuffle":
                part[:] = part[np.random.default_rng(2901).permutation(b - a)]
            elif kind == "flat":
                part[:] = part.mean(0)
            elif kind == "drop_prefix":
                part[:] = 0
            elif kind == "paste":
                part[:] = src
            elif kind == "mean":
                part[:] += src.mean(0) - part.mean(0)
            elif kind in ("motion", "wrist", "digits"):
                if kind == "motion" or i == int(kind == "digits"):
                    part[:] = part.mean(0) + src - src.mean(0)
            else:
                raise ValueError(kind)
            if kind not in ("drop_prefix", "paste", "mean"):
                verify(np.allclose(part.mean(0), x.hands[side][i][a:b].mean(0)))
        verify(np.array_equal(y.hands[side][2], x.hands[side][2]))
    return y


def models(root):
    for stamp, op, reader, fn, name, keys in [
        (FIT, OPEN, restore, a_call, "open", ("A", "dev_joint", "dev_change")),
        (FIT_B, OPEN_B, restore_b, b_call, "open_b", ("B",)),
        (FIT_C, OPEN_C, restore_c, c_call, "open_c", ("C", "history")),
    ]:
        orig = read(root / f"r29/{name}.json", op)
        verify(orig["fit"] == stamp)
        for k, m in reader(root, stamp):
            if k in keys:
                yield (
                    k,
                    fn,
                    m,
                    orig["pred"][k],
                    STUDY if k.startswith("dev") or k == "history" else TEST,
                )


def intervene(ks, bank, base, fn, m):
    out = {}
    for key, don in (ks, ks[::-1]):
        rows = []
        for i in range(2):
            x = Viewed(bank[key][i][:75])
            d = Viewed(bank[don][i][:75])
            loc = base[key + "_first"][1 - i]
            src = base[don + "_first"][1 - i]
            a = loc["span"]
            b = src["span"]
            u = other(x, a)
            v = other(d, b)
            actual = fn(*m, x)
            verify(actual == base[key + "_first"][i])
            tests = {
                k: change(x, a, d, b, k)
                for k in (
                    "reverse",
                    "shuffle",
                    "flat",
                    "paste",
                    "motion",
                    "wrist",
                    "digits",
                    "mean",
                )
            }
            tests.update(
                {
                    "control": change(x, u, d, b, "motion"),
                    "control_paste": change(x, u, d, b, "paste"),
                    "off_donor": change(x, a, d, v, "motion"),
                    "off_both": change(x, u, d, v, "motion"),
                    "reverse_elsewhere": change(x, u, d, v, "reverse"),
                    "drop_prefix": change(x, loc["welcome"], d, b, "drop_prefix"),
                }
            )
            results = {k: fn(*m, y) for k, y in tests.items()}
            rows.append(
                {
                    "located": a,
                    "donor": b,
                    "control": u,
                    "donor_control": v,
                    "activity": [active(x, *a), active(x, *u)],
                    "original": actual,
                    "effects": results,
                }
            )
        out[key] = rows
    return out


def scan(root, name, fn, m, keys):
    out = {}
    for k, p in data(root, keys + UNSEEN).items():
        windows = {}
        for a in range(75, min(map(len, p)) - 74, 50):
            ps = [fn(*m, Viewed(x[a : a + 75])) for x in p]
            windows[str(2 * a)] = [v["said"] for v in ps]
        out[k] = {"duration": sum(map(len, p)) / 25, "calls": windows}
    return save(root / f"r29/scan_{name}.json", out)


def run(root):
    bank = data(root, TEST + STUDY)
    return save(
        root / "r29/probes.json",
        {
            name: intervene(ks, bank, base, fn, m)
            for name, fn, m, base, ks in models(root)
        },
    )


if __name__ == "__main__":
    import sys

    root = Path(".")
    if len(sys.argv) == 1:
        print(run(root))
    else:
        for k, fn, m, base, ks in models(root):
            if k in sys.argv[1:]:
                print(k, scan(root, k, fn, m, ks))
