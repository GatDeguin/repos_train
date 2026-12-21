"""V12-D. Rank new lexical edges by composing independently learned endpoints."""

import time
from collections import Counter, defaultdict

import numpy as np
from safetensors.numpy import load_file

from .corpus import sha
from .transfer import digest
from .v6_data import seconds
from .v6_score import load
from .v9_data import save
from .v10_within import pair_indices
from .v11_text_score import overlap
from .v12_joint import ROLES, edges, response, ridge
from .v12_train import PROTOCOL, parser, sources

CONTRACT = PROTOCOL.with_name("SLT_V12_COMPOSE.md")
MODES = ("real", "availability", "permuted", "prior")


def endpoint_fit(ref, ep):
    groups = defaultdict(set)
    known = set()
    rows = []
    for seq, g in zip(ref, ep, strict=True):
        row = set()
        for w, r, h in edges(seq):
            row.update([(r, 0, w), (r, 1, h)])
            known.add((w, r, h))
        for tag in row:
            groups[tag].add(g)
        rows.append(row)
    tags = sorted(k for k, v in groups.items() if len(v) >= 2)
    index = {e: j for j, e in enumerate(tags)}
    y = np.zeros((len(rows), len(tags)), dtype=float)
    for i, row in enumerate(rows):
        for e in row:
            if e in index:
                y[i, index[e]] = 1
    return tags, known, y


def best(left, right, a, b, r, known):
    # Descending marginal scores give a rigorous bound on the rest of the grid.
    winner = None
    order = np.argsort(-b, kind="stable")
    if not len(order):
        return None
    for i in np.argsort(-a, kind="stable"):
        if winner and a[i] + b[order[0]] < winner[0]:
            break
        for j in order:
            q = (left[i], r, right[j])
            if q[0] == q[2] or q in known:
                continue
            value = a[i] + b[j]
            if (
                winner is None
                or value > winner[0]
                or (value == winner[0] and q < winner[1])
            ):
                winner = (value, q)
            break
    return list(winner[1]) if winner else None


def proposals(tags, known, z, b=None):
    if b is None:
        b = z
    out = [[] for _ in range(len(z))]
    for r in sorted(ROLES):
        i, j = ([n for n, t in enumerate(tags) if t[:2] == (r, s)] for s in range(2))
        left = [tags[p][2] for p in i]
        right = [tags[p][2] for p in j]
        for row, a, y in zip(out, z[:, i], b[:, j], strict=True):
            hit = best(left, right, a, y, r, known)
            if hit:
                row.append(hit)
    return out


def split_data(a, j):
    rows, keys, ep, f, ids = sources(a)
    train, test = ids[f[ids] != j], ids[f[ids] == j]
    events = load(a.prior / "r11/events.json")
    tags, known, y = endpoint_fit([events[keys[i]] for i in train], ep[train])
    pairs = pair_indices(
        ep[test], [seconds(rows[i]) for i in test], [keys[i] for i in test]
    )
    return rows, keys, ep, train, test, events, tags, known, y, pairs


def train_fold(a):
    start = time.monotonic()
    j = a.fold
    _, keys, ep, train, test, _, tags, known, y, pairs = split_data(a, j)
    root = a.out / f"fold-{j}"
    root.mkdir(exist_ok=True, parents=True)
    data = load_file(str(a.prior / "face11/features.safetensors"))
    x, c = data["base"], data["availability"]
    real = ridge(x[train], y, ep[train])
    avail = ridge(c[train], y)
    z = real["prior"]

    def predict(idx):
        modes = {
            "real": response(real, x[idx]),
            "availability": response(avail, c[idx]),
            "permuted": response(real, x[idx], True),
            "prior": np.broadcast_to(z, (len(idx), len(z))),
        }
        return {
            k: np.round((v - 0.5 * z) / (0.5 + np.sqrt(z)), 9) for k, v in modes.items()
        }

    scores = predict(test)
    # Check score ties via discrete proposals in reversed batches.
    outputs = {k: proposals(tags, known, v) for k, v in scores.items()}
    for part in np.array_split(np.arange(len(test))[::-1], 3):
        other = predict(test[part])
        for k, v in other.items():
            if proposals(tags, known, v) != [outputs[k][i] for i in part]:
                raise ValueError("ranking drift")
    aidx = pairs.ravel()
    swapped = proposals(
        tags, known, scores["real"][aidx], scores["real"][pairs[:, ::-1].ravel()]
    )
    dest = root / "predictions.json"
    save(
        dest,
        {
            "contract": digest(CONTRACT),
            "keys": [keys[i] for i in test],
            "tags": len(tags),
            "modes": outputs,
            "paired": aidx.tolist(),
            "swap": swapped,
        },
    )
    print(
        j,
        len(tags),
        len(test),
        digest(dest),
        round(time.monotonic() - start, 2),
        flush=True,
    )


def assess(a):
    path = a.out / "seals.json"
    if a.check and not path.exists():
        raise ValueError("unsealed panel")
    save(
        path,
        {str(j): digest(a.out / f"fold-{j}" / "predictions.json") for j in range(5)},
    )
    totals = defaultdict(Counter)
    clean = defaultdict(Counter)
    groups = defaultdict(lambda: defaultdict(Counter))
    roles = defaultdict(lambda: defaultdict(Counter))

    def detail(goal, seq, tagset):
        marked = set(map(tuple, seq))
        result = Counter(targets=goal.total(), attempts=len(seq), hits=0, eligible=0)
        for (w, r, h), count in goal.items():
            result["eligible"] += count * int(
                w != h and (r, 0, w) in tagset and (r, 1, h) in tagset
            )
            result["hits"] += int((w, r, h) in marked)
        return result

    for j in range(5):
        rows, keys, ep, t, v, events, tags, known, _, pairs = split_data(a, j)
        tagset = set(tags)
        q = load(a.out / f"fold-{j}" / "predictions.json")
        if (
            q["keys"] != [keys[i] for i in v]
            or q["paired"] != pairs.ravel().tolist()
            or q["contract"] != digest(CONTRACT)
        ):
            raise ValueError("cohort mismatch")
        valid, _ = overlap([rows[i]["text"] for i in t], [rows[i]["text"] for i in v])
        for k in (*MODES, "paired", "swap"):
            indices = range(len(v)) if k in MODES else q["paired"]
            vals = (
                q["swap"] if k == "swap" else q["modes"]["real" if k == "paired" else k]
            )
            for n, i in enumerate(indices):
                pred = vals[n if k == "swap" else i]
                if any(tuple(e) in known for e in pred):
                    raise ValueError("known pair")
                goal = Counter(
                    {
                        e: c
                        for e, c in edges(events[keys[v[i]]]).items()
                        if e not in known
                    }
                )
                item = detail(goal, pred, tagset)
                totals[k].update(item)
                groups[k][str(ep[v[i]])].update(item)
                if i in valid:
                    clean[k].update(item)
                for r in ROLES:
                    roles[k][r].update(
                        detail(
                            Counter({e: c for e, c in goal.items() if e[1] == r}),
                            [e for e in pred if e[1] == r],
                            tagset,
                        )
                    )

    def rates(z):
        return {
            **z,
            "precision": z["hits"] / max(1, z["attempts"]),
            "recall": z["hits"] / max(1, z["targets"]),
        }

    x = {k: rates(t) for k, t in totals.items()}
    names = sorted(groups["real"])
    delta = np.array(
        [groups["real"][e]["hits"] - groups["availability"][e]["hits"] for e in names]
    )
    interval = np.quantile(
        np.random.default_rng(12000).choice(delta, (5000, len(names))).sum(1),
        [0.025, 0.975],
    ).tolist()
    hit_eps = sum(groups["real"][e]["hits"] > 0 for e in names)
    checks = {
        "support": x["real"]["hits"] >= 10 and hit_eps >= 5,
        "controls": all(
            x["real"][m] > x[k][m] for k in MODES[1:] for m in ("recall", "precision")
        ),
        "swap": x["paired"]["hits"] > x["swap"]["hits"],
        "interval": interval[0] > 0,
    }
    d = {
        "sha": digest(path),
        "modes": x,
        "clean": {k: rates(t) for k, t in clean.items()},
        "roles": {k: dict(t) for k, t in roles.items()},
        "hit_episodes": hit_eps,
        "interval": interval,
        "by_episode": {
            k: {sha(e.encode()): dict(u) for e, u in t.items()}
            for k, t in groups.items()
        },
        "checks": checks,
        "passed": all(checks.values()),
        "release": False,
    }
    dest = a.out / "summary.json"
    if a.check and not dest.exists():
        raise ValueError("missing decision")
    save(dest, d)
    print(x, hit_eps, interval, checks)


def main():
    p = parser()
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.kind != "main":
        p.error("D uses the full TRAIN partition")
    if a.fold is None:
        assess(a)
    else:
        train_fold(a)


if __name__ == "__main__":
    main()
