"""Seal-aware evaluation of joint lexical recovery, without scoring fluency."""

from collections import Counter, defaultdict

import numpy as np

from .corpus import sha
from .transfer import digest
from .v6_data import seconds
from .v6_score import load
from .v9_data import save
from .v10_within import pair_indices
from .v11_text_score import overlap
from .v12_joint import PERTURB, edges
from .v12_train import contract, parser, seal, sources


def counts(ref, seq):
    gold = edges(ref)
    yp = edges(seq)
    hits = gold & yp
    w = Counter(item[0] for item in seq)
    matched = w & Counter(item[0] for item in ref)
    roles = {(word, r) for word, r, _ in seq}
    out = Counter(
        clips=1,
        targets=gold.total(),
        emitted=yp.total(),
        hits=hits.total(),
        both=0,
        tagged=0,
        matches=matched.total(),
        words=len(seq),
        gold_words=len(ref),
        hit_clips=int(bool(hits)),
        both_clips=0,
    )
    for (word, r, h), n in gold.items():
        if w[word] and w[h] > int(h == word):
            out["both"] += n
            out["tagged"] += n * int((word, r) in roles)
            out["both_clips"] = 1
    for name, labels in (("neg", {"neg"}), ("question", {"question", "question_root"})):
        actual = any(r in labels for _, r, _ in ref)
        predicted = any(r in labels for _, r, _ in seq)
        out[name + "_role_fp"] = int(predicted and not actual)
        out[name + "_role_tp"] = int(predicted and actual)
        out[name + "_role_ref"] = int(actual)
    return out


def metrics(s):
    return {
        **s,
        "precision": s["hits"] / max(1, s["emitted"]),
        "recall": s["hits"] / max(1, s["targets"]),
        "f1": 2 * s["hits"] / max(1, s["emitted"] + s["targets"]),
        "word_precision": s["matches"] / max(1, s["words"]),
    }


def contrast(a, b):
    """Paired whole-broadcast bootstrap; each draw recomputes micro F1."""
    names = sorted(a)
    if set(names) != set(b) or len(names) < 2:
        raise ValueError("incompatible broadcasts")

    def values(d):
        return np.array(
            [[2 * d[k]["hits"], d[k]["targets"] + d[k]["emitted"]] for k in names]
        )

    x, y = values(a), values(b)

    def f(z):
        return z[..., 0] / np.maximum(1, z[..., 1])

    draws = np.random.default_rng(12000).integers(0, len(x), (5000, len(x)))
    delta = f(x[draws].sum(1)) - f(y[draws].sum(1))
    diff = f(x.sum(0) - x) - f(y.sum(0) - y)
    return {
        "gain": float(f(x.sum(0)) - f(y.sum(0))),
        "interval": np.quantile(delta, [0.025, 0.975]).tolist(),
        "without": {
            sha(k.encode()): float(d) for k, d in zip(names, diff, strict=True)
        },
        "won": int((f(x) > f(y)).sum()),
        "lost": int((f(x) < f(y)).sum()),
        "ties": int((f(x) == f(y)).sum()),
    }


def paired(ref, seq, idx):
    same = Counter()
    swap = Counter()
    for i, j in idx:
        same.update(counts(ref[i], seq[i]))
        same.update(counts(ref[j], seq[j]))
        swap.update(counts(ref[i], seq[j]))
        swap.update(counts(ref[j], seq[i]))
    return {"pairs": len(idx), "same": metrics(same), "swap": metrics(swap)}


def decision(d, kind):
    m = d["modes"]
    x = m["real"]
    local = kind in ("local", "full")
    base = "joint" if local else "v11"
    v = m[base]
    c = d["vs"][base]
    checks = {
        "size": x["targets"] >= 500 and d["episodes"] >= 20,
        "gain": c["gain"] > 0 if local else c["gain"] >= 0.005,
        "lower": c["interval"][0] > 0,
    }
    if local:
        checks["interventions"] = all(x["f1"] > m[k]["f1"] for k in PERTURB)
    else:
        checks.update(
            {
                "words": x["word_precision"] >= v["word_precision"] - 0.01,
                "clean": d["clean"]["real"]["f1"] > d["clean"]["v11"]["f1"],
                "neg": x["neg_role_fp"] <= v["neg_role_fp"],
                "question": x["question_role_fp"] <= v["question_role_fp"],
                "availability": x["f1"] > m["availability"]["f1"],
                "permuted": x["f1"] > m["permuted"]["f1"],
            }
        )
        if kind == "main":
            p = d["paired"]
            checks.update(
                {
                    "hits": x["hits"] >= 50,
                    "recall": x["recall"] >= 0.02,
                    "prior": x["f1"] > m["prior"]["f1"],
                    "independent": x["f1"] > m["independent"]["f1"],
                    "paired": p["same"]["f1"] > p["swap"]["f1"],
                }
            )
        else:
            checks["precision"] = x["precision"] >= v["precision"]
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "release": False,
        "human_evaluation": False,
    }


def measure(rows, keys, ep, f, ids, events, packets):
    totals = defaultdict(Counter)
    by_ep = defaultdict(lambda: defaultdict(Counter))
    clean = defaultdict(Counter)
    folds = {}
    paired_set = []
    for j, q in enumerate(packets):
        val = ids[f[ids] == j]
        fit = ids[f[ids] != j]
        seq = q["modes"]
        refs = [events[k] for k in q["keys"]]
        valid, _ = overlap(
            [rows[i]["text"] for i in fit], [rows[i]["text"] for i in val]
        )
        pair = pair_indices(
            ep[val], [seconds(rows[i]) for i in val], [keys[i] for i in val]
        )
        paired_set.append(paired(refs, seq["real"], pair))
        folds[str(j)] = {}
        for mode, hyps in seq.items():
            t = Counter()
            for i, (ref, hyp) in enumerate(zip(refs, hyps, strict=True)):
                rec = counts(ref, hyp)
                t.update(rec)
                by_ep[mode][str(ep[val[i]])].update(rec)
                if i in valid:
                    clean[mode].update(rec)
            totals[mode].update(t)
            folds[str(j)][mode] = metrics(t)

    def pool(k):
        r = Counter()
        for x in paired_set:
            r.update({name: v for name, v in x[k].items() if isinstance(v, int)})
        return metrics(r)

    return {
        "n": len(ids),
        "episodes": len(set(ep[ids])),
        "modes": {k: metrics(v) for k, v in totals.items()},
        "clean": {k: metrics(v) for k, v in clean.items()},
        "folds": folds,
        "paired": {
            "pairs": sum(s["pairs"] for s in paired_set),
            "same": pool("same"),
            "swap": pool("swap"),
        },
        "by_episode": {
            m: {sha(k.encode()): metrics(s) for k, s in v.items()}
            for m, v in by_ep.items()
        },
        "vs": {k: contrast(by_ep["real"], by_ep[k]) for k in totals if k != "real"},
    }


def run(a):
    rows, keys, ep, f, ids = sources(a)
    if not (a.out / "seals.json").exists():
        raise ValueError("seal before scoring")
    seal(a)
    packets = [load(a.out / f"fold-{j}" / "predictions.json") for j in range(5)]
    summary = measure(
        rows, keys, ep, f, ids, load(a.prior / "r11/events.json"), packets
    )
    summary.update(
        {
            "protocol": contract(a.kind),
            "seals": digest(a.out / "seals.json"),
            "kind": a.kind,
        }
    )
    result = decision(summary, a.kind)
    for name, d in (("summary", summary), ("decision", result)):
        dest = a.out / (name + ".json")
        if a.check and not dest.exists():
            raise ValueError("missing record")
        save(dest, d)
    print(a.kind, summary["modes"]["real"], result, flush=True)


def main():
    p = parser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
