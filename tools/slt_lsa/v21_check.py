"""After a failed visual gate, test if the initial winner travels across TRAIN folds."""

import argparse
from pathlib import Path
from statistics import mean

from .transfer import digest
from .v15_text_score import pair_check, read, rotation
from .v21_data import RULE, change, labels, plan, pose, save
from .v21_score import summary
from .v21_select import MODES, f1, predict, train, words

DECISION = "e71ca24fbae12a670e35041ff0c3ad82c7d92c9910ca47d32df337a6c99f62fd"
OLD = "6a1835307943f9b58dc8b398c3f7cc36d07c5f54bb17b4725ac96b1eb703ec05"
PROTOCOL = "0e80f73d74a6b5368a3054de788fdfef708db59a82f8b2f8080de5b006a3f6d6"
INNER = "2fd719235dbf83111602c0ecf85a33b73380319211ed1300144a8c2a4f44b5bc"


def foldrun(root, out, rows, fold, candidate="neural", initial=None):
    folder = out / str(fold)
    a = [r for r in rows if r["fold"] != fold]
    b = [r for r in rows if r["fold"] == fold]
    x = [pose(root, r) for r in a]
    y = labels(root, a)
    z = [pose(root, r) for r in b]
    keys = [r["key"] for r in b]
    if fold == 0:
        old = (
            read(root / "r21/search/neural/outputs.json", INNER)
            if initial is None
            else initial
        )
        if old["keys"] != keys:
            raise ValueError("selection fold changed")
        preds = old["outputs"]
    else:
        model = train(candidate, x, y, folder / candidate)
        preds = {name: predict(model, [change(p, name) for p in z]) for name in MODES}
    c = train("duration", x, y, folder / "duration")
    preds["duration"] = predict(c, z)
    if preds["duration"] != predict(c, [change(p, "blank") for p in z]):
        raise ValueError("duration saw visual data")
    return save(
        folder / "blind.json",
        {"keys": keys, "outputs": preds, "fold": fold, "contract": PROTOCOL},
    )


def fold_score(rows, refs, preds, known):
    peers = rotation(rows)
    ids = [i for i, r in enumerate(refs) if words(r) not in known]
    keep = [i for i in ids if i in peers]
    scores = {
        m: summary([refs[i] for i in ids], [sent[i] for i in ids], known, {})
        for m, sent in preds.items()
    }
    hypo = preds["real"]
    rotate = mean(f1(refs[i], hypo[i]) - f1(refs[i], hypo[peers[i]]) for i in keep)
    actual = scores["real"]
    tests = {
        "coverage": actual["abstentions"] == 0,
        "wer": actual["wer"] < scores["duration"]["wer"],
        "rotation": rotate > 0,
    }
    tests.update(
        {k: actual["content"] > v["content"] for k, v in scores.items() if k != "real"}
    )
    return {
        "novel": scores,
        "rotation_margin": rotate,
        "rotation_n": len(keep),
        "tests": tests,
        "pass": all(tests.values()),
    }


def evaluate(root, out, rows):
    pairs = read(root / "r14/data.json", OLD)
    if [r["key"] for r in pairs["clips"]] != [r["key"] for r in rows[:453]]:
        raise ValueError("bad pair order")
    refs = labels(root, rows)
    locks = {}
    byfold = {}
    sent = {}
    seen = {}
    for f in range(5):
        file = out / str(f) / "blind.json"
        locks[f] = digest(file)
        buf = read(file, locks[f])
        sub = [r for r in rows if r["fold"] == f]
        if (
            buf["keys"] != [r["key"] for r in sub]
            or buf["contract"] != PROTOCOL
            or buf["fold"] != f
            or set(buf["outputs"]) != {*MODES, "duration"}
            or any(len(seq) != len(sub) for seq in buf["outputs"].values())
        ):
            raise ValueError("bad fold")
        known = {words(t) for t, r in zip(refs, rows, strict=True) if r["fold"] != f}
        byfold[f] = fold_score(sub, labels(root, sub), buf["outputs"], known)
        for i, k in enumerate(buf["keys"]):
            sent[k] = {n: v[i] for n, v in buf["outputs"].items()}
        for r, t in zip(sub, labels(root, sub), strict=True):
            seen[r["key"]] = words(t) in known
    scores = {}
    record = {}
    for mode in (*MODES, "duration"):
        hs = [sent[r["key"]][mode] for r in rows]
        groups = {
            "all": list(range(len(rows))),
            "novel": [i for i, r in enumerate(rows) if not seen[r["key"]]],
            "repeat": [i for i, r in enumerate(rows) if seen[r["key"]]],
            "welcome": [
                i for i, t in enumerate(refs) if i in {493, 500, 520, 547, 556}
            ],
            "topic": [
                i
                for i, t in enumerate(refs)
                if words(t)[:4] == words(refs[494]) and len(words(t)) > 4
            ],
        }
        stats = {}
        for name, ix in groups.items():
            if not ix:
                raise ValueError("empty stratum")
            s = summary([refs[i] for i in ix], [hs[i] for i in ix], set(), {})
            stats[name] = {
                k: s[k]
                for k in (
                    "n",
                    "words",
                    "edits",
                    "content",
                    "wer",
                    "exact_clips",
                    "bigram",
                    "abstentions",
                )
            }
        stats["pairs"] = {}
        for axis, indices in pairs["pairs"].items():
            if any(rows[i]["fold"] != rows[j]["fold"] for i, j in indices):
                raise ValueError("unpaired folds")
            stats["pairs"][axis] = {
                "n": len(indices),
                "strict": sum(
                    pair_check(axis, [refs[i], refs[j]], [hs[i], hs[j]])["strict"]
                    for i, j in indices
                ),
            }
        scores[mode] = stats
        for i in (
            groups["welcome"]
            + groups["topic"]
            + [i for i, h in enumerate(hs) if words(h) == words(refs[i])]
        ):
            row = record.setdefault(
                i,
                {
                    "reference": refs[i],
                    "seen": seen[rows[i]["key"]],
                    "fold": rows[i]["fold"],
                },
            )
            row[mode] = hs[i]
    n = sum(f["pass"] for f in byfold.values())
    ok = (
        n >= 4
        and all(v["strict"] > 0 for v in scores["real"]["pairs"].values())
        and scores["real"]["all"]["abstentions"] == 0
    )
    return save(
        out / "feedback.json",
        {
            "seals": locks,
            "folds": byfold,
            "would_refit": ok,
            "passed_folds": n,
            "groups": scores,
            "cases": record,
            "retrospective": True,
            "release": False,
            "prior": DECISION,
            "protocol": PROTOCOL,
        },
    )


def guard(root, out, selected):
    """Reject a provisional winner before any full fit or DEV decoding.

    Fresh runs build their folds only from TRAIN. The separate replay
    path is pinned to the original inner trial.
    """
    if digest(RULE.with_name("SLT_V21_FOLLOWUP.md")) != PROTOCOL:
        raise ValueError("guard protocol changed")
    rows = plan(root)["fit"]
    name = selected["winner"]
    lock = selected["trials"][name]["seal"]
    first = read(out / "search" / name / "outputs.json", lock)
    follow = out / "folds"
    for f in range(5):
        foldrun(root, follow, rows, f, name, first)
    return guard_result(out, selected, follow, evaluate(root, follow, rows))


def guard_result(out, selected, follow, stamp):
    result = read(follow / "feedback.json", stamp)
    if result["protocol"] != PROTOCOL or set(result["folds"]) != set("01234"):
        raise ValueError("incomplete feedback")
    n = sum(v["pass"] for v in result["folds"].values())
    measurement = result["groups"]["real"]
    axes = measurement["pairs"]
    ok = (
        n >= 4
        and all(axes[key]["strict"] > 0 for key in ("neg", "question"))
        and not measurement["all"]["abstentions"]
    )
    if ok != result["would_refit"] or n != result["passed_folds"]:
        raise ValueError("inconsistent feedback")
    record = {
        "selection": digest(out / "selection.json"),
        "candidate": selected["winner"],
        "folds_passed": n,
        "allow_refit": ok,
        "feedback": stamp,
        "release": False,
        "reason": "check_on_held_out_episodes" if ok else "no_reliable_transfer",
    }
    save(out / "guard.json", record)
    return ok


def replay_guard(root, out):
    """Apply the new early stop to sealed TRAIN evidence without refitting."""
    rows = plan(root)["fit"]
    selected = read(
        out / "selection.json",
        "1f4df4557fb40535741352360b32a521463ac93b2c34e2f0a2ffa9a537872cdb",
    )
    if selected["winner"] != "neural" or selected["trials"]["neural"]["seal"] != INNER:
        raise ValueError("wrong candidate")
    follow = root / "review21"
    stamp = evaluate(root, follow, rows)
    if stamp != "b631ca3067b8f68d235792258f45c201b41dedaccf1c4d5cce437e78a8557064":
        raise ValueError("changed folds")
    return guard_result(out, selected, follow, stamp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--score", action="store_true")
    a = p.parse_args()
    dest = a.out or a.root / "review21"
    state = read(a.root / "r21/decision.json", DECISION)
    if (
        state["next"] != "recover_visual_evidence"
        or digest(RULE.with_name("SLT_V21_FOLLOWUP.md")) != PROTOCOL
    ):
        raise ValueError("unmatched diagnosis")
    rows = plan(a.root)["fit"]
    if not a.score:
        for f in [a.fold] if a.fold is not None else range(5):
            print(f, foldrun(a.root, dest, rows, f), flush=True)
    if a.fold is None:
        print(evaluate(a.root, dest, rows))


if __name__ == "__main__":
    main()
