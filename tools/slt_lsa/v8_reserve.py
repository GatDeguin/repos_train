"""A prospective, disjoint TEST sample of clips with different concepts.

Captions are used only for deterministic sampling. The models get neither
the matching nor local caption information during free generation.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import median

from .corpus import catalog, fetch, key, sha
from .train import tokens
from .v6_data import build, historical, labels, seconds, seen_water
from .v7_folds import grams
from .v7_language import lemma, parser
from .v7_panel import fresh

N_PAIRS = 32
RESERVE_SHA = "9a6bf1e21950d61d38028fb8ec43633d333ea7ce1c8b017ab179b06b79b6bedb"


def candidates(rows, prior):
    groups = build(rows, prior)
    panels = fresh(rows, prior, groups)
    used = historical(rows, json.loads((prior / "fusion/training.json").read_bytes()))
    used.update(key(r) for group in [*groups.values(), *panels.values()] for r in group)
    past = {
        tuple(tokens(r["text"]))
        for r in rows.values()
        if key(r) in used or r["split"] == "train"
    }
    spans = {g for t in past for g in grams(t)}
    pool = []
    for r in rows.values():
        if (
            r["split"] != "test"
            or key(r) in used
            or seen_water(r)
            or not 1.2 <= seconds(r) <= 14
        ):
            continue
        if r["video_ref"].endswith("04042021") and 259 <= position(r) <= 369:
            continue
        t = tuple(tokens(r["text"]))
        if t not in past and not grams(t) & spans:
            pool.append(r)
    return sorted(pool, key=key)


def position(r):
    return int(r["id"].rsplit("_", 1)[-1])


@lru_cache(maxsize=2)
def concepts(texts):
    return tuple(
        frozenset(
            lemma(t)
            for t in d
            if t.pos_ in {"NOUN", "PROPN", "VERB", "ADJ", "NUM"} and lemma(t)
        )
        for d in parser().pipe(texts, batch_size=64)
    )


def reserve(rows, prior):
    pool = candidates(rows, prior)
    terms = concepts(tuple(r["text"] for r in pool))
    edges = []
    for i, j in combinations(range(len(pool)), 2):
        a, b = pool[i], pool[j]
        if (
            a["video_ref"] != b["video_ref"]
            or min(len(terms[i] - terms[j]), len(terms[j] - terms[i])) < 2
        ):
            continue
        # Duration and temporal proximity discourage a topic or signer shortcut.
        # A shared lemma provides a further preference for a related context.
        gap = abs(seconds(a) - seconds(b))
        distance = abs(position(a) - position(b))
        cost = gap + min(1.0, distance / 90) - 0.35 * bool(terms[i] & terms[j])
        edges.append((round(cost, 6), i, j))
    selected = set()
    pairs = []
    for _, i, j in sorted(edges):
        if i in selected or j in selected:
            continue
        selected.update([i, j])
        pairs.append(
            sorted(
                [pool[i], pool[j]], key=lambda r: sha(("V8-side/" + r["id"]).encode())
            )
        )
        if len(pairs) == N_PAIRS:
            break
    if len(pairs) != N_PAIRS:
        raise ValueError("changed reserve membership")
    pairs.sort(key=lambda p: sha(("V8-pair/" + p[0]["id"]).encode()))
    ordered = [r for pair in pairs for r in pair]
    if sha("".join(map(key, ordered)).encode()) != RESERVE_SHA:
        raise ValueError("changed reserve order or concept labels")
    return ordered


def verify(root, cohort, prior):
    from .v6_inputs import check_groups
    from .v7_predict import load_inputs

    # Use the same MP4, pose, feature and clock checks as the V7 evaluation path.
    _, audit = load_inputs(cohort, root, "unseen", None)
    training = json.loads((prior / "units5/training.json").read_bytes())
    check_groups([training, audit], prior=True)
    return audit


def main():
    p = argparse.ArgumentParser()
    for arg in ("csv", "prior", "root"):
        p.add_argument(arg, type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument(
        "--verify", action="store_true", help="check hashes and clocks after v6_base"
    )
    a = p.parse_args()
    rows = catalog(a.csv)
    cohort = reserve(rows, a.prior)
    diffs = [
        abs(seconds(c) - seconds(d))
        for c, d in zip(cohort[::2], cohort[1::2], strict=True)
    ]
    print(
        "unseen",
        len(cohort),
        sha("".join(map(key, cohort)).encode()),
        len({r["video_ref"] for r in cohort}),
        sum(map(seconds, cohort)),
        median(diffs),
        max(diffs),
        [sum(labels(r["text"])[i] for r in cohort) for i in (0, 1)],
        flush=True,
    )
    for folder in ("rgb", "pose", "features"):
        (a.root / folder).mkdir(exist_ok=True, parents=True)
    plan = {"unseen": [r["id"] for r in cohort]}
    path = a.root / "plan.json"
    if path.exists() and json.loads(path.read_bytes()) != plan:
        raise ValueError("plan mismatch")
    path.write_text(json.dumps(plan, indent=2))
    if a.fetch:
        jobs = [(a.root, r, k) for r in cohort for k in ("pose", "video")]
        with ThreadPoolExecutor(a.jobs) as pool:
            if False in list(pool.map(fetch, jobs)):
                raise RuntimeError("missing files, retry the same command")
    if a.verify:
        audit = verify(a.root, cohort, a.prior)
        dest = a.root / "reserve.json"
        if dest.exists() and json.loads(dest.read_bytes()) != audit:
            raise ValueError("changed reserve media")
        dest.write_text(json.dumps(audit, indent=2) + "\n")
        print("verified", len(audit), sha(dest.read_bytes()))


if __name__ == "__main__":
    main()
