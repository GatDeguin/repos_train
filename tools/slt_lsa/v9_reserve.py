"""Prospective same-recording TEST contrasts. Reads annotations and manifests only.

A shared lexical anchor is a topic proxy, not a certified minimal pair.
No captions, topic labels or paired identities are passed to a translator.
"""

import argparse
import json
import ssl
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import median

from .corpus import catalog, key, save, sha
from .train import tokens
from .v6_data import historical, labels, seconds
from .v7_folds import grams
from .v7_language import lemma
from .v8_contrast import DIMENSIONS, _describe, _parser
from .v8_reserve import candidates, position
from .v9_fetch import REV, one, read

PROSPECT_SHA = "e9c44b8b4375302cee18c43cc905718f4aa29a46c59881862fd4d5ebc08a468e"
LIMIT = 16
PANELS = ("test", "dev", "fresh_test", "fresh_dev", "pixels", "unseen")
# Bare generic attributes, time and discourse words cannot establish a topic.
# This filter is used for sampling only and does not change the V8 scores.
GENERIC = {
    "tiempo",
    "manera",
    "momento",
    "ver",
    "importante",
    "cosa",
    "parte",
    "caso",
    "forma",
    "tipo",
    "ejemplo",
    "situación",
    "tema",
    "lugar",
    "persona",
    "nuevo",
    "otro",
}
ANCHOR_POS = {"NOUN", "PROPN", "VERB", "ADJ"}
LEGACY_SHA = "f53cd2f542da8e1c9215148a3e9d4266329e9b12b1717b19cc49060befe544dc"
RESERVE_SHA = "ee3860ee48ef1d6c3f1e74ada766619d6fc752f58e37eb6f6d035e3ade76a9d8"


def _past(rows, v8):
    seen = set()
    for p in PANELS:
        for d in json.loads((v8 / "run8" / p / "audit.json").read_bytes()):
            seen.add(d["key"])
    if len(seen) != 478 or sha("".join(sorted(seen)).encode()) != LEGACY_SHA:
        raise ValueError("incomplete legacy audits")
    base = json.loads((v8 / "prior/fusion/training.json").read_bytes())
    seen.update(historical(rows, base))
    return [r for r in rows.values() if key(r) in seen]


def _overlap(x, y):
    return x["video_ref"] == y["video_ref"] and max(
        float(x["start"]), float(y["start"])
    ) < min(float(x["end"]), float(y["end"]))


def _tokens(x):
    return tuple(tokens(x["text"]))


def _conflict(x, y):
    a, b = _tokens(x), _tokens(y)
    return _overlap(x, y) or a == b or bool(grams(a) & grams(b))


def _pool(rows, v8):
    past = _past(rows, v8)
    exclude = set(map(key, past))
    texts = set(map(_tokens, past))
    spans = {g for t in texts for g in grams(t)}
    # V8 candidates already excludes TRAIN, earlier cohorts, water, the known
    # rebroadcast window and repeated eight-word spans. Also exclude V8 itself.
    return [
        r
        for r in candidates(rows, v8 / "prior")
        if key(r) not in exclude
        and _tokens(r) not in texts
        and not grams(_tokens(r)) & spans
        and not any(_overlap(r, p) for p in past)
    ]


def _edges(pool):
    docs = list(_parser().pipe((r["text"] for r in pool), batch_size=64))
    desc = [_describe(doc) for doc in docs]
    anchor = [
        {
            w
            for t in d
            if t.pos_ in ANCHOR_POS
            and (w := lemma(t))
            and w.isalpha()
            and w not in GENERIC
        }
        for d in docs
    ]
    edges = []
    for i, j in combinations(range(len(pool)), 2):
        x, y = pool[i], pool[j]
        if x["video_ref"] != y["video_ref"] or _conflict(x, y):
            continue
        a, b = desc[i], desc[j]
        u, v = set(a["terms"]), set(b["terms"])
        if not (
            a["eligible"]
            and b["eligible"]
            and u - v
            and v - u
            and anchor[i] & anchor[j]
        ):
            continue
        if all(a[d] == b[d] for d in DIMENSIONS):
            continue
        # A 1.0 increase in Dice can compensate for 3 s of duration gap.
        # Prefer nearby contexts in the same episode when otherwise close.
        dice = 2 * len(u & v) / (len(u) + len(v))
        cost = (
            abs(seconds(x) - seconds(y))
            - 3 * dice
            + min(2, abs(position(x) - position(y)) / 60)
        )
        edges.append((round(cost * 1e6), i, j))
    return sorted(edges)


def _pick(pool, edges):
    # Small sparse frozen graph. Enumerate feasible disjoint matchings and
    # lexicographically minimize (-count, total cost, ordered edge list).
    best = (0, 0, ())

    def visit(start, selected, used, cost):
        nonlocal best
        best = min(best, (-len(selected), cost, selected))
        if len(selected) >= LIMIT or len(selected) + len(edges) - start < -best[0]:
            return
        for e in range(start, len(edges)):
            weight, i, j = edges[e]
            if i in used or j in used:
                continue
            if any(_conflict(pool[n], pool[k]) for k in used for n in (i, j)):
                continue
            visit(e + 1, selected + ((i, j),), used | {i, j}, cost + weight)

    visit(0, (), set(), 0)
    pairs = [
        sorted([pool[i], pool[j]], key=lambda r: sha(("V9-side/" + r["id"]).encode()))
        for i, j in best[2]
    ]
    pairs.sort(key=lambda p: sha(("V9-pair/" + p[0]["id"]).encode()))
    return [r for pair in pairs for r in pair]


def reserve(csv, v8):
    rows = catalog(csv)
    pool = _pool(rows, Path(v8))
    ordered = _pick(pool, _edges(pool))
    if sha("".join(map(key, ordered)).encode()) != RESERVE_SHA:
        raise ValueError("V9 reserve changed")
    return ordered


def acquire(rows, root, metadata=None, offline=False, jobs=4):
    """Verify all 20 LFS files before writing the independent receipt."""
    if offline and not metadata:
        raise ValueError("offline verification requires --metadata")
    tls = ssl.create_default_context()
    meta = json.loads(
        metadata.read_bytes()
        if metadata
        else read(
            "https://huggingface.co/api/datasets/pedroodb/glosl-lsat/revision/"
            + REV
            + "?blobs=true",
            tls,
            32000000,
        )
    )
    if meta["sha"] != REV:
        raise ValueError("changed revision")
    files = {r["rfilename"]: r for r in meta["siblings"]}
    evidence = []
    tasks = []
    for r in rows:
        k = key(r)
        d = {"key": k, "episode": sha(r["video_ref"].encode())}
        for kind, folder, ext in (("pose", "pose", ".pose"), ("video", "rgb", ".mp4")):
            f = files[r[kind + "_file"]]
            h = f["lfs"].get("sha256") or f["lfs"]["oid"]
            if len(h) != 64 or r["revision"] != REV:
                raise ValueError("different LFS source")
            d[kind] = h
            tasks.append(
                (
                    root / folder / (k + ext),
                    r[kind + "_url"],
                    tls,
                    h,
                    f["size"],
                    offline,
                )
            )
        evidence.append(d)
    receipt = json.dumps(evidence, indent=2).encode()
    if sha(receipt) != PROSPECT_SHA:
        raise ValueError("changed prospective media")
    dest = root / "prospect.json"
    if dest.exists() and dest.read_bytes() != receipt:
        raise ValueError("changed receipt")
    for folder in ("rgb", "pose", "features"):
        (root / folder).mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, *task) for task in tasks]
        retries = sum(max(f.result() - 1, 0) for f in futures)
    save(dest, receipt)
    print(
        "verified",
        len(tasks),
        "files",
        sum(t[4] for t in tasks),
        "bytes",
        "retries",
        retries,
        flush=True,
    )
    return evidence


def main():
    p = argparse.ArgumentParser()
    for f in ("csv", "v8", "root"):
        p.add_argument(f, type=Path)
    p.add_argument("--keys", type=Path)
    p.add_argument("--metadata", type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 17), default=4)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--fetch", action="store_true")
    g.add_argument("--offline", action="store_true")
    p.add_argument(
        "--weights", type=Path, help="also prepare the ten prospective inputs"
    )
    a = p.parse_args()
    if a.weights and not (a.fetch or a.offline):
        p.error("--weights requires --fetch or --offline")
    rows = reserve(a.csv, a.v8)
    keys = list(map(key, rows))
    if a.keys:
        if a.keys.exists() and json.loads(a.keys.read_bytes()) != keys:
            raise ValueError("different manifest exists")
        save(a.keys, (json.dumps(keys, indent=2) + "\n").encode())
    gaps = [
        abs(seconds(x) - seconds(y)) for x, y in zip(rows[::2], rows[1::2], strict=True)
    ]
    print(
        len(rows),
        len({r["video_ref"] for r in rows}),
        sha("".join(keys).encode()),
        median(gaps),
        max(gaps),
        [sum(labels(r["text"])[i] for r in rows) for i in (0, 1)],
        flush=True,
    )
    if a.fetch or a.offline:
        acquire(rows, a.root, a.metadata, a.offline, a.jobs)
    if a.weights:
        import torch

        from .v6_base import prepare

        torch.set_num_threads(2)
        prepare(a.root, rows, a.weights, 0)


if __name__ == "__main__":
    main()
