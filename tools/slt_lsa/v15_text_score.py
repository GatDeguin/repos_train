"""Post-seal V15-T audit. No predictions are selected using these references."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .assessment import lexical_f1
from .corpus import sha
from .transfer import digest
from .v6_score import COMMON
from .v9_data import save
from .v11_surface import SIGNED, WORD, surface
from .v15_train import ARCHIVE, SOURCE

RULE = Path(__file__).resolve().parents[2] / "research/SLT_V15_TEXT_PROTOCOL.md"
MODES = ("real", "shuffle", "reverse", "static", "blank", "seed15101", "seed15102")
CONTROLS = ("shuffle", "reverse", "static", "blank", "rotation")
LINKS = {"neg": "neg_next", "question": "q_topic"}


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON field")
    return result


def read(path, stamp):
    blob = path.read_bytes()
    if sha(blob) != stamp:
        raise ValueError(f"unsealed input {path.name}")
    return json.loads(blob, object_pairs_hook=unique)


def vocabulary(refs, vocab):
    """Count upper bounds from the available symbols alone, including question marks."""
    known = set(vocab)
    n = words = tokens = seen = seen_words = all_words = complete = within_limit = 0
    missed = set()
    for text in refs:
        w = WORD.findall(text.lower())
        s = SIGNED.findall(text.lower())
        n += 1
        words += len(w)
        tokens += len(s)
        seen += sum(t in known for t in s)
        seen_words += sum(t in known for t in w)
        all_words += bool(w) and set(w) <= known
        complete += bool(w) and set(s) <= known
        within_limit += bool(w) and len(s) <= 128 and set(s) <= known
        missed.update(set(s) - known)
    return {
        "size": len(vocab),
        "n": n,
        "words": words,
        "known_words": seen_words,
        "tokens": tokens,
        "known_tokens": seen,
        "missing_types": len(missed),
        "all_words": all_words,
        "complete": complete,
        "complete_within_limit": within_limit,
    }


def rotation(rows):
    """Next clip by observed 16 Hz length within recording. No singleton self-match."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["episode"]].append(i)
    peers = {}
    for indices in groups.values():
        if len(indices) < 2:
            continue
        ix = sorted(indices, key=lambda i: (rows[i]["samples"], rows[i]["key"]))
        peers.update(zip(ix, ix[1:] + ix[:1], strict=True))
    return peers


def pair_check(axis, refs, hyp):
    """Compare both directions on each pair. The first clip carries the target."""
    link = LINKS[axis]
    rows = surface(refs, hyp, True)
    a = surface([refs[0]], [hyp[0]], False)
    b = surface([refs[1]], [hyp[1]], False)
    positive = "complete_question" if axis == "question" else "neg"
    reference = bool(a[positive]["n"] and not b[axis]["n"])
    direction = bool(a[positive]["emitted"] and not b[axis]["emitted"])
    linked = a[link]["tp"] > 0
    own = rows["both_prefer_own"] > 0
    available = a[link]["n"] > 0
    # Identity is the largest possible score for the reference's own bigrams.
    # Identical bigram bags or empty bags cannot win the bilateral test.
    distinguishable = surface(refs, refs, True)["both_prefer_own"] > 0
    eligible = reference and available and distinguishable
    return {
        "ref_direction": reference,
        "ref_link": available,
        "ref_distinguishable": distinguishable,
        "eligible": eligible,
        "both_prefer_own": own,
        "direction": direction,
        "linked": linked,
        "strict": eligible and own and direction and linked,
        "exact": rows["exact_pairs"] > 0,
    }


def contrasts(axis, pairs, refs, hyp):
    names = (
        "ref_direction",
        "ref_link",
        "ref_distinguishable",
        "eligible",
        "both_prefer_own",
        "direction",
        "linked",
        "strict",
        "exact",
    )
    result = {name: 0 for name in names}
    hits = []
    for p, (i, j) in enumerate(pairs):
        rec = pair_check(axis, [refs[i], refs[j]], [hyp[i], hyp[j]])
        if rec["strict"]:
            hits.append(p)
        for key in names:
            result[key] += int(rec[key])
    return {"n": len(pairs), **result, "strict_indices": hits}


def checked(rows, pairs, packet, vocab):
    keys = [r["key"] for r in rows]
    if not keys or len(keys) != len(set(keys)) or set(keys) != set(packet):
        raise ValueError("different or empty sample")
    if (
        not isinstance(vocab, list)
        or not vocab
        or not all(isinstance(v, str) and SIGNED.fullmatch(v) for v in vocab)
        or len(vocab) != len(set(vocab))
    ):
        raise ValueError("bad vocabulary")
    allowed = set(vocab)
    for k in keys:
        record = packet[k]
        if set(record) != set(MODES) or any(
            not isinstance(t, str)
            or len(SIGNED.findall(t.lower())) > 128
            or not set(SIGNED.findall(t.lower())) <= allowed
            for t in record.values()
        ):
            raise ValueError("incomplete or invalid hypotheses")
    if set(pairs) != set(LINKS):
        raise ValueError("pair axes")
    for axis, name in enumerate(LINKS):
        used = set()
        for i, j in pairs[name]:
            if (
                type(i) is not int
                or type(j) is not int
                or i == j
                or min(i, j) < 0
                or max(i, j) >= len(keys)
                or used.intersection((i, j))
            ):
                raise ValueError("invalid pair")
            a, b = rows[i], rows[j]
            if (
                a["episode"] != b["episode"]
                or a["y"][axis] != 1
                or b["y"][axis] != 0
                or a["y"][1 - axis] != b["y"][1 - axis]
                or a["y"][1 - axis] < 0
            ):
                raise ValueError("invalid contrast")
            used.update([i, j])
    return keys


def summary(refs, hyp):
    out = surface(refs, hyp, False)
    out["content"] = mean(
        lexical_f1(r, h, COMMON) for r, h in zip(refs, hyp, strict=True)
    )
    out["distinct"] = len(set(hyp))
    out["emitted_words"] = sum(len(WORD.findall(h.lower())) for h in hyp)
    return out


def comparison(rows, refs, real, other, ix):
    """Keep matched examples. Bootstrap whole episodes, never windows or words."""
    series = defaultdict(list)
    for i in ix:
        series[rows[i]["episode"]].append(i)
    stats = {}
    for ep, ids in sorted(series.items()):
        ref = [refs[i] for i in ids]
        a, b = [summary(ref, [mode[i] for i in ids]) for mode in (real, other)]
        stats[ep] = {
            "n": len(ids),
            "words": a["words"],
            "content": a["content"] - b["content"],
            "edits": a["edits"] - b["edits"],
        }
    totals = np.asarray(
        [
            [r["n"], r["words"], r["n"] * r["content"], r["edits"]]
            for r in stats.values()
        ],
        float,
    )
    if not len(totals):
        return {
            "n": 0,
            "episodes": 0,
            "content": None,
            "interval": None,
            "wer": None,
            "wer_interval": None,
            "by_episode": {},
        }
    n, words, c, e = totals.sum(axis=0)
    interval = wer_interval = None
    if len(stats) > 1:
        draws = np.random.default_rng(13000).integers(
            len(stats), size=(5000, len(stats))
        )
        counts, den, content, edits = totals[draws].sum(axis=1).T
        interval = np.quantile(content / counts, [0.025, 0.975]).tolist()
        if (den > 0).all():
            wer_interval = np.quantile(edits / den, [0.025, 0.975]).tolist()
    return {
        "n": int(n),
        "episodes": len(stats),
        "content": float(c / n),
        "interval": interval,
        "wer": float(e / words) if words else None,
        "wer_interval": wer_interval,
        "by_episode": stats,
    }


def evaluate(data, packet, vocab, references, dev):
    rows = data["clips"]
    keys = checked(rows, data["pairs"], packet, vocab)
    if set(keys) != set(references) or not all(
        isinstance(t, str) for t in references.values()
    ):
        raise ValueError("missing reference")
    refs = [references[k] for k in keys]
    hyps = {mode: [packet[k][mode] for k in keys] for mode in MODES}
    peer = rotation(rows)
    hyps["rotation"] = [
        hyps["real"][peer[i]] if i in peer else None for i in range(len(keys))
    ]
    modes = {}
    pairs = {name: {} for name in LINKS}
    vs = {}
    for mode, hyp in hyps.items():
        ix = [i for i, x in enumerate(hyp) if x is not None]
        modes[mode] = (
            summary([refs[i] for i in ix], [hyp[i] for i in ix]) if ix else {"n": 0}
        )
        for axis in LINKS:
            pairs[axis][mode] = contrasts(axis, data["pairs"][axis], refs, hyp)
        if mode in CONTROLS:
            vs[mode] = comparison(rows, refs, hyps["real"], hyp, ix)
    gates = {
        "content": all(
            u["interval"] is not None and u["interval"][0] > 0 for u in vs.values()
        ),
        "wer": all(u["wer"] is not None and u["wer"] < 0 for u in vs.values()),
        **{name: values["real"]["strict"] > 0 for name, values in pairs.items()},
    }
    rotated = sorted(peer)
    return {
        "panel": "dev" if dev else "train",
        "n": len(keys),
        "episodes": len({r["episode"] for r in rows}),
        "vocabulary": vocabulary(refs, vocab),
        "modes": modes,
        "pairs": pairs,
        "vs": vs,
        "rotation": {
            "excluded": len(rows) - len(peer),
            "indices": [[i, peer[i]] for i in rotated],
            "matched_real": summary(
                [refs[i] for i in rotated], [hyps["real"][i] for i in rotated]
            )
            if rotated
            else None,
        },
        "gates": gates,
        "passes": all(gates.values()),
        "transfer_signal": dev and all(gates.values()),
        "release": False,
        "human_evaluation": False,
    }


def run(root, out, dev):
    name = "dev" if dev else "train"
    path = out / f"{name}_seal.json"
    stamp = digest(path)
    seal = read(path, stamp)
    if seal["release"] is not False or (
        "protocol" in seal and seal["protocol"] != digest(RULE)
    ):
        raise ValueError("wrong text experiment")
    packet = read(out / f"{name}.json", seal["pred"])
    vocab = read(out / "vocab.json", seal["vocab"])
    data = read(root / ("held15/data.json" if dev else "r14/data.json"), seal["data"])
    fit = read(out / "fit.json", seal["fit"])
    if (
        fit["release"] is not False
        or fit["protocol"] != digest(RULE)
        or fit["data"] != SOURCE
        or fit["files"]["vocab.json"] != seal["vocab"]
        or fit["seeds"] != [15101, 15102]
        or fit["epochs"] != 48
        or set(fit["files"])
        != {"vocab.json", "norm.npz", "15101.safetensors", "15102.safetensors"}
        or any(digest(out / k) != stamp_file for k, stamp_file in fit["files"].items())
    ):
        raise ValueError("changed fit")
    keys = checked(data["clips"], data["pairs"], packet, vocab)
    # Only after all prediction and sample checks may gold text be joined.
    if dev:
        train = read(root / "r14/data.json", SOURCE)["clips"]
        if any(
            {c[field] for c in train} & {c[field] for c in data["clips"]}
            for field in ("key", "episode")
        ):
            raise ValueError("training overlap")
        path = root / "held15/refs.json"
        ref_hash = digest(path)
        refs = read(path, ref_hash)
    else:
        if seal["data"] != SOURCE:
            raise ValueError("wrong fit panel")
        ref_hash = ARCHIVE
        records = read(root / "report14.json", ref_hash)["clips"]
        if keys != [r["key"] for r in records]:
            raise ValueError("training reference drift")
        refs = {r["key"]: r["text"] for r in records}
    result = evaluate(data, packet, vocab, refs, dev)
    result["hashes"] = {
        "seal": stamp,
        "pred": seal["pred"],
        "data": seal["data"],
        "vocab": seal["vocab"],
        "references": ref_hash,
        "protocol": digest(RULE),
        "surface": digest(Path(__file__).with_name("v11_surface.py")),
    }
    save(out / f"{name}_metrics.json", result)
    print(name, result["n"], result["modes"]["real"]["content"], result["gates"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dev", action="store_true")
    run(**vars(p.parse_args()))
