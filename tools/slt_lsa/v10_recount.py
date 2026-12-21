"""V10 independent audit (Python 3.12 + NumPy), run only after sealing.

    python -m slt_lsa.v10_recount --self-test
    python -m slt_lsa.v10_recount --csv annotations.csv --run9 run9 --r10 r10 > audit10.json

The auditor never imports code from the translator or its scorer. It checks
the sealed hypotheses against an independently reconstructed ordering and
computes descriptive, episode-stratified measures from the Spanish references.
These lexical and paired ranking statistics cannot certify sign meaning.
"""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from functools import cache, partial
from pathlib import Path
from statistics import mean

import numpy as np

CATALOG = "4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
CONCEPTS = "73a0a9818ad41a731e7e8cf5baf6b0310291e06a35baf310bd1852255b330e35"
RESERVE = "a90909f54ad3099166ab917d9a0caa1dc6caa151143a3663d69cbd1569529363"
# Ordered concatenation of 24-character clip identifiers. Historical
# values are from V9's auditor. The last value is the V10 sampling contract.
SOURCE = {
    "dev": "1d185bd5e3e881dd220842ea6088f814cbee7f4080931f30395a9702a7b37417",
    "fresh_dev": "e9bb45c396cf899a1ac50cb09c4f84447781242e0fe5ffe1d4dc9b9e21a7d9cc",
    "test": "b2f2bffb2b5e32d91a0e49ee6651158e59bb07aad8f8fa7c5170859d1a511b44",
    "fresh_test": "079b7863e2e27d8a5ae001dcc4b85c3381493811109146a34014b0dbac974b54",
    "unseen": "9a6bf1e21950d61d38028fb8ec43633d333ea7ce1c8b017ab179b06b79b6bedb",
    "prospect": "ee3860ee48ef1d6c3f1e74ada766619d6fc752f58e37eb6f6d035e3ade76a9d8",
    "novel": "a79beb86f7db8224e5bf10089bdcba9ae458c474e738ebf08c21d3f09ac7da2f",
}
FILTER = {
    "dev": "7f65542552081177084910480794b855b117136ce0a7edcaa17c937fe94facab",
    "fresh_dev": "957c486a6c3b2a3954784e646e379fb55fcb592df93274c1e34d329c21634f51",
    "test": "aaf4858b7e23642c5cec8bf8f380a00239f5eca503b7910d7cf2bb973e8b1fb5",
    "fresh_test": "11e85f280f8ebf64e278ace9bc8fd7a367b3dc275bcddc8e33b3c3a1983f8abd",
}
COUNTS = dict(zip(SOURCE, (92, 184, 78, 26, 64, 10, 39), strict=True))
COMMON = {
    "a",
    "con",
    "de",
    "del",
    "el",
    "en",
    "es",
    "la",
    "las",
    "los",
    "no",
    "para",
    "por",
    "que",
    "se",
    "un",
    "una",
    "y",
}
NEG = {"no", "nunca", "tampoco", "jamás", "ningún", "ninguna", "nadie", "sin"}
EPS = 0.0


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw.encode() if isinstance(raw, str) else raw).hexdigest()


def decode(pairs):
    d = dict(pairs)
    verify(len(d) == len(pairs), "duplicate JSON key")
    return d


def read(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        verify(sha(raw) == expected, f"checksum mismatch {path}")
    return json.loads(raw, object_pairs_hook=decode)


def references(path):
    raw = path.read_bytes()
    verify(sha(raw) == CATALOG, "unexpected annotation source")
    clips = {}
    episodes = {}
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
        uid = sha(r["id"])[:24]
        ep = sha(r["video_ref"])
        split = r["split"]
        verify(
            uid not in clips and bool(r["video_ref"]),
            "duplicate key or missing episode",
        )
        verify(episodes.setdefault(ep, split) == split, "split overlap")
        clips[uid] = (split, ep, r["text"])
    verify(len(clips) == 8459, "unexpected source size")
    return clips


def order(panel, clips, root, previous, summary, seen):
    paired = panel != "novel"
    audit = (
        read(previous / panel / "audit.json")
        if paired
        else read(root / "reserve.json", RESERVE)
    )
    keys = [d["key"] for d in audit]
    verify(sha("".join(keys)) == SOURCE[panel], panel + " source order")
    split = "dev" if panel.endswith("dev") else "test"
    for i, d in enumerate(audit):
        key = d["key"]
        verify(key not in seen, panel + " overlap")
        seen.add(key)
        verify(
            clips[key][:2] == (split, d["episode"]), panel + " wrong split or episode"
        )
        if paired:
            verify(
                d["episode"] == audit[i ^ 1]["episode"], panel + " cross-recording pair"
            )
    if paired:
        label = panel + "_filtered" if panel in FILTER else panel
        ix = summary[label]["indices"]
        verify(
            all(
                type(k) is int and 0 <= k < len(keys) and (k ^ 1) == ix[j ^ 1]
                for j, k in enumerate(ix)
            ),
            panel + " broken pair",
        )
        keys = [keys[j] for j in ix]
    verify(
        len(keys) == COUNTS[panel]
        and sha("".join(keys)) == FILTER.get(panel, SOURCE[panel]),
        panel + " different panel",
    )
    return keys


@cache
def tokenize(text):
    return tuple(re.findall(r"\w+", text.lower()))


@cache
def marked(text):
    return tuple(re.findall(r"\w+|[¿?]", text.lower()))


def indicators(refs, concepts):
    labels = []
    for text in refs:
        bag = set(tokenize(text))
        labels.append(
            [
                bool(bag & NEG),
                "¿" in text or "?" in text,
                *(w in bag for w in concepts[2:]),
            ]
        )
    return np.array(labels, dtype=bool)


@cache
def quantities(a, b):
    # Unrestricted word edits. Punctuation matters only for exactness.
    ra, hb = tokenize(a), tokenize(b)
    r = Counter(k for k in ra if k not in COMMON)
    h = Counter(k for k in hb if k not in COMMON)
    overlap = 2 * (r & h).total() / max(1, r.total() + h.total())
    row = list(range(len(hb) + 1))
    for i, t in enumerate(ra):
        nxt = [i + 1]
        for j, u in enumerate(hb):
            nxt.append(min(row[j] + (t != u), nxt[-1] + 1, row[j + 1] + 1))
        row = nxt
    return overlap, row[-1], len(ra), bool(marked(a)) and marked(a) == marked(b)


def rank(y, scores):
    # Evaluate only concepts whose observed presence differs across a pair.
    # For lexical results a pair contributes one vote even if many words differ.
    eligible = y[::2] != y[1::2]
    own = np.where(y[::2], scores[::2], scores[1::2])
    foil = np.where(y[::2], scores[1::2], scores[::2])
    margin = own - foil
    win = margin > EPS
    tie = np.abs(margin) <= EPS
    report = {}
    for name, ix in [("neg", slice(0, 1)), ("q", slice(1, 2)), ("lex", slice(2, None))]:
        mask = eligible[:, ix]
        n = mask.sum(1)
        used = n > 0
        wins = (win[:, ix] & mask).sum(1)
        ties = (tie[:, ix] & mask).sum(1)
        votes = ((wins[used] + 0.5 * ties[used]) / n[used]).tolist()
        report[name] = {
            "pairs": int(used.sum()),
            "decisions": int(n.sum()),
            "wins": int(wins.sum()),
            "ties": int(ties.sum()),
            "losses": int(n.sum() - wins.sum() - ties.sum()),
            "accuracy": mean(votes) if votes else None,
        }
    return report


def measure(indices, paired, y, score, values, terminated):
    if not indices:
        return None
    f, edits, lengths, ok = zip(*(values[j] for j in indices), strict=True)
    if paired:
        verify(
            len(ok) % 2 == 0
            and all((k ^ 1) == indices[i ^ 1] for i, k in enumerate(indices)),
            "incomplete subgroups",
        )
    return {
        "n": len(indices),
        "content": mean(f),
        "word_edits": sum(edits),
        "ref_words": sum(lengths),
        "wer": sum(edits) / max(1, sum(lengths)),
        "terminated": sum(terminated[j] for j in indices),
        "exact_clips": sum(ok),
        "exact_pairs": sum(a and b for a, b in zip(ok[::2], ok[1::2], strict=True))
        if paired
        else None,
        "rank": rank(y[indices], score[indices]) if paired else None,
    }


def summarize(panel, episodes, refs, concepts, modes):
    paired = panel != "novel"
    n = len(refs)
    hist = Counter(episodes)
    # Largest clip count, with ties resolved by first panel occurrence.
    largest = max(hist, key=hist.get)
    groups = {e: [i for i, k in enumerate(episodes) if k == e] for e in hist}
    rest = [i for i, k in enumerate(episodes) if k != largest]
    y = indicators(refs, concepts)
    verify("real" in modes, "missing real video")
    out = {}
    for mode, info in modes.items():
        tag = panel + "/" + mode
        score = np.asarray(info["logits"])
        verify(
            score.shape == y.shape
            and score.dtype.kind in "iuf"
            and np.isfinite(score).all(),
            tag + " bad logits",
        )
        score = score.astype(np.float64, copy=False)
        hyp = info["outputs"]
        verify(
            len(hyp) == n
            and all(
                isinstance(h["text"], str) and type(h["terminated"]) is bool
                for h in hyp
            ),
            tag + " bad outputs",
        )
        values = [quantities(ref, h["text"]) for ref, h in zip(refs, hyp, strict=True)]
        terminated = [h["terminated"] for h in hyp]

        group = partial(
            measure,
            paired=paired,
            y=y,
            score=score,
            values=values,
            terminated=terminated,
        )

        out[mode] = {
            "all": group(list(range(n))),
            "by_episode": {e: group(ix) for e, ix in groups.items()},
            "without_largest": group(rest),
        }
    return {"clips": n, "episodes": dict(hist), "largest": largest, "modes": out}


def validate_packet(packet, panel, expected_keys, frozen):
    verify(packet["frozen"] == frozen, panel + " changed model freeze")
    verify(packet["keys"] == expected_keys, panel + " ordered keys")
    modes = packet["modes"]
    required = {
        "real",
        "blank",
        "static",
        "reverse",
        "shuffle",
        "trim",
        "availability",
        "permuted",
        "prior",
    }
    verify(required <= set(modes), panel + " incomplete controls")
    if panel == "novel":
        verify("swap" not in modes, "unpaired reserve")
        return
    for field in ("logits", "outputs"):
        actual = modes["real"][field]
        verify(
            modes["swap"][field] == [actual[j ^ 1] for j in range(len(expected_keys))],
            panel + " swapped " + field,
        )


def run(csv_path, previous, root):
    # Do not open any predictions until the frozen selection and complete
    # set of panel seals exist. Verify each digest before decoding the JSON.
    frozen_raw = (root / "frozen.json").read_bytes()
    frozen = sha(frozen_raw)
    selection = json.loads(frozen_raw, object_pairs_hook=decode)["selected"]
    verify(selection is not None, "missing selection")
    seals = read(root / "seals.json")
    verify(
        set(SOURCE) <= set(seals)
        and all(
            isinstance(seals[p], str) and re.fullmatch("[0-9a-f]{64}", seals[p])
            for p in SOURCE
        ),
        "missing seal",
    )
    clips = references(csv_path)
    concepts = read(root / "concepts.json", CONCEPTS)
    verify(
        len(concepts) == 363
        and concepts[:2] == ["@neg", "@q"]
        and concepts[2:] == sorted(set(concepts[2:])),
        "concept layout",
    )
    summary = read(previous / "summary.json")
    seen = set()
    panels = {}
    for panel in SOURCE:
        keys = order(panel, clips, root, previous, summary, seen)
        packet = read(root / (panel + ".json"), seals[panel])
        validate_packet(packet, panel, keys, frozen)
        episodes = [clips[k][1] for k in keys]
        refs = [clips[k][2] for k in keys]
        panels[panel] = summarize(panel, episodes, refs, concepts, packet["modes"])
        panels[panel]["key_sha256"] = sha("".join(keys))
    return {
        "frozen_sha256": frozen,
        "selected": selection,
        "seals": seals,
        "concepts_sha256": CONCEPTS,
        "catalog_sha256": CATALOG,
        "panels_checked": len(panels),
        "clips_checked": sum(d["clips"] for d in panels.values()),
        "series_checked": sum(len(d["modes"]) for d in panels.values()),
        "definitions": {
            "rank": "Mean over informative pairs. For each label present on one side only, one point if that side's logit is higher, half for equal logits. lex averages over labels within a pair first. Counts record individual decisions.",
            "neg": "At least one V6 negative marker in the Spanish subtitle.",
            "q": "At least one opening or closing question mark in the subtitle.",
            "lex": "Lowercase token presence for the 361 fixed forms, excluding both operator axes.",
            "content": "Mean V9 multiset F1, excluding 18 frequent forms, fraction from 0 to 1.",
            "wer": "Total word edits divided by total reference words. Can exceed 1.",
            "exact_pairs": "Both nonempty references match, retaining both question marks. Inapplicable for novel.",
            "largest": "Episode with most clips in the filtered view. Ties resolved in panel order. A missing subgroup or undefined ranking is null.",
            "scope": "Recount from sealed results, no claim of linguistic adequacy or proof of media authenticity.",
        },
        "panels": panels,
    }


def self_test():
    """Use only synthetic inputs. Exercise both ranking orientations and all ties."""
    import tempfile

    concepts = ["@neg", "@q", "agua", "cielo", "tren"]
    refs = ["no agua", "agua tren", "¿Cielo?", "agua tren", "no", "no"]
    episodes = ["A", "A", "B", "B", "A", "A"]
    values = [
        [2.0, 0.0, 2.0, 0.0, 1.0],
        [0.0, 0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 2.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    hyp = [
        {"text": t, "terminated": True}
        for t in ["No agua.", "agua tren", "cielo", "agua tren", "no", "no"]
    ]
    data = {"outputs": hyp, "logits": values}
    modes = {
        m: data
        for m in [
            "real",
            "blank",
            "static",
            "reverse",
            "shuffle",
            "trim",
            "availability",
            "permuted",
            "prior",
        ]
    }
    keys = list("abcdef")
    freeze = sha("frozen")
    packet = {"keys": keys, "modes": modes, "frozen": freeze}
    validate_packet(packet, "novel", keys, freeze)
    unpaired = summarize("novel", episodes, refs, concepts, modes)["modes"]["real"][
        "all"
    ]
    verify(
        unpaired["rank"] is None and unpaired["exact_pairs"] is None, "novel pairing"
    )
    modes["swap"] = {k: [v[j ^ 1] for j in range(6)] for k, v in data.items()}
    validate_packet(packet, "dev", keys, freeze)
    results = summarize("dev", episodes, refs, concepts, modes)
    real = results["modes"]["real"]["all"]
    verify(
        real["rank"]["lex"]["accuracy"] == 0.5
        and real["rank"]["lex"]["wins"] == 3
        and real["rank"]["lex"]["decisions"] == 4,
        "macro lex",
    )
    verify(
        real["rank"]["neg"]["accuracy"] == 1.0 and real["rank"]["q"]["accuracy"] == 0.5,
        "operator orientations",
    )
    verify(
        real["exact_pairs"] == 2
        and real["exact_clips"] == 5
        and real["wer"] == 0
        and real["content"] == 4 / 6,
        "question and token handling",
    )
    verify(results["modes"]["swap"]["all"]["rank"]["neg"]["accuracy"] == 0, "inverse")
    held = results["modes"]["real"]["without_largest"]
    verify(
        held["n"] == 2
        and held["rank"]["lex"]["accuracy"] == 1
        and held["rank"]["neg"]["accuracy"] is None,
        "subgroup",
    )
    verify(
        quantities("agua agua tren", "agua tren río cielo")[1:] == (3, 3, False),
        "word edit counts",
    )
    verify(quantities("el agua agua", "agua de")[0] == 2 / 3, "multiset")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "synthetic.json"
        raw = json.dumps(packet).encode()
        p.write_bytes(raw)
        verify(read(p, sha(raw)) == packet, "JSON roundtrip")
        invalid = [
            (read, (p, sha("replaced"))),
            (validate_packet, (packet, "dev", keys[::-1], freeze)),
            (validate_packet, (packet, "dev", keys, sha("other model"))),
            (
                validate_packet,
                (dict(packet, modes=dict(modes, swap=data)), "dev", keys, freeze),
            ),
            (
                summarize,
                (
                    "dev",
                    episodes,
                    refs,
                    concepts,
                    {"real": dict(data, logits=[[float("nan")] * 5] * 6)},
                ),
            ),
        ]
        for op, args in invalid:
            try:
                op(*args)
            except ValueError:
                continue
            raise ValueError("invalid fixture passed")
    return {"synthetic": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("annotations.csv"))
    parser.add_argument("--run9", type=Path, default=Path("run9"))
    parser.add_argument("--r10", type=Path, default=Path("r10"))
    parser.add_argument("--self-test", action="store_true")
    a = parser.parse_args()
    result = self_test() if a.self_test else run(a.csv, a.run9, a.r10)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
