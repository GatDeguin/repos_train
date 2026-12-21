"""Reference-only representability audit of the frozen V8 word vocabulary.

The lexical bounds ignore the maximum generation length. The semantic bound
only removes eligible pairs that require a literal V8 cannot possibly print.
The two projections of the reference are diagnostic examples, never bounds,
training targets or actual model outputs. No V9 prediction is loaded.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .corpus import catalog, key, sha
from .train import tokens, write
from .v6 import Vocabulary
from .v6_score import COMMON, load
from .v6_train import SOURCE
from .v8_contrast import _frame, describe_many, successes
from .v8_score import TOPIC

EXTRA = (
    "09052021_85",
    "09052021_86",
    "16052021_407",
    "16052021_408",
    "17012021_228",
    "17012021_257",
    "10012021_178",
    "10012021_181",
    "10012021_186",
    "10012021_208",
)
VIEWS = ("test", "unseen", "fresh_test", "dev", "fresh_dev", "pixels")


def panels(csv, base):
    rows = {key(r): r for r in catalog(csv).values()}
    sums = dict(
        line.strip().split("  ")[::-1]
        for line in (base / "SHA256SUMS.txt").read_text().splitlines()
    )

    def obj(file):
        if sha((base / file).read_bytes()) != sums[file]:
            raise ValueError("V8 input changed")
        return load(base / file)

    def keys(file, split):
        records = obj(file)
        ids = [r["key"] for r in records]
        if len(set(ids)) != len(ids) or any(
            rows[k]["split"] != split
            or sha(rows[k]["video_ref"].encode()) != r["episode"]
            for k, r in zip(ids, records, strict=True)
        ):
            raise ValueError("split or recording")
        return ids

    prior = keys("run8/training.json", "train")
    fit = keys("run7/training.json", "train")
    extra = []
    for suffix in EXTRA:
        (k,) = [k for k in prior if rows[k]["id"].endswith(suffix)]
        extra.append(k)
    if len(prior) != 6744 or len(fit) != 360 or not set(fit).issubset(prior):
        raise ValueError("prior cardinality")
    views = {}
    audit = {}
    summary = obj("run8/summary.json")
    for p in VIEWS:
        split = "test" if p in ("unseen", "test", "fresh_test") else "dev"
        if p == "pixels":
            # Re-tracked MP4 subset includes both held-out partitions.
            ids = [r["key"] for r in obj("run8/pixels/audit.json")]
            if not set(ids).issubset(audit["test"] + audit["dev"]):
                raise ValueError("pixel subset")
        else:
            ids = keys("run8/" + p + "/audit.json", split)
        audit[p] = ids
        for name in (p + "_filtered", p):
            if name in summary:
                indices = summary[name]["indices"]
                if len(indices) != summary[name]["n"] or any(
                    j ^ 1 != indices[i ^ 1] for i, j in enumerate(indices)
                ):
                    raise ValueError("broken pairs")
                views[name] = [ids[i] for i in indices]
    topic = obj("run8/topic.json")
    for split, checksum in TOPIC.items():
        group = topic[split]
        if sha(json.dumps(group["pairs"], separators=(",", ":")).encode()) != checksum:
            raise ValueError("topic labels")
        ids = [audit[p][i] for p, i in group["sources"]]
        pool = views[split + "_filtered"] + views["fresh_" + split + "_filtered"]
        if ids != [pool[k] for i, j, _ in group["pairs"] for k in (i, j)]:
            raise ValueError("topic sources")
        views["topic_" + split] = ids
    views.update(
        train_minimal=extra[:6],
        train_quantity=extra[2:4],
        train_action=extra[4:6],
        train_referent=extra[:2],
        train_access=extra[6:],
        train_10=extra,
        train_360=fit,
        train_368=list(dict.fromkeys(fit + extra)),
        train_6744=prior,
    )
    if len(views["train_368"]) != 368:
        raise ValueError("fit plus eight")
    return rows, views


def normalize(text):
    return re.findall(r"\w+|[¿?]", text.lower())


def render(seq):
    return " ".join(seq).replace("¿ ", "¿").replace(" ?", "?").strip()


def record(vocab, allowed, text):
    normalized = normalize(text)
    ids = vocab.encode(text)[1:-1]
    kept = [w for w in normalized if w in allowed]
    if len(ids) != len(normalized) or any(
        (idx == 3) != (w not in allowed) or (idx != 3 and vocab.table[idx] != w)
        for idx, w in zip(ids, normalized, strict=True)
    ):
        raise ValueError("not a one-token word vocabulary")
    projected = vocab.decode([idx for idx in ids if idx != 3])
    if projected != render(kept):
        raise ValueError("unexpected projection")
    return text, render(normalized), projected, tuple(ids)


def lexical(group, records, allowed):
    allwords, content, missing = Counter(), Counter(), Counter()
    affected, affected_content, missing_count, scores = [], [], [], []
    seen = defaultdict(lambda: defaultdict(list))
    for k in group:
        ref, normalized, _, ids = records[k]
        seen[ids][normalized].append(k)
        seq = tokens(ref)
        terms = [w for w in seq if w not in COMMON]
        absent = [w for w in seq if w not in allowed]
        n = sum(w in allowed for w in terms)
        if absent:
            affected.append(k)
        if n < len(terms):
            affected_content.append(k)
        missing_count.append(len(absent))
        allwords.update(seq)
        content.update(terms)
        missing.update(absent)
        # At most n matches. Adding non-matches can only decrease F1.
        scores.append(2 * n / max(1, len(terms) + n))
    collisions = [list(v.values()) for v in seen.values() if len(v) > 1]
    return {
        "clips": len(group),
        "words": allwords.total(),
        "word_types": len(allwords),
        "missing_words": missing.total(),
        "missing_types": len(missing),
        "clips_with_missing_words": len(affected),
        "content_words": content.total(),
        "missing_content_words": sum(missing[w] for w in content),
        "clips_with_missing_content": len(affected_content),
        "exact_words_max_clips": len(group) - len(affected),
        "wer_min": missing.total() / max(1, allwords.total()),
        "content_f1_max": mean(scores),
        "distinct_normalized": sum(len(x) for x in seen.values()),
        "distinct_id_sequences": len(seen),
        "collision_groups": len(collisions),
        "collision_distinct_texts": sum(map(len, collisions)),
        "collision_clips": sum(len(keys) for v in collisions for keys in v),
        "collision_key_groups": collisions,
        "missing_by_clip": missing_count,
    }


def semantic(group, records, desc, allowed, paired):
    ref, normalized, projected, _ = zip(*(records[k] for k in group), strict=True)
    eligible = [i for i, t in enumerate(ref) if desc[t]["eligible"]]

    def lost(t):
        # V8 matches lowercased proper names and the amount surface exactly.
        # Words remain separated by whitespace or question punctuation. A
        # required word that is not even a substring of an allowed token
        # cannot be emitted, even if the parser splits a token differently.
        d = desc[t]
        mandatory = d["referent"] + [t[0] for t in d["quantity"]]
        return any(
            re.fullmatch(r"\w+", w)
            and w not in allowed
            and not any(w in word for word in allowed)
            for w in mandatory
        )

    blocked = {i for i in eligible if lost(ref[i])}
    r = {
        "eligible_clips": len(eligible),
        "literal_blocked_clips": len(blocked),
        "normalized_reference_hits": sum(
            _frame(desc[ref[i]], desc[normalized[i]]) for i in eligible
        ),
        "omit_unk_hits": sum(
            _frame(desc[ref[i]], desc[projected[i]]) for i in eligible
        ),
    }
    if paired:
        possible = set(successes(ref, ref, desc))
        impossible = possible & {i // 2 for i in blocked}
        intact = [
            i
            for i in range(0, len(group), 2)
            if normalized[i] == projected[i] and normalized[i + 1] == projected[i + 1]
        ]
        norm_pairs = set(successes(ref, normalized, desc))
        projected_pairs = set(successes(ref, projected, desc))
        if projected_pairs & impossible:
            raise ValueError("contradictory surface bound")
        r.update(
            pairs=len(group) // 2,
            exact_words_max_pairs=len(intact),
            eligible_pairs=len(possible),
            literal_blocked_pairs=len(impossible),
            literal_blocked_indices=sorted(impossible),
            semantic_pairs_upper_bound=len(possible) - len(impossible),
            normalized_reference_pairs=len(norm_pairs),
            omit_unk_pairs=len(projected_pairs),
            lost_after_omission=len(norm_pairs - projected_pairs),
            gained_after_omission=len(projected_pairs - norm_pairs),
        )
    return r


def main():
    p = argparse.ArgumentParser()
    for name in ("csv", "base", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows, views = panels(a.csv, a.base)
    path = a.base / "run8/V61201/es.model"
    if sha(path.read_bytes()) != SOURCE["es.model"]:
        raise ValueError("vocabulary digest")
    vocab = Vocabulary(path)
    allowed = set(vocab.table[4:])
    if len(allowed) != len(vocab) - 4 or not all(
        re.fullmatch(r"\w+|[¿?]", w) for w in allowed
    ):
        raise ValueError("word vocabulary required")
    records = {
        k: record(vocab, allowed, rows[k]["text"])
        for k in dict.fromkeys(k for v in views.values() for k in v)
    }
    result = {}
    for name, group in views.items():
        result[name] = lexical(group, records, allowed)
    parsed = {}
    for name, group in views.items():
        texts = dict.fromkeys(
            t for k in group for t in records[k][:3] if t not in parsed
        )
        parsed.update(describe_many(texts))
        paired = name not in ("train_access", "train_10", "train_368", "train_6744")
        result[name]["semantic"] = semantic(group, records, parsed, allowed, paired)
        result[name]["keys"] = group
        print(
            name,
            len(group),
            result[name]["clips_with_missing_words"],
            result[name]["semantic"],
            flush=True,
        )
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out / "coverage.json", result)


if __name__ == "__main__":
    main()
