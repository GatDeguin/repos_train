"""Cross-panel replay, duration baseline and optional Spanish sentence diagnostics."""

import argparse
from pathlib import Path

import numpy as np

from .assessment import preference
from .corpus import catalog, key, sha
from .evidence import difference
from .language import REV, embeddings
from .localization import load
from .temporal_panel import replication
from .train import tokens, write
from .transfer import digest
from .unit_assessment import exclusive, rank, report, vocabulary_stats
from .unit_data import remaining
from .unit_panel import fresh


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def duration_scores(train, panel, words):
    # Smooth TRAIN occurrence rates at the test duration. No video or episode identity.
    def length(rows):
        return np.log([float(r["n_frames"]) / float(r["fps"]) for r in rows])

    weights = np.exp(
        -0.5 * ((length(panel)[:, None] - length(train)[None]) / 0.30) ** 2
    )
    ix = {w: i for i, w in enumerate(words)}
    y = np.zeros((len(train), len(words)), np.float32)
    for i, r in enumerate(train):
        y[i, [ix[w] for w in set(tokens(r["text"])) if w in ix]] = 1
    return (weights / weights.sum(1, keepdims=True)) @ y


def semantic(refs, hyp, episodes):
    if (
        len(hyp) % 2
        or refs.shape != hyp.shape
        or len(episodes) != len(refs)
        or episodes[::2] != episodes[1::2]
    ):
        raise ValueError("misaligned language data")
    real = (refs * hyp).sum(-1)
    cross = (refs * hyp[np.arange(len(hyp)) ^ 1]).sum(-1)

    def blocked(values):
        return {
            ep: float(values[np.array(episodes) == ep].mean())
            for ep in sorted(set(episodes))
        }

    delta = (real - cross).reshape(-1, 2).sum(1)
    return {
        "real": float(real.mean()),
        "exchanged": float(cross.mean()),
        "margin": delta.tolist(),
        "paired": preference(delta),
        "recordings": difference(blocked(real), blocked(cross)),
    }


def corpus_checks(a, b, c):
    all_rows = a + b + c
    for f in ("key", "video", "pose"):
        vals = [r[f] for r in all_rows if r[f]]
        require(len(set(vals)) == len(vals), "duplicate content across panels")
    eps = [{t["episode"] for t in rows} for rows in (a, b, c)]
    require(
        [len(e) for e in eps] == [50, 7, 5] and len(set.union(*eps)) == 62,
        "recording overlap",
    )


def run(csv, root, models, language=None, check=False):
    runs = root / "runs"
    folders = [runs / m for m in models]
    info = load(folders[0] / "model.json")
    all_rows = catalog(csv)
    source = {key(r): r for r in all_rows.values()}
    base = load(runs / "fusion" / "training.json")
    prior = load(runs / "plus3" / "training.json")
    training = load(folders[0] / "training.json")
    expected = [r["key"] for r in prior] + list(map(key, remaining(all_rows, prior)))
    require(
        expected == [r["key"] for r in training] and training[: len(prior)] == prior,
        "wrong training cohort",
    )
    train = [source[t["key"]] for t in training]
    df, _, _ = vocabulary_stats(all_rows, training, info)
    words = info["words"]
    dev, test = root / "round5dev", root / "round5"
    corpus_checks(
        training,
        load(dev / models[0] / "audit.json"),
        load(test / models[0] / "audit.json"),
    )
    texts = {}
    episodes = {}
    output = {}
    for path, fn in [(dev, replication), (test, fresh)]:
        name = path.name
        rows = fn(all_rows, base)
        summary = report(rows, all_rows, folders, path, True)
        q = exclusive(rows, set(words), df)
        baseline = rank(duration_scores(train, rows, words), words, q)
        output[name] = {
            "duration": {k: v for k, v in baseline.items() if k != "events"}
        }
        episodes[name] = [r["video_ref"] for r in rows]
        texts[name, "reference"] = [r["text"] for r in rows]
        for model in models:
            scored = load(path / model / "scored.json")["real"]
            require(
                [r["key"] for r in scored] == list(map(key, rows)), "misaligned rows"
            )
            texts[name, model] = [r["hypothesis"] for r in scored]
        require(summary["n"] == len(rows), "count mismatch")
    indices = {
        t: i
        for i, t in enumerate(dict.fromkeys(t for ts in texts.values() for t in ts))
    }
    cache = root / "sentence_vectors.npz"
    hashes = [sha(t.encode()) for t in indices]
    if language:
        if check:
            raise ValueError("check uses the sealed language results")
        vectors = embeddings(language, list(indices))
        np.savez_compressed(cache, revision=REV, hashes=hashes, vectors=vectors)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            require(
                f["revision"].item() == REV and f["hashes"].tolist() == hashes,
                "changed sentence order",
            )
            vectors = f["vectors"]
        require(
            vectors.shape == (len(indices), 384) and np.isfinite(vectors).all(),
            "bad sentence representations",
        )
        output["language_sha256"] = digest(cache)
        for name, eps in episodes.items():

            def get(m, group=name):
                return vectors[[indices[t] for t in texts[group, m]]].astype("f8")

            output[name]["semantic"] = {
                m: semantic(get("reference"), get(m), eps) for m in models
            }
    if check:
        require(
            load(root / "diagnostics.json") == output,
            "different independent diagnostics",
        )
    else:
        write(root / "diagnostics.json", output)
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--language", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    names = list(load(a.root / "round5" / "summary.json")["models"])
    run(a.csv, a.root, names, a.language, a.check)


if __name__ == "__main__":
    main()
