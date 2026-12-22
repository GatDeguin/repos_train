"""Post-opening falsification of all unique-profile hits. No new held-out data."""

from pathlib import Path

import numpy as np

from .localize_v30 import KEYS, LOCK, REFS, candidates, features, inputs
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v30_data import tokens
from .v30_score import STOP

LOC = "3260dcfd6b6f1044e14c348f4c4d6c5cad1f282aee8c632b38fdef296cf88a96"


def change(pair, center, kind):
    out = []
    for x in pair:
        z = x.copy()
        mid = round(center * 12.5)
        a, b = mid - 6, mid + 7
        verify(0 <= a < b <= len(z))
        if kind == "reverse":
            z[a:b] = z[a:b][::-1].copy()
        elif kind == "static":
            z[a:b] = x[mid]
        elif kind == "mix":
            z[a:b] = x[a:b][np.random.default_rng(3023).permutation(13)]
        else:
            raise ValueError(kind)
        out.append(z)
    return out


def run(root):
    loc = read(root / "r30/localize.json", LOC)["by"]
    meta = read(root / "r30/lock.json", LOCK)["tracks"]
    cap = read(root / "nuevo30/ref_hashes.json", REFS)
    raw = {k: inputs(root, k, meta[k]) for k in KEYS}
    desc = {k: features(p) for k, p in raw.items()}
    labels = {}
    for k in KEYS:
        fps = read(root / f"tracks30/{k}.json", meta[k])["fps"]
        labels[k] = [
            (r["frames"][0] / fps, r["frames"][1] / fps, set(tokens(r["text"])) - STOP)
            for r in read(root / f"nuevo30/refs/{k}.json", cap[k])
        ]
    checks = {}
    for k in KEYS:
        support = [(desc[j], labels[j]) for j in KEYS if k != j]
        for w, v in loc[k]["video"]["detail"].items():
            if not v["hits"] or len(v["same_profile"]) > 1:
                continue
            center = v["time"]
            row = inspect(support, raw[k], center, w, labels[k])
            checks[k + "_" + w] = row
    return save(
        root / "r30/ablate.json",
        {"code": digest(Path(__file__)), "after": LOC, "checks": checks},
    )


def inspect(support, pair, center, word, truth):
    def stats(q):
        t, profiles = candidates(support, features(q), "video")
        z = profiles[word][0]
        i = np.argmin(abs(t - center))
        loc = float(t[np.argmax(z)])
        rank = 1 + sum(other[i] > z[i] for other, n in profiles.values())
        return {
            "best": loc,
            "local": float(z[i]),
            "rank": int(rank),
            "candidates": len(profiles),
            "correct": any(a <= loc < b and word in words for a, b, words in truth),
        }

    original = stats(pair)
    verify(original["best"] == center)
    edits = {}
    for kind in ("reverse", "static", "mix"):
        target = stats(change(pair, center, kind))
        controls = [
            stats(change(pair, c, kind))
            for c in np.linspace(2, min(map(len, pair)) / 12.5 - 2, 12)
            if abs(center - c) > 2
        ]
        edits[kind] = {
            "target": target,
            "controls": controls,
            "retained": sum(y["best"] == center for y in controls),
        }
    return {
        "original": original,
        "edits": edits,
        "even": stats(pair[:1]),
        "odd": stats(pair[1:]),
    }


if __name__ == "__main__":
    print(run(Path(".")))
