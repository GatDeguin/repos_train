"""Sealed free translations, whole-clip assignment, and weak word localization."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .assessment import lexical_f1, preference
from .corpus import catalog, key, sha
from .encode import read
from .erase import MODES, intervals
from .evaluate import audit, generate, score
from .evidence import difference
from .localization import inputs, load, queries
from .model import Predictor
from .temporal_panel import replication
from .train import tokens, write
from .transfer import digest
from .unit_panel import fresh
from .units import bins, collate


def check_keys(rows):
    keys = list(map(key, rows))
    if (
        len(keys) != len(set(keys))
        or len(keys) % 2
        or any(r["video_ref"] != rows[i ^ 1]["video_ref"] for i, r in enumerate(rows))
    ):
        raise ValueError("invalid panel order")
    return keys


@torch.inference_mode()
def evidence(model, items):
    # Derive all proposal scores before reading any word in the evaluation references.
    positions = []
    presence = []
    lex = []
    for j in range(0, len(items), 12):
        batch = items[j : j + 12]
        x, sizes = collate([bins(z).half() for z in batch])
        m, local, scores, _ = model.net.encode(x, sizes)
        lex.append(m[2][:, model.net.unit_ids].numpy())
        if not model.net.enabled:
            continue
        presence.append(scores.numpy())
        for z, v in zip(batch, local.numpy(), strict=True):
            positions.append(
                np.stack([v[a // 4 : b // 4].max(0) for a, b in intervals(len(z))])
            )
    result = {"lex": np.concatenate(lex)}
    if positions:
        result.update(positions=np.stack(positions), presence=np.concatenate(presence))
    return result


def seal(rows, root, folder, out, split):
    keys = check_keys(rows)
    check = audit(rows, root, load(folder / "training.json"), split)
    net = Predictor(folder)
    out.mkdir(exist_ok=False, parents=True)
    write(out / "audit.json", check)
    files = ["audit.json", "sealed.json"]
    records = []
    by = {}
    for mode in MODES:
        data = inputs(root, keys, mode)
        by[mode] = generate(net, list(data.items()))
        if net.units and mode in ("real", "blank", "reverse", "static", "no_rgb"):
            name = mode + ".npz"
            ev = evidence(net, list(data.values()))
            np.savez_compressed(out / name, keys=keys, words=net.info["words"], **ev)
            files.append(name)
    by["swap"] = {k: by["real"][keys[i ^ 1]] for i, k in enumerate(keys)}
    for mode, data in by.items():
        for k in keys:
            pred = data[k]
            records.append(
                {
                    "key": k,
                    "mode": mode,
                    "hypothesis": pred["text"],
                    "ending": pred["ending"],
                    "mean_logp": pred["mean_logp"],
                }
            )
    write(out / "sealed.json", records)
    write(
        out / "seal.json",
        {
            "files": {f: digest(out / f) for f in files},
            "manifest": digest(folder / "model.json"),
        },
    )
    print("sealed", folder.name, len(records), flush=True)


def verify(out, folder, rows):
    seal = load(out / "seal.json")
    info = load(folder / "model.json")
    files = {"audit.json", "sealed.json"}
    if info["version"] == 5:
        files.update(
            m + ".npz" for m in ("real", "blank", "reverse", "static", "no_rgb")
        )
    if (
        set(seal["files"]) != files
        or seal["manifest"] != digest(folder / "model.json")
        or any(digest(out / f) != seal["files"][f] for f in files)
        or any(digest(folder / f) != h for f, h in info["hashes"].items())
    ):
        raise ValueError("model or predictions changed")
    keys = check_keys(rows)
    seen = load(out / "audit.json")
    if [r["key"] for r in seen] != keys or any(
        t["episode"] != sha(r["video_ref"].encode())
        for t, r in zip(seen, rows, strict=True)
    ):
        raise ValueError("misaligned audit")
    training = load(folder / "training.json")
    for field in ["episode", "key", "pose", "video"]:
        a = [r[field] for r in seen]
        if (
            not all(a)
            or set(a).intersection(t[field] for t in training)
            or (field != "episode" and len(a) != len(set(a)))
        ):
            raise ValueError("training overlap or duplicate")
    for f in files:
        if f.endswith(".npz"):
            z = read(out / f)
            if z["keys"].tolist() != keys or z["words"].tolist() != info["words"]:
                raise ValueError("wrong axis order")
            names = {"lex", "positions", "presence"} if info["enabled"] else {"lex"}
            if set(z) != {"words", "keys", *names}:
                raise ValueError("unexpected maps")
            for n in names:
                expected = (
                    (len(keys), 4, len(info["words"]))
                    if n == "positions"
                    else (len(keys), len(info["words"]))
                )
                if z[n].shape != expected or not np.isfinite(z[n]).all():
                    raise ValueError("invalid score tensor")
    records = load(out / "sealed.json")
    if len(records) != len(rows) * (len(MODES) + 1) or any(
        [r["key"] for r in records if r["mode"] == mode] != keys
        for mode in [*MODES, "swap"]
    ):
        raise ValueError("mismatched records")
    real = [t["hypothesis"] for t in records if t["mode"] == "real"]
    if [t["hypothesis"] for t in records if t["mode"] == "swap"] != [
        real[i ^ 1] for i in range(len(real))
    ]:
        raise ValueError("incorrect exchanges")
    return records


def vocabulary_stats(rows, training, model):
    index = {key(r): r for r in rows.values() if r["split"] == "train"}
    texts = []
    for r in training:
        t = index[r["key"]]
        if r["episode"] != sha(t["video_ref"].encode()):
            raise ValueError("invalid episode")
        texts.append(tokens(t["text"]))
    count = Counter(w for ts in texts for w in set(ts))
    return (
        count,
        {w for w, n in count.items() if n >= len(training) * 0.1},
        set(model["words"]),
    )


def lexical(preds, common):
    values = {}
    by = {}
    for mode, group in preds.items():
        numbers = [lexical_f1(r["reference"], r["hypothesis"], common) for r in group]
        episodes = defaultdict(list)
        for r, v in zip(group, numbers, strict=True):
            episodes[r["episode"]].append(v)
        by[mode] = {k: float(np.mean(v)) for k, v in episodes.items()}
        values[mode] = numbers
    own = np.asarray(values["real"])
    delta = own - np.asarray(values["swap"])
    return {
        "means": {k: float(np.mean(v)) for k, v in values.items()},
        "per_clip": values,
        "paired": preference(delta.reshape(-1, 2).sum(1)),
        "episode_means": by,
        "against_swap": difference(by["real"], by["swap"]),
    }


def exclusive(rows, words, df):
    texts = [set(tokens(r["text"])) for r in rows]
    return [
        sorted((t - texts[i ^ 1]) & words, key=lambda w: (df[w], w))
        for i, t in enumerate(texts)
    ]


def strict_pairs(preds, unique):
    details = []
    for i in range(0, len(unique), 2):
        if not unique[i] or not unique[i + 1]:
            continue
        w, v = unique[i][0], unique[i + 1][0]
        row = {"index": i, "words": [w, v]}
        for mode, group in preds.items():
            a, b = (tokens(z["hypothesis"]) for z in group[i : i + 2])
            row[mode] = [w in a and v not in a, v in b and w not in b]
        details.append(row)
    return {
        "eligible": len(details),
        "both": {m: sum(all(r[m]) for r in details) for m in preds},
        "sides": {m: sum(sum(r[m]) for r in details) for m in preds},
        "records": details,
    }


def rank(values, words, unique):
    ix = {w: i for i, w in enumerate(words)}
    margins = []
    joint = []
    events = []
    for i, terms in enumerate(unique):
        for w in terms:
            d = float(values[i, ix[w]] - values[i ^ 1, ix[w]])
            margins.append(d)
            events.append({"i": i, "w": w, "d": d})
        if i % 2 == 0 and terms and unique[i + 1]:
            a, b = ix[terms[0]], ix[unique[i + 1][0]]
            joint.append(
                float(
                    (values[i, a] - values[i + 1, a])
                    + (values[i + 1, b] - values[i, b])
                )
            )
    result = preference(margins)
    result.update(
        joint=preference(joint),
        events=events,
        accuracy=(result["wins"] + 0.5 * result["ties"]) / len(margins)
        if margins
        else None,
    )
    return result


def localize(rows, preds, raw):
    v = {w: i for i, w in enumerate(raw["words"])}
    heat = raw["positions"]
    out = []
    for i, r in enumerate(rows):
        for pos, w in queries(r["text"], v):
            a = int(heat[i, :, v[w]].argmax())
            b = int(heat[i ^ 1, :, v[w]].argmax())
            original = w in tokens(preds["real"][i]["hypothesis"])
            missing = [
                j
                for j in range(4)
                if w not in tokens(preds["erase" + str(j)][i]["hypothesis"])
            ]
            out.append(
                {
                    "index": i,
                    "word": w,
                    "position": pos,
                    "proposed": a,
                    "other": b,
                    "present": original,
                    "missing": missing,
                    "strict": original and missing == [a],
                    "exchanged": original and missing == [b],
                    "last": original and missing == [3],
                }
            )
    return dict(
        n=len(out),
        segments=np.bincount([q["proposed"] for q in out], minlength=4).tolist(),
        **{
            k: sum(r[k] for r in out)
            for k in ["present", "strict", "exchanged", "last"]
        },
        records=out,
    )


def report(rows, catalog_rows, folders, out, check=False):
    first = folders[0]
    principal = load(first / "model.json")
    training = load(first / "training.json")
    df, common, words = vocabulary_stats(catalog_rows, training, principal)
    unique = exclusive(rows, words, df)
    source = {key(r): r for r in rows}
    result = {
        "common": sorted(common),
        "n": len(rows),
        "eligible_pairs": sum(
            bool(a and b) for a, b in zip(unique[::2], unique[1::2], strict=True)
        ),
        "models": {},
    }

    def save(p, data):
        if check:
            if load(p) != data:
                raise ValueError("scores changed " + str(p))
        else:
            write(p, data)

    if not principal.get("enabled"):
        raise ValueError("first folder must be the unit model")
    for folder in folders:
        path = out / folder.name
        info = load(folder / "model.json")
        records = verify(path, folder, rows)
        if load(path / "audit.json") != load(out / first.name / "audit.json"):
            raise ValueError("different panel")
        metrics, preds = score(records, source)
        save(path / "scored.json", preds)
        save(path / "metrics.json", metrics)
        perf = {
            k: lexical(preds, remove)
            for k, remove in [("full", set()), ("content", common)]
        }
        save(path / "lexical.json", perf)
        strict = strict_pairs(preds, unique)
        save(path / "pairs.json", strict)
        summary = {
            "generation": {k: v["all"] for k, v in metrics.items()},
            "strict": {k: v for k, v in strict.items() if k != "records"},
        }
        summary.update(
            {
                name: {
                    k: v
                    for k, v in vals.items()
                    if k not in ("per_clip", "episode_means")
                }
                for name, vals in perf.items()
            }
        )
        if info["version"] == 5:
            net = Predictor(folder)
            vocab = {net.sp.decode([i]) for i in range(4, len(net.sp))}
            refs = [tokens(r["text"]) for r in rows]
            summary["coverage"] = {
                "known": sum(w in vocab for t in refs for w in t),
                "total": sum(map(len, refs)),
                "complete": sum(set(t) <= vocab for t in refs),
            }
            own = exclusive(rows, set(info["words"]), df)
            summary["ranking"] = {}
            for m in ["real", "static", "reverse", "blank", "no_rgb"]:
                z = read(path / (m + ".npz"))
                for k in ["lex", "presence"]:
                    if k not in z:
                        continue
                    res = rank(z[k], z["words"], own)
                    if m == "real":
                        save(path / ("rank_" + k + ".json"), res)
                    summary["ranking"][m + "_" + k] = {
                        k: v for k, v in res.items() if k != "events"
                    }
                if info["enabled"] and m == "real":
                    loc = localize(rows, preds, z)
                    summary["localization"] = {
                        k: v for k, v in loc.items() if k != "records"
                    }
                    save(path / "queries.json", loc)
        result["models"][folder.name] = summary
        print(
            folder.name,
            metrics["real"]["all"]["word_f1"],
            perf["content"]["means"]["real"],
            perf["content"]["means"]["swap"],
            flush=True,
        )
    # Same dataset and tokenizer are required for attributing a change to the local objective.
    if len(folders) > 1:
        control = folders[1]
        info = load(control / "model.json")
        if (
            info.get("enabled") is not False
            or any(
                info[k] != principal[k] for k in ["words", "seed", "epochs", "unit_ids"]
            )
            or any(
                info["hashes"][f] != principal["hashes"][f]
                for f in ["training.json", "es.model"]
            )
        ):
            raise ValueError("incompatible control model")
        a, b = [load(out / f.name / "lexical.json") for f in [first, control]]
        result["against_global"] = {
            t: difference(a[t]["episode_means"]["real"], b[t]["episode_means"]["real"])
            for t in a
        }
    save(out / "summary.json", result)
    return result


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "original", "cache", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--dev", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--rescore", action="store_true")
    a = p.parse_args()
    data = catalog(a.csv)
    rows = (replication if a.dev else fresh)(data, load(a.original))
    expected = (
        "a26f83501883f39de8fc0865c2e909d767f51eaaf1887ab118ea29e7500a99c9"
        if a.dev
        else "f373b44dd897754b528323b73b6e92aee017af54eb8cf3688d0f4b835b38340c"
    )
    if sha("".join(check_keys(rows)).encode()) != expected or len(
        {f.name for f in a.models}
    ) != len(a.models):
        raise ValueError("ambiguous run")
    if not a.check and not a.rescore:
        for folder in a.models:
            seal(
                rows,
                a.cache / "rgb",
                folder,
                a.out / folder.name,
                "dev" if a.dev else "test",
            )
    report(rows, data, a.models, a.out, a.check)


if __name__ == "__main__":
    main()
