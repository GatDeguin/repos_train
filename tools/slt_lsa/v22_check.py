"""Seal free generation first. The reference-assisted branch cannot select models."""

from . import v22_text as text
from .transfer import digest
from .v15_text_score import read
from .v21_check import OLD, fold_score
from .v21_data import labels, save
from .v21_score import summary
from .v21_select import MODES, words
from .v22 import UNITS, VISUAL, arrays, baseline, frozen
from .v22_data import PROTOCOL, data


def bundles(out, rows):
    artifacts = {}
    for unit in UNITS:
        for fold in range(5):
            folder = out / unit / str(fold)
            file = folder / "blind.json"
            sha = digest(file)
            b = read(file, sha)
            keys = [r["key"] for r in rows if r["fold"] == fold]
            if (
                b["visual"] != VISUAL
                or b["protocol"] != PROTOCOL
                or b["unit"] != unit
                or b["fold"] != fold
                or b["keys"] != keys
                or b["model"] != digest(folder / "model/config.json")
                or set(b["outputs"]) != {*MODES, "reverse"}
                or any(
                    len(v) != len(keys) or not all(isinstance(t, str) for t in v)
                    for v in b["outputs"].values()
                )
            ):
                raise ValueError("bad blind record")
            artifacts[f"{unit}/{fold}"] = sha
    return artifacts


def can_emit(decoder, ref):
    target = text.normalize(ref)
    try:
        ids = decoder.codec.encode(target)
    except ValueError:
        return False
    return len(ids) <= decoder.limit and words(decoder.codec.decode(ids)) == words(ref)


def passes(n, real):
    return (
        n >= 4
        and all(real["bilateral"].get(k) for k in ("neg", "question"))
        and real["abstentions"] == 0
    )


def evaluate(root, out, rows, artifacts, unit, diagnose):
    bank = read(root / "r14/data.json", OLD)
    keys = [r["key"] for r in rows]
    pairs = bank["pairs"]
    if [r["key"] for r in bank["clips"]] != keys[:453] or any(
        rows[i]["fold"] != rows[j]["fold"] for group in pairs.values() for i, j in group
    ):
        raise ValueError("pairs misaligned")
    refs = labels(root, rows)
    groups = {
        "all": list(range(len(rows))),
        "novel": [],
        "repeat": [],
        "can_emit": [],
        "novel_can_emit": [],
    }
    folds = {}
    predictions = {}
    for fold in range(5):
        ix = [i for i, r in enumerate(rows) if r["fold"] == fold]
        sub = [rows[i] for i in ix]
        folder = out / unit / str(fold)
        rec = read(folder / "blind.json", artifacts[f"{unit}/{fold}"])
        decoder = text.load(folder / "model")
        y = [refs[i] for i in ix]
        if diagnose:
            seq = arrays(out, fold, rows)
            pred = {"assisted": decoder.diagnose_bow([seq[i] for i in ix], y)}
        else:
            pred = rec["outputs"]
            pred["duration"] = baseline(root, fold, rec["keys"])["duration"]
        known = {words(t) for t, r in zip(refs, rows, strict=True) if r["fold"] != fold}
        for i in ix:
            new = words(refs[i]) not in known
            groups["novel" if new else "repeat"].append(i)
            if can_emit(decoder, refs[i]):
                groups["can_emit"].append(i)
                if new:
                    groups["novel_can_emit"].append(i)
        if not diagnose:
            folds[fold] = fold_score(
                sub, y, {k: pred[k] for k in (*MODES, "duration")}, known
            )
        for k, v in pred.items():
            predictions.setdefault(k, {}).update(zip(rec["keys"], v, strict=True))
    scores = {}
    for mode, bykey in predictions.items():
        save(out / unit / (mode + ".json"), bykey)
        stats = {}
        for tag, idx in groups.items():
            if not idx:
                continue
            chosen = sorted(idx)
            stats[tag] = summary(
                [refs[i] for i in chosen],
                [bykey[keys[i]] for i in chosen],
                set(),
                pairs if tag == "all" else {},
            )
            # No pooled vocabulary across folds. Do not report vocabulary-relative
            # fields of the generic summarizer, computed with an empty set.
            del stats[tag]["unseen_exact"], stats[tag]["copies"]
        scores[mode] = stats
    if diagnose:
        return {"scores": scores, "reference_supplied": True, "release": False}
    n = sum(f["pass"] for f in folds.values())
    return {
        "folds": folds,
        "scores": scores,
        "passed": n,
        "would_refit": passes(n, scores["real"]["all"]),
        "release": False,
    }


def review(root, out, diagnose=False):
    rows, _ = data(root)
    frozen(out)
    artifacts = bundles(out, rows)
    stamp = save(out / "blind_seals.json", artifacts)
    if diagnose:
        path = out / "decision.json"
        result = read(path, digest(path))
        if result["seals"] != stamp or not all(
            result["scores"][u] == digest(out / u / "summary.json") for u in UNITS
        ):
            raise ValueError("free score first")
    hashes = {}
    for unit in UNITS:
        report = evaluate(root, out, rows, artifacts, unit, diagnose)
        hashes[unit] = save(
            out / unit / ("diagnostic.json" if diagnose else "summary.json"), report
        )
        target = report["scores"]["assisted" if diagnose else "real"]
        print(
            unit,
            report.get("passed"),
            {
                k: target["novel"][k]
                for k in ["content", "wer", "exact_clips", "abstentions"]
            },
            target["all"]["bilateral"],
            flush=True,
        )
    if not diagnose:
        verdict = {
            u: read(out / u / "summary.json", s)["would_refit"]
            for u, s in hashes.items()
        }
        print(
            save(
                out / "decision.json",
                {
                    "seals": stamp,
                    "scores": hashes,
                    "would_refit": verdict,
                    "release": False,
                    "protocol": PROTOCOL,
                },
            ),
            flush=True,
        )
