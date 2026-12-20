"""Fixed extension for the original 938-clip experiment. Never select by outcome."""

from collections import defaultdict

from .corpus import key, sha
from .heldout import panel


def seen_water(r):
    return r["id"].startswith("agua-como-tomar-conciencia-") and r["id"].rsplit("_", 1)[
        -1
    ] in {"2", "3", "4", "7", "10", "11", "12", "13", "14", "15"}


def extension(rows):
    seen = {key(r) for r in panel(rows)}
    extra = defaultdict(list)
    external = []
    for r in rows.values():
        if r["video_ref"] == "ultimo-momento-en-lsa-sismo-san-juan-18-enero-2021":
            external.append(r)
        if r["split"] != "test" or key(r) in seen:
            continue
        if seen_water(r):
            continue
        extra[r["video_ref"]].append(r)
    test = [
        r
        for ref in sorted(extra)
        for r in sorted(extra[ref], key=lambda r: sha(("SLT2/" + r["id"]).encode()))[
            :12
        ]
    ]
    if len(test) != 60 or len(external) != 3:
        raise ValueError("unexpected cohort")
    return test, sorted(external, key=key)


def disjoint(check, previous):
    for fields in (("key",), ("episode",), ("pose", "video")):
        values = {r[k] for r in previous for k in fields if r[k]}
        if any(not item[k] or item[k] in values for item in check for k in fields):
            raise ValueError("missing or repeated data across sets")


def main():
    import argparse
    import json
    from pathlib import Path

    from .corpus import catalog
    from .evaluate import audit, evaluate, interventions
    from .heldout import acquire

    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--prepare", type=Path, metavar="WEIGHTS")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", type=Path)
    p.add_argument("--models", nargs="+", type=Path)
    a = p.parse_args()
    test, external = extension(catalog(a.csv))
    if (
        sha("".join(key(r) for r in test + external).encode())
        != "47b3776b5827c033c9a7e621ac6e2eedf71b4daa6b2cb5bd31fee2b506dbf352"
    ):
        raise ValueError("unexpected evaluation order")
    if a.prepare:
        acquire(test + external, a.root, a.prepare, "cpu", a.jobs)
        interventions(a.root, test + external, a.prepare, "reserve")
    if a.models and a.out:
        frozen = None
        for model in a.models:
            train = json.loads((model / "training.json").read_text())
            if frozen is not None and frozen != train:
                raise ValueError("different training sets")
            frozen = train
            test_report = audit(test, a.root, train, "test")
            aux_report = audit(external, a.root, train, "train")
            disjoint(test_report, train)
            disjoint(aux_report, train + test_report)
        for model in a.models:
            for name, rows, split in [
                ("reserve", test, "test"),
                ("sanjuan", external, "train"),
            ]:
                evaluate(model, a.out / model.name / name, a.root, rows, split, True)
    elif not a.prepare or a.models or a.out:
        p.error("use --prepare WEIGHTS and/or --out OUT --models MODEL ...")


if __name__ == "__main__":
    main()
