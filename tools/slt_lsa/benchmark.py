"""Measure one frozen run and export an anonymized worksheet for human review."""

import argparse
import csv
import json
import random
from pathlib import Path

from .corpus import catalog, cohort, key, sha
from .encode import pack, read
from .evaluate import evaluate, run
from .heldout import panel
from .model import Predictor
from .train import write
from .transfer import Temporal, digest


def verify_runs(folders):
    hashes = []
    for path in folders:
        info = Predictor(path).info
        if (
            info["arm"] != path.name
            or info["clips"] != 938
            or info["epochs"] != 24
            or info["seed"] != 191226
        ):
            raise ValueError("Unexpected experimental run")
        hashes.append([info["hashes"][k] for k in ("es.model", "training.json")])
    if len({tuple(v) for v in hashes}) != 1:
        raise ValueError("Mismatched training runs")


def water(model, root, out, rows, weights):
    src = {
        key(r): r
        for r in rows.values()
        if r["split"] == "test" and r["id"].startswith("agua-como-")
    }
    selected = {p.stem: src[p.stem] for p in root.glob("*.npz")}
    if len(selected) != 10:
        raise ValueError("incomplete Agua files")
    overlap = sorted(set(selected) & {key(r) for r in panel(rows)})
    encoder = Temporal(weights)
    arrays = {}
    audit = []
    for k in selected:
        d = read(root / (k + ".npz"))
        arrays[k] = pack(d, encoder)
        audit.append(
            dict(
                key=k,
                sha=d["video_sha"].item(),
                n=len(d["pos"]),
                hands=float(d["mask"][:, 17:59].mean()),
                also_in_test_panel=k in overlap,
            )
        )
    run(Predictor(model), out, selected, arrays, None)
    write(out / "audit.json", audit)


def export(out, rows):
    # Each rating starts with the unlabelled clip. The second file is for adjudication.
    src = {key(r): r for r in rows.values()}
    blind = []
    answers = []
    summary = {}
    for split in ["dev", "test", "train", "agua"]:
        summary[split] = {}
        for arm in ["fusion", "mask", "pose"]:
            loc = out / arm / split
            if not loc.is_dir():
                continue
            if (
                digest(loc / "sealed.json")
                != json.loads((loc / "seal.json").read_text())["hypotheses_sha256"]
            ):
                raise ValueError("Hypotheses changed")
            metrics = json.loads((loc / "metrics.json").read_text())
            scored = json.loads((loc / "scored.json").read_text())
            summary[split][arm] = {
                m: {k: v for k, v in data.items() if k != "pairs"}
                for m, data in metrics.items()
            }
            for mode, group in scored.items():
                for r in group:
                    code = sha(("|".join([split, arm, mode, r["key"]])).encode())[:16]
                    answers.append(
                        [
                            code,
                            split,
                            arm,
                            mode,
                            r["key"],
                            r["reference"],
                            r["hypothesis"],
                        ]
                    )
                    if mode == "real" and split == "test" and arm == "fusion":
                        blind.append(
                            [
                                code,
                                src[r["key"]]["video_url"],
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                            ]
                        )
    rng = random.Random(191226)
    rng.shuffle(blind)
    for file, fields, data in [
        (
            "revision_lsa.csv",
            [
                "codigo",
                "video_sin_referencia",
                "traduccion_independiente",
                "señante_visible",
                "acto",
                "roles",
                "polaridad",
                "cantidad",
                "ambiguedad",
            ],
            blind,
        ),
        (
            "cotejo.csv",
            [
                "codigo",
                "particion",
                "modelo",
                "entrada",
                "clip",
                "referencia",
                "generacion",
            ],
            answers,
        ),
    ]:
        with (out / file).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            for row in data:
                writer.writerow(
                    [
                        "'" + str(v)
                        if str(v).lstrip().startswith(("=", "+", "-", "@"))
                        else v
                        for v in row
                    ]
                )
    write(out / "summary.json", summary)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("store", type=Path)
    p.add_argument("independent", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arm", choices=["fusion", "pose", "mask", "export"], required=True)
    p.add_argument("--water", type=Path)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    verify_runs([a.runs / k for k in ["fusion", "pose", "mask"]])
    rows = catalog(a.csv)
    arm = a.arm
    model = a.runs / arm
    if arm == "export":
        export(a.out, rows)
        return
    development = [r for r in cohort(rows) if r["split"] == "dev"]
    for split, root, sel in [
        ("dev", a.store, development),
        ("test", a.independent, panel(rows)),
    ]:
        evaluate(model, a.out / arm / split, root, sel, split, arm == "fusion")
    if arm == "fusion":
        ids = {t["key"] for t in json.loads((model / "training.json").read_text())}
        training = [r for r in rows.values() if r["split"] == "train" and key(r) in ids]
        evaluate(model, a.out / arm / "train", a.store, training, "train", False)
        if a.water:
            water(model, a.water, a.out / arm / "agua", rows, a.weights)


if __name__ == "__main__":
    main()
