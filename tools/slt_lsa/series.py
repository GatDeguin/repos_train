"""Train and check the trajectory models after replay, or audit existing results."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .corpus import catalog, hub, key
from .evaluate import aggregate, score
from .model import Predictor
from .train import write
from .transfer import digest

ARMS = ["trajectory", "trajectory_pose", "trajectory_rank"]


def load(path):
    return json.loads(path.read_bytes())


def verify(csv, runs, out):
    source = {key(r): r for r in catalog(csv).values()}
    train = load(runs / "trajectory" / "training.json")
    common = list(train)
    result = {}
    sets = ["dev", "test", "reserve", "matched", "sanjuan"]
    for split in sets:
        common.extend(load(out / "trajectory" / split / "audit.json"))
    for field in ("key", "pose", "video"):
        hashes = [item[field] for item in common if item[field]]
        if len(hashes) != len(set(hashes)):
            raise ValueError("duplicate across sets")
    if len(common) != 1268:
        raise ValueError("incomplete study")
    for arm in [*ARMS, "fusion", "mask"]:
        folder = runs / arm
        model = Predictor(folder)
        if load(folder / "training.json") != train:
            raise ValueError("training data changed")
        combined = []
        checked = []
        for split in [
            "reserve",
            "matched",
            "recheck",
            "sanjuan",
            "dev",
            "test",
            "train",
            "pixels",
        ]:
            dest = out / arm / split
            if not dest.exists() and (
                split in ["train", "pixels"]
                or (arm not in ARMS and split in ["test", "dev"])
            ):
                continue
            seal = load(dest / "seal.json")
            if (
                digest(dest / "sealed.json") != seal["hypotheses_sha256"]
                or seal["weights"] != model.info["hashes"]
            ):
                raise ValueError("predictions or weights changed")
            metrics, rows = score(load(dest / "sealed.json"), source)
            if metrics != load(dest / "metrics.json") or rows != load(
                dest / "scored.json"
            ):
                raise ValueError("post-generation metrics changed")
            if split in sets and load(dest / "audit.json") != load(
                out / "trajectory" / split / "audit.json"
            ):
                raise ValueError("different input between models")
            if split in ["reserve", "matched"]:
                combined.extend(rows["real"])
            checked.append(split)
        if len({r["key"] for r in combined}) != 120 or len(combined) != 120:
            raise ValueError("unexpected 120-clip union")
        result[arm] = {"checked": checked, "combined": aggregate(combined)}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path, help="completed replay folder")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    w = a.work.resolve()
    runs = w / "runs"
    weights = w / "weights"
    csv = w / "annotations.csv"
    out = (a.out or w / "series").resolve()
    if not a.audit_only and any(
        (path / ".git").exists() for path in [w, *w.parents, out, *out.parents]
    ):
        raise ValueError("use private storage outside Git")

    def call(*args):
        subprocess.run(
            [sys.executable, str(hub.ROOT / "tools/slt_lsa_cli.py"), *map(str, args)],
            check=True,
        )

    if not a.audit_only:
        if out.exists():
            raise ValueError("use a new results folder")
        for arm in ARMS:
            model = runs / arm
            call("trajectory", csv, w / "store", model, "--arm", arm)
            for name, root in [("dev", w / "store"), ("test", w / "independent")]:
                call(
                    "evaluate",
                    csv,
                    root,
                    "--split",
                    name,
                    "--model",
                    model,
                    "--out",
                    out / arm / name,
                    "--controls",
                )
            call(
                "contrast",
                w / "independent",
                weights,
                model,
                out / arm / "test",
                out / arm / "contrast.json",
            )
            if arm != "trajectory_pose":
                call(
                    "evaluate",
                    csv,
                    w / "store",
                    "--split",
                    "train",
                    "--model",
                    model,
                    "--out",
                    out / arm / "train",
                )
        models = [runs / a for a in [*ARMS, "fusion", "mask"]]
        for stage, root in [("reserve", w / "fresh"), ("paircheck", w / "paired")]:
            call(
                stage,
                csv,
                root,
                "--prepare",
                weights,
                "--out",
                out,
                "--models",
                *models,
            )
        call("recheck", csv, w / "fresh", weights, out, *models)
        call(
            "pixels", csv, w / "independent", weights, w / "repixels", out, *models[:-1]
        )
    summary = verify(csv, runs, out)
    if not a.audit_only:
        write(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
