"""Reproduce the fixed experiment locally, without any upload or GitHub write."""

import argparse
import subprocess
import sys
from pathlib import Path

from .benchmark import export
from .camera import prepare_folder
from .corpus import catalog, hub
from .train import write
from .transfer import download


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path, help="empty private folder outside Git")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--archives", type=Path, help="folder with the four private T73D pose archives"
    )
    src.add_argument(
        "--cohort-file", type=Path, help="private JSON list of historical TRAIN ids"
    )
    p.add_argument("--water-videos", type=Path, help="ten original Agua MP4 files")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    w = a.work.resolve()
    if any((path / ".git").exists() for path in [w, *w.parents]):
        raise ValueError("use private storage outside Git")
    if w.exists() and any(w.iterdir()):
        raise ValueError("use a fresh directory")
    w.mkdir(parents=True, exist_ok=True)
    store = w / "store"
    test = w / "independent"
    weights = w / "weights"
    runs = w / "runs"
    out = w / "results"

    def call(*args):
        subprocess.run(
            [sys.executable, str(hub.ROOT / "tools/slt_lsa_cli.py"), *map(str, args)],
            check=True,
        )

    download(weights)
    csv = w / "annotations.csv"
    csv.write_bytes(hub.get(hub.SOURCE["lsat"]["annotations"]))
    rows = catalog(csv)
    if a.archives:
        call("corpus", csv, store, "--t73", a.archives, "--jobs", a.jobs)
    else:
        call(
            "corpus",
            csv,
            store,
            "--manifest",
            a.cohort_file,
            "--media",
            "pose",
            "--jobs",
            a.jobs,
        )
        call("corpus", csv, store, "--jobs", a.jobs)
    call("prepare", csv, store, weights, "--pose-only-ok", "--device", a.device)
    call("encode", store, weights, "--device", a.device)
    for arm in ["fusion", "pose", "mask"]:
        call("train", csv, store, runs / arm, "--arm", arm, "--device", a.device)
    call("heldout", csv, test, weights, "--jobs", a.jobs, "--device", a.device)
    for split, root in [("dev", store), ("test", test)]:
        call(
            "evaluate",
            csv,
            root,
            "--split",
            split,
            "--weights",
            weights,
            "--prepare-controls",
        )
    if a.water_videos:
        prepare_folder(a.water_videos, w / "water", weights)
    for arm in ["fusion", "pose", "mask"]:
        extra = ["--water", w / "water", "--weights", weights] if a.water_videos else []
        call("benchmark", csv, store, test, runs, out, "--arm", arm, *extra)
    export(out, rows)
    write(out / "status.json", dict(finished=True, production=False))


if __name__ == "__main__":
    main()
