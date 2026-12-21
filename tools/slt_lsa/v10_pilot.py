"""Rebuild the early 832-clip TRAIN ensemble and its 92 DEV predictions.

The pilot directory must be new. Only the 500-row screening checkpoints and
shared components are copied from the main run. The other detector seeds,
permutation control and availability control are rebuilt inside this directory.
No predictions from the later budget or repair selection are used.
"""

import argparse
import shutil
from pathlib import Path

from .corpus import sha
from .transfer import digest
from .v6_score import load
from .v9_data import save
from .v10_loop import DEV, cycle
from .v10_predict import batch_outputs, freeze, networks, panels, replay, verify_media

TRIAL = "ce6530fa024798eddb73fbda80561412c15a479a68f20b66f252acbf4770e32f"


def pilot(a):
    root = a.out
    if root.resolve().is_relative_to(a.source.resolve()):
        raise ValueError("pilot directory must be outside the main run")
    root.mkdir(parents=True)
    for name in ("reserve.json", "concepts.json", "train-1500.json"):
        shutil.copyfile(a.source / name, root / name)
    for name in ("direct", "operator", "language", "mil-500-61201", "pool-500-61201"):
        shutil.copytree(a.source / name, root / name)
    a.limit = 500
    a.screen = False
    a.wait = 0
    cycle(a)
    run = load(root / "selected.json")
    if (
        run["selected"]["n"] != 832
        or run["selected"]["budget"] != 500
        or len(run["events"]) != 1
    ):
        raise ValueError("not the first development panel")
    freeze(a, pilot=True)
    nets = networks(root)
    audit = panels(a)["dev"]
    keys = [r["key"] for r in audit]
    if len(audit) != 92 or sha("".join(keys).encode()) != DEV:
        raise ValueError("wrong DEV cohort")
    xs = verify_media(a.data, audit)
    packet = batch_outputs(xs, "dev", root, nets)
    packet["keys"] = keys
    replay(packet, xs, nets)
    dest = root / "trial.json"
    save(dest, packet)
    actual = digest(dest)
    print("DEV", len(keys), actual, flush=True)
    if actual != TRIAL:
        raise ValueError("pilot output differs from the archived repair experiment")


def main():
    p = argparse.ArgumentParser()
    for name in ("csv", "v8", "run9", "data", "poses", "source", "out"):
        p.add_argument(name, type=Path)
    pilot(p.parse_args())


if __name__ == "__main__":
    main()
