"""Bounded V11 run or replay. A passing internal step never enables release."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch

from .transfer import digest
from .v6_score import load
from .v9_data import save
from .v10_predict import PANELS
from .v11 import Realizers
from .v11_realizer import ARMS, SEEDS
from .v11_score import decision
from .v11_text_score import CATALOG
from .v11_text_score import decision as text_decision

PARENT = "04ec85df09a857457b48183e679f9208bbe8b682"
BASELINE = "d9d83e5d5d3bc559bb8d72fd5853b1beec45970491a1356bbdaea3fee3e13020"
SEALS = "088d2c079208ecdfd22694fe5157955c7e69cfb0112c67e133c9a49a3d7a9f8c"


def call(stage, *args):
    subprocess.run(
        [sys.executable, "-m", "slt_lsa.v11_" + stage, *map(str, args)],
        check=True,
        env={
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
    )


def replay_language(out):
    """With no media, verify every sealed Spanish string from the recorded events."""
    torch.set_num_threads(1)
    model = Realizers(out)
    seals = load(out / "seals.json")
    for name in PANELS:
        path = out / (name + ".json")
        if digest(path) != seals[name]:
            raise ValueError("packet drift")
        packet = load(path)
        for k, events in packet["events"].items():
            if model.generate(events) != packet["modes"][k]:
                raise ValueError("surface realization changed")
        if model.generate(packet["events"]["real"], "bag") != packet["modes"]["bag"]:
            raise ValueError("bag output changed")
        for k, words in packet["assisted"].items():
            if model.generate(packet["reference_events"], k) != words:
                raise ValueError("assisted output changed")


def run(a):
    c, t, h, v, r = a.csv, a.training, a.run9, a.r10, a.out
    if (
        digest(c) != CATALOG
        or digest(v / "summary.json") != BASELINE
        or digest(v / "seals.json") != SEALS
    ):
        raise ValueError("wrong predecessor or catalog")
    record = r / "cycle.json"
    new = a.run
    if a.check and not record.is_file():
        raise ValueError("not a closed V11 cycle")
    if new:
        if r.exists() or not a.data or not a.poses:
            raise ValueError("choose a fresh output and supply --poses and --data")
        r.mkdir(parents=True)
        call("roles", c, t, r / "events.json")
        for arm in ARMS:
            for seed in SEEDS:
                call("realizer", c, t, r, "--arm", arm, "--seed", seed)
        call("holdout", c, t, r)
        call("text_score", c, t, r)
    call("holdout", c, t, r, "--replay")
    call("text_score", c, t, r, "--check")
    text = load(r / "text_summary.json")
    if not text["passed"] or not text_decision(text["all"], text["episodes"])["passed"]:
        raise ValueError("assisted generation did not pass, stop before video")
    if new:
        call("vision", c, t, a.poses, r / "events.json", r / "vision")
        call("predict", c, t, h, v, a.data, r)
        call("score", c, t, h, v, r)
    if a.data:
        call("predict", c, t, h, v, a.data, r, "--replay")
    call("score", c, t, h, v, r, "--check")
    replay_language(r)
    results = load(r / "summary.json")
    gate = decision(results)
    stored = load(r / "decision.json")
    if any(stored[k] != v for k, v in gate.items()):
        raise ValueError("decision drift")
    artifacts = [
        "events.json",
        "frozen.json",
        "model.json",
        "holdout_seal.json",
        "text_summary.json",
        "visual/seals.json",
        "seals.json",
        "decision.json",
        "summary.json",
        "vision/model.json",
    ]
    save(
        record,
        {
            "version": 11,
            "parent": PARENT,
            "baseline": BASELINE,
            "prior_seals": SEALS,
            "catalog": CATALOG,
            "training": digest(t),
            "artifacts": {k: digest(r / k) for k in artifacts},
            "text": text["decision"],
            "panels": {k: p["n"] for k, p in results.items()},
            "historical": True,
            "decision": gate,
            "next": "new_recording_required"
            if gate["historical_pass"]
            else "isolate_event_and_dependency_loss_on_train",
        },
    )
    print(
        "closed", digest(record), "detector replay from media", bool(a.data), flush=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("csv", "training", "run9", "r10", "out"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    for k in ("run", "close", "check"):
        mode.add_argument("--" + k, action="store_true")
    p.add_argument("--data", type=Path)
    p.add_argument("--poses", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
