"""Rebuild V17 and V18 without any episodes from the V19 panels."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_train import configure
from .v17_features import features
from .v17_train import PLAN, SEEDS, cohort, pose, readnet
from .v17_train import train as stable
from .v18_train import train as specific

RULE = Path(__file__).resolve().parents[2] / "research/SLT_V19_PROTOCOL.md"
STAMP = "da6ed484477928a204565b68ce75f83c0f1e9c6e9b6c21fecda7011894c63ee6"
DATA = "12d3ea201a324ee007b936fad5f0a198d38c9ed0adc906059fca044c1717446f"
PAIRS = "bbad3439bc875b2d4b4e451313518cc044f97af30b103a015d67f7062c25e47a"
NEAR = "2a8014057f6720c967bd2e10ff5bd1a0fb278ec7357dba38f1d168c2b7d661eb"


def inventory(root):
    if digest(RULE) != STAMP:
        raise ValueError("changed design")
    return (
        verified_json(root / "r19/data.json", DATA)["clips"],
        verified_json(root / "r19/plan.json", PAIRS),
        verified_json(root / "near19/plan.json", NEAR),
    )


def split(rows, clips, near):
    blocked = {c["episode"] for c in clips}
    blocked.update(
        v["episode"] for tag in ("train", "dev") for s in near[tag] for v in s["views"]
    )
    groups = {r["group"] for r in rows if r["episode"] in blocked}
    return [i for i, r in enumerate(rows) if r["group"] not in groups], sorted(blocked)


def run(root, check=False):
    configure()
    clips, _, near = inventory(root)
    source = cohort(root)["clips"]
    ids, blocked = split(source, clips, near)
    rows = [source[i] for i in ids]
    if len(rows) != 216 or {r["key"] for r in rows} & {r["key"] for r in clips}:
        raise ValueError("changed support")
    plan = verified_json(root / "refs17/plan.json", PLAN)["train"]["neg"]
    data = [features(pose(root, c)) for c in rows]
    out = root / "r19"
    cards = {}
    for name, fn, mode in (("v17", stable, "stable"), ("v18", specific, "v18")):
        for seed in SEEDS:
            net, h, *_ = fn(rows, data, plan, mode, seed)
            path = out / f"{name}-{seed}.safetensors"
            if not check and not path.exists():
                save_file(net.state_dict(), str(path))
            partner = readnet(path)
            if any(
                not torch.equal(w, partner.state_dict()[k])
                for k, w in net.state_dict().items()
            ):
                raise ValueError("refit drift")
            cards[path.name] = {"sha": digest(path), "loss": h}
            print(path.name, h[-1], flush=True)
    result = {
        "protocol": STAMP,
        "train": ids,
        "excluded_episodes": blocked,
        "cards": cards,
        "release": False,
        "code": digest(Path(__file__)),
    }
    f = out / "base.json"
    if not check:
        save(f, result)
    if verified_json(f, digest(f)) != result:
        raise ValueError("changed baseline")
    print(digest(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
