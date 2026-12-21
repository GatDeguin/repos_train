"""Frozen media plan and provenance checks for V9."""

import os
from uuid import uuid4

import torch

from .corpus import key, sha
from .encode import read
from .train import write
from .transfer import digest
from .v6 import assemble
from .v6_score import load
from .v8_ssl import waitfile
from .v9_fetch import EXTRAS, plan

TRAIN = "bf238c9ca8b5ab0bb4a216e63b2e2900ba080bee794a81774276f4024573f849"
FOCUS = EXTRAS[:2] + EXTRAS[6:]
HISTORY = ("test", "unseen", "dev", "fresh_test", "fresh_dev")


def groups(csv, v8, root):
    panels, records, allrows = plan(csv, v8)
    if panels != load(root / "plan.json"):
        raise ValueError("unexpected media plan")
    rows = {r["id"]: r for r in allrows}
    g = {p: [rows[k] for k in seq] for p, seq in panels.items()}
    focal = []
    for s in FOCUS:
        (r,) = [r for r in allrows if r["id"].endswith(s)]
        focal.append(r)
    g["focus"] = focal
    g["fit"] = g["train"] + [r for r in focal if r not in g["train"]]
    if sha("".join(map(key, g["fit"])).encode()) != TRAIN or any(
        r["split"] != "train" for r in g["fit"]
    ):
        raise ValueError("changed fit panel")
    return g, records


def inputs(rows, root, records, wait=0):
    items = []
    audit = []
    for r in rows:
        k = key(r)
        path = root / "packed" / (k + ".npz")
        waitfile(path, wait)
        source = root / "features" / (k + ".npz")
        f, d = read(source), read(path)
        rec = {
            "key": k,
            "episode": sha(r["video_ref"].encode()),
            "pose": digest(root / "pose" / (k + ".pose")),
            "video": digest(root / "rgb" / (k + ".mp4")),
            "packed": digest(path),
            "source": digest(source),
        }
        if (
            d["source"].item() != rec["source"]
            or f["video_sha"].item() != rec["video"]
            or f["pose_sha"].item() != rec["pose"]
            or len(f["times"]) != len(d["x"])
        ):
            raise ValueError("stale cache")
        if k in records and any(
            records[k][j] != v for j, v in rec.items() if j in records[k]
        ):
            raise ValueError("changed features " + k)
        audit.append(rec)
        items.append(assemble(d["x"]))
    return items, audit


def transform(items, mode):
    if len(items) % 2:
        raise ValueError("unpaired")
    if mode == "real":
        return items
    if mode == "blank":
        return [torch.zeros_like(x) for x in items]
    if mode == "reverse":
        return [x.flip(0) for x in items]
    if mode == "shuffle":
        g = torch.Generator().manual_seed(91417)
        return [x[torch.randperm(len(x), generator=g)] for x in items]
    if mode == "equal":
        return [
            torch.nn.functional.interpolate(
                x.T[None].float(),
                size=(len(x) + len(items[i ^ 1]) + 1) // 2,
                mode="linear",
                align_corners=False,
            )[0].T.half()
            for i, x in enumerate(items)
        ]
    raise ValueError(mode)


def save(path, obj):
    # Never expose a partial JSON file when two seeds finish together.
    tmp = path.with_name(path.name + "." + uuid4().hex + ".part")
    try:
        write(tmp, obj)
        try:
            os.link(tmp, path)
        except FileExistsError:
            if load(path) != obj:
                raise ValueError(f"changed record: {path}") from None
    finally:
        tmp.unlink(missing_ok=True)
