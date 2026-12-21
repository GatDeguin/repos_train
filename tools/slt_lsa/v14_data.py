"""Build the V14 offline single-signer cohort and preserve V13 folds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .corpus import sha
from .transfer import digest
from .v9_data import save
from .v13_data import AXES, TRACK, matches, verified_json
from .v13_extract import TRAIN_HASH
from .v14_single import certified, permits, statistics

PANEL_HASH = "847b4bf449258ee6e75f9e6e2349f2be901e54a68fce920ec4f09373bc8af16b"
META = "8944ff9338828e592201e6a0649c77f3fc12d9bbd1fbc626f7570c37e2eb1287"
CAT = "4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
RULE = Path(__file__).resolve().parents[2] / "research/SLT_V14_PROTOCOL.md"


def table(path, stamp):
    if digest(path) != stamp:
        raise ValueError("wrong catalog")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {sha(r["id"].encode())[:24]: r for r in csv.DictReader(f)}


def read(p):
    return json.loads(p.read_bytes())


def load_pose(path, key, stamp):
    with np.load(path, allow_pickle=False) as data:
        x = data["x"]
    if (
        path.stem != key
        or x.ndim != 2
        or x.shape[1] != 508
        or x.dtype != np.float16
        or not np.isfinite(x).all()
        or sha(x.tobytes()) != stamp
    ):
        raise ValueError("pose integrity")
    return x


def create(prior, meta, catalog, work, out):
    plan = verified_json(work / "list.json", PANEL_HASH)
    v = verified_json(prior / "r13/train.json", TRAIN_HASH)
    track = verified_json(prior / "pose12/through-reextracted-6744.json", TRACK)
    m = table(meta, META)
    rows = table(catalog, CAT)
    reviews = read(work / "review.json")
    scanned = set()
    clips = []
    frames = 0
    for key, d in plan.items():
        i = d["i"]
        r = rows[key]
        ep = sha(r["video_ref"].encode())
        if not (
            v["keys"][i] == key == track[i]["key"]
            and v["clean"][i]
            and r["split"] == "train"
            and v["episodes"][i] == ep == track[i]["episode"]
            and m[key]["id"] == r["id"]
            and m[key]["signers_amount"] == "0"
        ):
            raise ValueError("ineligible source")
        scan = read(work / "scans" / (key + ".json"))
        n = int(r["n_frames"])
        if (
            scan["key"] != key
            or scan["n"] != n
            or len(scan["faces"]) != n
            or (d["video"] and d["video"] != scan["video"])
            or len(bytes.fromhex(scan["video"])) != 32
            or scan["video"] != (work / "video" / (key + ".sha")).read_text()
        ):
            raise ValueError("mismatched video")
        frames += n
        s = statistics(scan["faces"], scan["delta"])
        s["peak"] = scan["peak"]
        if permits(s) != scan["ok"]:
            raise ValueError("changed screening result")
        if not scan["ok"]:
            continue
        scanned.add(key)
        if not certified(scan, reviews.get(key), 0, n, float(r["fps"])):
            continue
        x = load_pose(work / "x" / (key + ".npz"), key, track[i]["x_sha"])
        if (
            len(x) != v["samples"][i]
            or x.shape[1] != 508
            or x.dtype != np.float16
            or d["pose"] != track[i]["pose"]
        ):
            raise ValueError("changed pose")
        clips.append(
            {
                "key": key,
                "i": i,
                "group": v["groups"][i],
                "episode": ep,
                "fold": v["fold"][i],
                "y": v["y"][i],
                "video": scan["video"],
                "pose": track[i]["x_sha"],
                "frames": n,
                "samples": len(x),
            }
        )
    if set(reviews) != scanned or any(
        type(r["ok"]) is not bool or not r["reason"].strip() for r in reviews.values()
    ):
        raise ValueError("incomplete review")
    clips.sort(key=lambda r: r["key"])
    if len({r["video"] for r in clips}) != len(clips) or len(
        {r["pose"] for r in clips}
    ) != len(clips):
        raise ValueError("duplicate observation")
    cols = {k: [r[k] for r in clips] for k in ("key", "episode", "y", "group", "fold")}
    pairs = {
        name: matches(
            cols["key"],
            cols["episode"],
            cols["y"],
            [True] * len(clips),
            [rows[k] for k in cols["key"]],
            axis,
        )
        for axis, name in enumerate(AXES)
    }
    funnel = {
        "original": len(v["keys"]),
        "potential": sum(m[k]["signers_amount"] == "0" for k in v["keys"]),
        "screened": len(plan),
        "frames": frames,
        "automatic": len(scanned),
        "accepted": len(clips),
        "groups": len(set(cols["group"])),
        "episodes": len(set(cols["episode"])),
        "kept_frames": sum(x["frames"] for x in clips),
    }
    out.mkdir(parents=True, exist_ok=True)
    save(
        out / "data.json",
        {
            "protocol": digest(RULE),
            "review": digest(work / "review.json"),
            "funnel": funnel,
            "clips": clips,
            "pairs": pairs,
        },
    )
    print(funnel, {k: len(v) for k, v in pairs.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prior", "meta", "catalog", "work", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    create(**vars(a))


if __name__ == "__main__":
    main()
