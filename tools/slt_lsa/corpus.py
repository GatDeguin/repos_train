"""Pinned GloSL data. Filtering uses captions only for cohort design, never inference."""

import argparse
import hashlib
import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import train_data as hub


def sha(b):
    return hashlib.sha256(b).hexdigest()


def catalog(path):
    raw = Path(path).read_bytes()
    spec = json.loads((hub.CAT / "lsat.json").read_bytes())
    if (
        sha(raw) != spec["source_annotation_sha256"]
        or spec["revision"] != hub.SOURCE["lsat"]["revision"]
    ):
        raise ValueError("Incorrect annotations or revision")
    rows = hub.read_t(raw)
    sets = [{r["video_ref"] for r in rows if r["split"] == s} for s in hub.SPLITS]
    if sum(map(len, sets)) != len(set.union(*sets)) or "" in set.union(*sets):
        raise ValueError("Recording leakage")
    return {r["id"]: r for r in rows}


def key(r):
    return sha(r["id"].encode())[:24]


def focus(r):
    return len(r["text"].split()) <= 14 and bool(
        re.search(
            r"\b(hola|chau|gracias|mi nombre es|nos vemos|comencemos|empezamos|cómo están|bienvenidos|buenas noches)\b",
            r["text"].lower(),
        )
    )


def cohort(rows):
    samples = list(rows.values())
    q = [r for r in samples if r["split"] in ("train", "dev") and focus(r)]
    q.sort(key=lambda r: (int(r["n_frames"]) > 150, key(r)))
    for split, n in [("dev", 72), ("train", 160)]:
        q += sorted(
            (r for r in samples if r["split"] == split and not focus(r)), key=key
        )[:n]
    return q


def restore(folder, root, rows):
    summary = json.loads(
        (hub.ROOT / "research/T73D_CHECKPOINT_20261203.json").read_text()
    )
    for part in summary["archives"]:
        if "poses_" not in part["file"]:
            continue
        f = Path(folder) / part["file"]
        if sha(f.read_bytes()) != part["sha256"]:
            raise ValueError("T73D archive checksum")
        with ZipFile(f) as z:
            for name in z.namelist():
                if not name.startswith("pose_cache/receipts/") or not name.endswith(
                    ".json"
                ):
                    continue
                receipt = json.loads(z.read(name))
                r = rows[receipt["spec"]["clip_id"]]
                if (
                    r["split"] != "train"
                    or r["pose_url"] != receipt["spec"]["source_uri"]
                ):
                    raise ValueError("T73D source mismatch")
                b = z.read("pose_cache/objects/" + receipt["sha256"])
                if sha(b) != receipt["sha256"]:
                    raise ValueError("pose checksum")
                save(root / "pose" / (key(r) + ".pose"), b)


def save(dst, b):
    tmp = dst.with_suffix(".part")
    tmp.write_bytes(b)
    os.replace(tmp, dst)


def fetch(item):
    root, r, kind = item
    dest = (
        root
        / ("pose" if kind == "pose" else "rgb")
        / (key(r) + (".pose" if kind == "pose" else ".mp4"))
    )
    if dest.exists():
        return
    if shutil.disk_usage(root).free < 1.4e9:
        raise RuntimeError("disk reserve")
    try:
        b = hub.get(r[kind + "_url"], 70 * 1024 * 1024)
        hub.check_data(r, kind, b)
        save(dest, b)
        print("ok", kind, key(r), len(b), flush=True)
        return True
    except Exception as e:
        print("error", kind, key(r), str(e)[:90], flush=True)
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("root", type=Path)
    p.add_argument("--t73", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--media", choices=["pose", "video", "both"], default="both")
    p.add_argument("--all-train-dev", action="store_true")
    p.add_argument("--manifest", type=Path)
    a = p.parse_args()
    for sub in ["pose", "rgb", "features"]:
        (a.root / sub).mkdir(exist_ok=True, parents=True)
    rows = catalog(a.csv)
    if a.t73:
        restore(a.t73, a.root, rows)
    selected = cohort(rows)
    if a.all_train_dev:
        selected = [r for r in rows.values() if r["split"] != "test"]
    if a.manifest:
        selected = [rows[k] for k in json.loads(a.manifest.read_text())]
        if any(r["split"] == "test" for r in selected):
            raise ValueError("test not permitted")
    print(len(selected), flush=True)
    jobs = [
        (a.root, r, k)
        for r in selected
        for k in ("pose", "video")
        if a.media in (k, "both")
    ]
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        status = list(pool.map(fetch, jobs))
        if False in status:
            raise RuntimeError("download incomplete, retry the same corpus command")


if __name__ == "__main__":
    main()
