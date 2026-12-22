"""Video-level manifests with full-track and single-person checks."""

import hashlib
from pathlib import Path

import numpy as np

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v28_reject import REVIEW, checked
from .v28_tasks import NEW, OLD

CAT = {
    "apn27/review": "381600a0461f9513575c1e28f7b3b5314223661fe4b02decb906bc7bba15418c",
    "apn27/fresh_review": "f78a154119c33513cda9ce870b1a3a9f407da1efc3f06fe5bacc561fa6dc5df1",
    "outside27/review": "4519f626c92b7ed26fee13388bf9dc132927ee69d4676ec6bc30fd47aaf973db",
    "reject28/review": REVIEW,
}


def catalog(root):
    data = {}
    for folder, h in CAT.items():
        z = read(root / (folder + ".json"), h)
        verify(not data.keys() & z.keys())
        data.update(z)
    verify(
        set(data) == set(OLD + NEW) and len({r["source"] for r in data.values()}) == 25
    )
    return data


def streams(root, key):
    tracks = []
    for tag in ("even", "odd"):
        with np.load(root / f"tracks28/{tag}/{key}.npz", allow_pickle=False) as p:
            tracks.append(p["x"])
    return tracks


def check(root, record, k):
    _, stats = checked(root, record, k)
    path = root / f"tracks28/{k}.sha"
    frames = path.read_text().splitlines()
    verify(len(frames) == record["end"] and all(len(s) == 64 for s in frames))
    views = []
    for i, x in enumerate(streams(root, k)):
        verify(
            x.shape == ((len(frames) + 1 - i) // 2, 505)
            and x.dtype == np.float16
            and np.isfinite(x).all()
            and np.isin(x[:, 404:], [0, 1]).all()
            and not x[:, 202:404].any()
        )
        face, shoulder, hand = [
            float(v.mean())
            for v in [x[:, 463:].any(1), x[:, 411:413].all(1), x[:, 421:463].any(1)]
        ]
        verify(min(face, shoulder) >= 0.8 and hand >= 0.25)
        views.append(
            {
                "sha": hashlib.sha256(x.tobytes()).hexdigest(),
                "face": face,
                "shoulder": shoulder,
                "hand": hand,
            }
        )
    return {
        "source": record["source"],
        "frames": len(frames),
        "hashes": digest(path),
        "stats": stats,
        "views": views,
    }, set(frames)


def audit(root, keys):
    catalog_all = catalog(root)
    seen = set()
    data = {}
    for k in sorted(keys):
        data[k], frames = check(root, catalog_all[k], k)
        verify(not frames & seen, "overlapping video frames")
        seen.update(frames)
    return data


if __name__ == "__main__":
    import sys

    for group in sys.argv[1:]:
        verify(group in ("fit", "all"))
        keys = (
            OLD + NEW
            if group == "all"
            else tuple(f"na{i}" for i in range(9)) + ("lo1", "ti0")
        )
        print(group, save(Path(f"lab28/{group}.json"), audit(Path("."), keys)))
