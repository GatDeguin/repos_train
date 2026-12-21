"""Precompute and certify real pose features for the enlarged temporal replay."""

import numpy as np
from safetensors.numpy import load_file

from .corpus import sha
from .transfer import digest
from .v6_score import load
from .v8_data import jobs, verified
from .v9_data import save
from .v11_vision import matrix
from .v12_local import windows
from .v12_train import parser, record_model, sources


def certified(a):
    old = load(a.prior / "pose10/through-6744.json")
    path = a.poses / "through-reextracted-6744.json"
    report = load(a.poses / "reextraction.json")
    if (
        digest(path) != report["new_manifest"]
        or report["n"] != 6744
        or report["max_feature_abs"] >= 0.001
        or report["max_availability_abs"] != 0
    ):
        raise ValueError("outside preregistered recapture tolerance")
    new = load(path)
    if any({**v, "x_sha": w["x_sha"]} != w for v, w in zip(old, new, strict=True)):
        raise ValueError("different samples or pose files")
    return new


def raw_path(root, k):
    alt = root / "reextracted" / (k + ".npz")
    return alt if alt.is_file() else root / "train" / (k + ".npz")


def run(a):
    if a.kind != "full":
        raise ValueError("use --kind full")
    _, keys, _, _, _ = sources(a)
    q = certified(a)
    tasks = jobs(a.csv, a.prior / "v8/prior/units5/training.json")
    prior = load_file(str(a.prior / "face11/features.safetensors"))
    samples = []

    def frames():
        for (r, h), k, item in zip(tasks, keys, q, strict=True):
            arr = verified(raw_path(a.poses, k), r, h)
            if item["key"] != k or sha(arr.tobytes()) != item["x_sha"]:
                raise ValueError("uncertified tensor")
            samples.append(windows(arr))
            yield arr

    arrays = matrix(frames())
    delta = float(np.abs(arrays["real"] - prior["base"]).max())
    if delta >= 0.001 or not np.array_equal(
        arrays["availability"], prior["availability"]
    ):
        raise ValueError("changed controls or unstable recapture")
    state = {
        "base": arrays["real"],
        "availability": arrays["availability"],
        "windows": np.concatenate(samples),
        "index": np.cumsum([0] + list(map(len, samples))),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = record_model(a.out, state)
    save(
        a.out / "recapture.json",
        {
            "features": stamp,
            "max_abs": delta,
            "manifest": digest(a.poses / "through-reextracted-6744.json"),
            "windows": len(state["windows"]),
        },
    )
    print("certified", stamp, delta, len(state["windows"]), flush=True)


def main():
    run(parser().parse_args())


if __name__ == "__main__":
    main()
