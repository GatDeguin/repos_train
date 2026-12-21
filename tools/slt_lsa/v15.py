"""Single-signer motion quality and an opt-in research probe, never Spanish text."""

import argparse
import json
from pathlib import Path

import numpy as np

from .transfer import digest
from .v13_data import AXES, verified_json
from .v14 import abstain, evidence, screened
from .v14_data import load_pose, read
from .v14_local import windows
from .v15_model import extract, predict
from .v15_train import SOURCE, get_nets

MOTION_CUT = 0.06061088863798995


def motion_score(x):
    """75th percentile of the largest observed block motion over 250 ms."""
    x = np.asarray(x)
    if (
        x.ndim != 2
        or len(x) < 5
        or x.shape[1] < 505
        or not np.isfinite(x[:, :505]).all()
        or not np.isin(x[:, 404:505], [0, 1]).all()
    ):
        raise ValueError("bad pose")
    xy = x[:, :202].astype(float).reshape(len(x), 101, 2)
    seen = x[:, 404:505].astype(bool)
    activity = np.zeros(len(x) - 4)
    for region, fac in [
        (slice(0, 1), 1),
        (slice(17, 38), 1),
        (slice(38, 59), 1),
        (slice(59, 101), 0.4),
    ]:
        a = xy[:, region]
        if a.shape[1] == 21:
            # Restore wrist-relative finger offsets to shoulder units before differencing.
            a[:, 1:] = a[:, 0:1] + a[:, 1:] / 3.0
        visible = seen[:, region].all(1)
        valid = np.convolve(visible.astype(int), np.ones(5, dtype=int), "valid") == 5
        displacement = np.linalg.norm(a[4:] - a[:-4], axis=-1)
        activity = np.maximum(
            activity, np.where(valid, fac * np.median(displacement, axis=1), 0.0)
        )
    return float(np.quantile(activity, 0.75))


def quality(x):
    value = motion_score(x)
    _, reason = evidence(x)
    if not reason and value <= MOTION_CUT:
        reason = "movimiento_residual"
    if reason:
        return {**abstain(reason), "motion": value}
    return {
        "status": "movimiento_observable",
        "motion": value,
        "text": None,
        "release": False,
        "operators": {},
    }


def replay(root, x, fold, index, probe):
    result = quality(x)
    if not probe or result["status"] == "abstencion":
        return result
    folder = root / "r15"
    seal = read(folder / "seal.json")
    split = seal["splits"][fold]
    if index in split["fit"] or index in split["cal"] or index not in split["eval"]:
        raise ValueError("model split mismatch")
    net = get_nets(folder, fold, seal)["v15"]
    mat, _ = extract(x, ("v15",))
    margins, local = predict(net, mat["v15"])
    t = windows(len(x))
    result.update(status="experimental", fold=fold, samples=len(x))
    for j, name in enumerate(AXES):
        best = np.flatnonzero(local[:, j] >= local[:, j].max() - 1e-8)
        result["operators"][name] = {
            "margin": round(float(margins[j]), 8),
            "marked": bool(margins[j] > 0),
            "peak_intervals_seconds": [[t[i] / 16, (t[i] + 24) / 16] for i in best],
        }
    return result


def run(root, pose=None, video=None, probe=False):
    if (pose is None) == (video is None):
        raise ValueError("choose one input")
    rows = verified_json(root / "r14/data.json", SOURCE)["clips"]
    field, value = ("key", pose.stem) if pose is not None else ("video", digest(video))
    matches = [(i, r) for i, r in enumerate(rows) if r[field] == value]
    if len(matches) != 1:
        return abstain("fuera_de_la_lista_revisada")
    i, c = matches[0]
    if pose is not None:
        x = load_pose(pose, c["key"], c["pose"])
    else:
        s, _ = screened(video)
        if not s["ok"] or s["video"] != value or s["n"] != c["frames"]:
            return abstain("toma_individual_no_confirmada")
        from .camera import capture, pack, sequence

        (sample,) = capture(video, seconds=None)
        x = pack(sequence(sample, None), None).astype("f2")[:, :505]
        if digest(video) != value:
            raise ValueError("video changed")
    return replay(root, x, c["fold"], i, probe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--video", type=Path)
    g.add_argument("--pose", type=Path)
    g.add_argument("--screen", type=Path, help="Review framing only, no inference.")
    p.add_argument(
        "--probe",
        action="store_true",
        help="Research margins on the reviewed set only.",
    )
    p.add_argument("root", type=Path, nargs="?", default=Path("."))
    a = p.parse_args()
    if a.screen:
        if a.probe:
            p.error("screen cannot run a model")
        s, _ = screened(a.screen)
        r = abstain("falta_revision_visual" if s["ok"] else "filtro_automatico")
        r["screen"] = {
            k: s[k] for k in ("n", "one", "multi", "gap", "span", "jump", "peak", "ok")
        }
    else:
        r = run(a.root, a.pose, a.video, a.probe)
    print(json.dumps(r, allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    main()
