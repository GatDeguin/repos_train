"""Local offline replay of one reviewed signer. No subtitles or paired inputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from .transfer import digest
from .v13_data import AXES, verified_json
from .v14_data import RULE, load_pose, read
from .v14_model import features, load_model, score
from .v14_single import scan_video


def abstain(reason):
    return {
        "status": "abstencion",
        "reason": reason,
        "release": False,
        "text": None,
        "operators": {},
    }


def evidence(x):
    """Interface-only abstention. Do not alter sealed forced-choice evaluations."""
    if x.ndim != 2 or x.shape[1] < 505:
        raise ValueError("invalid pose shape")
    m = x[:, 404:505]
    if not 24 <= len(m) <= 400 or m[:, 17:59].mean() < 0.25 or m[:, 59:].mean() < 0.8:
        return None, "cobertura_insuficiente"
    for section in (m[:, 17:59], m[:, 59:]):
        anchors = np.r_[-1, np.flatnonzero(section.any(axis=1)), len(m)]
        if (np.diff(anchors) > 17).any():
            return None, "interrupcion_de_seguimiento"
    vector = features(x)
    if not np.any(vector):
        return None, "sin_movimiento_observable"
    return vector, None


def replay(out, x, fold, index):
    seal = read(out / "seal.json")
    name = f"fold-{fold}/model.json"
    card = verified_json(out / name, seal["outputs"][name])
    if (
        seal["release"] is not False
        or card["protocol"] != digest(RULE)
        or card["release"] is not False
        or card["fold"] != fold
        or index in card["fit"]
        or index in card["cal"]
        or index not in card["eval"]
    ):
        raise ValueError("wrong model fold")
    path = out / f"fold-{fold}/model.npz"
    if digest(path) != card["weights"]["model.npz"]:
        raise ValueError("invalid V14 model")
    vector, reason = evidence(x)
    if reason:
        return abstain(reason)
    z = score(load_model(path), vector)
    return {
        "status": "experimental",
        "release": False,
        "text": None,
        "fold": fold,
        "samples": len(x),
        "operators": {
            k: {"margin": round(float(v), 8), "marked": bool(v > 0)}
            for k, v in zip(AXES, z, strict=True)
        },
    }


def screened(path):
    import cv2
    import mediapipe as mp

    cv2.setNumThreads(1)
    with mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.48
    ) as fd:
        record, sheet = scan_video(path, fd)
    return record, sheet


def lookup(out, kind, value):
    stamp = read(out / "seal.json")["data"]
    data = verified_json(out / "data.json", stamp)
    if data["protocol"] != digest(RULE):
        raise ValueError("bad selection")
    matches = [(i, c) for i, c in enumerate(data["clips"]) if c[kind] == value]
    if len(matches) != 1:
        return None
    return matches[0]


def run(out, pose=None, video=None):
    if (pose is None) == (video is None):
        raise ValueError("expected one clip")
    if pose is not None:
        selection = lookup(out, "key", pose.stem)
        if not selection:
            return abstain("fuera_de_la_lista_revisada")
        i, c = selection
        x = load_pose(pose, c["key"], c["pose"])
    else:
        selection = lookup(out, "video", digest(video))
        if not selection:
            return abstain("fuera_de_la_lista_revisada")
        i, c = selection
        record, _ = screened(video)
        if (
            not record["ok"]
            or record["video"] != c["video"]
            or record["n"] != c["frames"]
        ):
            return abstain("toma_individual_no_confirmada")
        from .camera import capture, pack, sequence

        (window,) = capture(video, seconds=None)
        x = pack(sequence(window, None), None).astype("f2")[:, :505]
        if digest(video) != c["video"]:
            raise ValueError("changed video")
    return replay(out, x, c["fold"], i)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pose", type=Path)
    g.add_argument("--video", type=Path)
    g.add_argument(
        "--screen", type=Path, help="Only check the shot, no model prediction."
    )
    a = p.parse_args()
    if a.screen:
        s, _ = screened(a.screen)
        result = abstain("falta_revision_visual" if s["ok"] else "filtro_automatico")
        result["screen"] = {
            k: s[k]
            for k in ("video", "n", "one", "multi", "gap", "jump", "span", "peak", "ok")
        }
    elif not a.out:
        p.error("missing model folder")
    else:
        result = run(a.out, a.pose, a.video)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
