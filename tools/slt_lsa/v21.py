"""Offline adaptive experiment. Independent CLI stages, no camera release."""

import argparse
import json
import time
from pathlib import Path

from .transfer import digest
from .v15_text_score import read
from .v21_data import PLAN, PROTOCOL, ROUTES, change, plan, pose, save
from .v21_select import load, predict, refit, search

INTERVENTIONS = (
    "reverse",
    "shuffle",
    "blank",
    "static",
    "no_head",
    "no_face",
    "no_hands",
)


def frozen_models(out, stamp):
    frozen = read(out / "frozen.json", stamp)
    selection = read(out / "selection.json", frozen["selection"])
    if (
        frozen["protocol"] != PROTOCOL
        or selection["protocol"] != PROTOCOL
        or selection["plan"] != PLAN
        or frozen["release"] is not False
        or frozen["models"][frozen["primary"]]["name"] != selection["winner"]
    ):
        raise ValueError("invalid model lock")
    return frozen


def infer(root, out, stamp):
    frozen = frozen_models(out, stamp)
    inventory = plan(root)
    stamps = {}
    predictor = load(out, frozen, frozen["primary"])
    for tag in ROUTES:
        print("blind replay", tag, flush=True)
        rows = inventory["extra" if "extra" in tag else "dev"]
        keys = [r["key"] for r in rows]
        xs = [pose(root, r, tag in ("mp4", "native_extra")) for r in rows]
        real = predict(predictor, xs)
        if real != predict(predictor, xs, 13, True):
            raise ValueError("batch effects")
        values = {"real": real}
        for mode in INTERVENTIONS:
            values[mode] = predict(predictor, [change(x, mode) for x in xs])
        for name in sorted(frozen["models"]):
            if name == frozen["primary"]:
                continue
            values[name] = predict(load(out, frozen, name), xs)
        stamps[tag] = {
            name: save(out / tag / (name + ".json"), dict(zip(keys, hyp, strict=True)))
            for name, hyp in values.items()
        }
    return save(
        out / "seal.json",
        {
            "protocol": PROTOCOL,
            "plan": PLAN,
            "models": stamp,
            "outputs": stamps,
            "batch_equivalent": True,
            "release": False,
        },
    )


def video_replay(root, out, stamp, video, force_native=False):
    # Research-only, matched by content. Never return an app subtitle.
    from .v15 import quality
    from .v17 import aligned_video

    data = plan(root)
    sha = digest(video)
    result = {"status": "abstencion", "text": None, "release": False}
    record = next((r for r in data["dev"] + data["extra"] if r["video"] == sha), None)
    if record is None:
        return result
    pose(root, record)
    # Keep the historical extraction clocks separate. Tracking every frame
    # before downsampling is different from tracking at 16 Hz.
    if force_native or record["area"] != "held15":
        x = aligned_video(video, record, native=True)
    else:
        from .camera import capture, pack, sequence

        (frames,) = capture(video, seconds=None)
        x = pack(sequence(frames, None), None).astype("f2")[:, :505]
        if len(x) != record["samples"] or digest(video) != sha:
            raise ValueError("changed file or clock")
    if quality(x)["status"] == "abstencion":
        return result
    frozen = frozen_models(out, stamp)
    predictor = load(out, frozen, frozen["primary"])
    result.update(
        status="diagnostico", hypothesis=predictor.predict([x])[0], samples=len(x)
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=[
            "guarded",
            "replay_guard",
            "all",
            "train",
            "predict",
            "score",
            "video",
        ],
    )
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--stamp", help="SHA-256 of frozen.json (predict, video) or seal.json (score)"
    )
    p.add_argument("--video", type=Path)
    p.add_argument(
        "--native",
        action="store_true",
        help="probe all frames even on the 16 Hz legacy panel",
    )
    a = p.parse_args()
    out = a.out or a.root / "r21"
    start = time.monotonic()
    stamp = a.stamp
    if a.mode == "replay_guard":
        from .v21_check import replay_guard

        print("allow_refit", replay_guard(a.root, out))
        return
    if a.mode in ("train", "all", "guarded"):
        if out.exists() and any(out.iterdir()):
            p.error("new output directory required")
        selected = search(a.root, out)
        if a.mode == "guarded":
            from .v21_check import guard

            if not guard(a.root, out, selected):
                print("stop before refit: no reliable transfer")
                return
        stamp = refit(a.root, out, selected)
        print("models", stamp, flush=True)
    if not stamp:
        p.error("expected --stamp from the previous stage")
    if a.mode in ("predict", "all", "guarded"):
        stamp = infer(a.root, out, stamp)
        print("outputs", stamp, flush=True)
    if a.mode in ("score", "all", "guarded"):
        from .v21_score import evaluate

        print("decision", evaluate(a.root, out, stamp), flush=True)
    if a.mode == "video":
        if a.video is None:
            p.error("--video required")
        print(
            json.dumps(
                video_replay(a.root, out, stamp, a.video, a.native), ensure_ascii=False
            )
        )
    print(f"{time.monotonic() - start:.2f} seconds")


if __name__ == "__main__":
    main()
