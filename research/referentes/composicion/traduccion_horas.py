"""Frozen Spanish generators on the two open, publisher-labelled quantities. Store phrases privately."""
import argparse
import hashlib
import json
import re
import resource
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NUMERALS = "una dos tres cuatro cinco seis siete ocho nueve diez".split()
REFERENCES = ["una hora"] + [v + " horas" for v in NUMERALS[1:]]
VALUES = (2, 3)
CONDITIONS = ("original", "static", "shuffle", "reverse", "blank", "zero", "wrong_source")


def capture(directory, cache, out):
    import cv2
    import mediapipe as mp
    from PIL import Image, ImageSequence
    from obra_pose import observed
    from visual import FACE

    cv2.setNumThreads(1)
    cache.mkdir(parents=True, exist_ok=True)
    receipts = json.loads((HERE / "extraccion_horas.json").read_text())
    info = {}
    for value in VALUES:
        ident = f"horas_{value}"
        data = directory / (ident + ".gif")
        digest = hashlib.sha256(data.read_bytes()).hexdigest()
        if digest != receipts[ident]["sha256"]:
            raise ValueError("Video does not match the pinned public original")
        xy, mask, times = [], [], []
        next_sample = clock = 0
        start = time.monotonic()
        with Image.open(data) as gif, mp.solutions.holistic.Holistic(model_complexity=1, smooth_landmarks=True) as tracking:
            for frame in ImageSequence.Iterator(gif):
                t = clock / 1000
                delay = frame.info.get("duration", 0)
                if delay <= 0:
                    raise ValueError("Frame without valid duration")
                clock += delay
                if t + 1e-8 < next_sample / 15:
                    continue
                next_sample += 1
                rgb = np.asarray(frame.convert("RGB"))
                h, w = rgb.shape[:2]
                parts = tracking.process(rgb)
                groups = (observed(parts.pose_landmarks, range(33), w, h, True),
                          observed(parts.left_hand_landmarks, range(21), w, h),
                          observed(parts.right_hand_landmarks, range(21), w, h),
                          observed(parts.face_landmarks, FACE, w, h))
                x = np.concatenate([v[0] for v in groups])
                m = np.concatenate([v[1] for v in groups])
                width = np.linalg.norm(x[11]-x[12])
                if m[11:13].all() and width > 1e-5:
                    x = np.where(m[:, None], np.clip((x - x[11:13].mean(0))/width, -8, 8), 0)
                else:
                    x.fill(0)
                    m.fill(False)
                xy.append(x)
                mask.append(m)
                times.append(t)
        m = np.stack(mask)
        np.savez_compressed(cache / (ident + ".npz"), xy=xy, mask=m, t=times, d=clock / 1000)
        info[ident] = dict(source_sha256=digest, distinct_observations=len(m),
                           valid_shoulders=int(m[:,11:13].all(1).sum()), hand_observations=int(m[:,33:75].any(1).sum()),
                           face_observations=int(m[:,75:].any(1).sum()), extraction_seconds=time.monotonic()-start)
    out.write_text(json.dumps(info, indent=2)+"\n")


def measure(cache, weights, report, private):
    from evaluar_T52 import mark, norm, screen
    from metrics_t52 import scores
    from net_numpy import NumpyNet
    from run import pair_scores
    from tokenizer import Tokenizer
    from visual import change, features

    sp = Tokenizer((weights / "text.model").read_bytes())
    tokens = [sp.encode(ref) + [2] for ref in REFERENCES]
    assert [sp.decode(r[:-1]) for r in tokens] == REFERENCES
    queries = []
    for value in VALUES:
        with np.load(cache / f"horas_{value}.npz", allow_pickle=False) as raw:
            idx = np.rint(np.linspace(0, len(raw["t"]) - 1, 48)).astype(int)
            queries.append((raw["xy"][idx], raw["mask"][idx], raw["t"][idx], float(raw["d"])))
    frozen = json.loads((weights / "frozen.json").read_text())["models"]
    result, diagnostics = {}, []
    for model in ("511203_ce_raw", "511204_ce_raw"):
        raw = (weights / (model + ".safetensors")).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != frozen[model]["sha256"]:
            raise ValueError("Incorrect checkpoint")
        net = NumpyNet.from_bytes(raw)
        result[model] = {"sha256": digest}
        for mode in CONDITIONS:
            per_clip, rows, timings = [], [], []
            for i, value in enumerate(VALUES):
                begin = time.perf_counter()
                hidden = net.encode(features(change(queries[i], mode, f"horas_{value}", queries[1-i])))
                forced = np.asarray(pair_scores(net, hidden, tokens))
                rank = (1 + np.argsort(-forced, kind="stable")).tolist()
                hyp = sp.decode(net.greedy(hidden, limit=123)[0])
                timings.append(1000*(time.perf_counter()-begin))
                digits, negated = mark(hyp)
                duration_unit = bool(re.search(r"\bhoras?\b", norm(hyp)))
                exact_value = digits == {str(value): 1}
                rows.append((REFERENCES[value-1], hyp))
                per_clip.append(dict(value=value, closed_top=rank[0], target_rank=rank.index(value)+1,
                                     restricted_top=next(v for v in rank if v in VALUES),
                                     target_number_present=str(value) in digits, correct_number_and_unit=exact_value and duration_unit,
                                     unit_present=duration_unit, negative=negated))
            result[model][mode] = dict(clips=per_clip, generation={**screen(rows), **scores(rows)},
                                       closed_topk={k:sum(r["target_rank"] <= k for r in per_clip) for k in (1,3,5)},
                                       inference_and_scoring_ms=timings)
            diagnostics.append(("horas", model, mode, rows))
    result["peak_rss_KiB_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report.write_text(json.dumps(result, indent=2)+"\n")
    private.write_text(json.dumps(diagnostics, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, args in [("extract", ("media", "cache", "receipt")), ("score", ("cache","weights","report","private"))]:
        command = sub.add_parser(name)
        for arg in args:
            command.add_argument(arg, type=Path)
    opt = parser.parse_args()
    if opt.mode == "extract":
        capture(opt.media, opt.cache, opt.receipt)
    else:
        measure(opt.cache, opt.weights, opt.report, opt.private)
