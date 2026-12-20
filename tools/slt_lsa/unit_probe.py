"""Inspect emitted words without giving references to the video input path."""

import numpy as np
import torch

from .encode import pack
from .erase import erase, intervals
from .train import tokens
from .units import bins, collate


def describe(text, words, scores, times, controls=None):
    t = np.asarray(times, dtype=np.float64)
    scores = np.asarray(scores)
    if (
        not len(t)
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or scores.shape != ((len(t) + 3) // 4, len(words))
        or not np.isfinite(scores).all()
    ):
        raise ValueError("invalid scores or sample clock")
    if controls is not None and (len(controls) != 4 or len(t) < 16):
        raise ValueError("four equal-width controls require 16 or more samples")

    def span(a, b):
        return [float(t[a]), float(t[b - 1])]

    ix = {w: i for i, w in enumerate(words)}
    ts = tokens(text)
    proposals = []
    for w in dict.fromkeys(ts):
        if w not in ix:
            continue
        v = scores[:, ix[w]]
        peak = int(v.argmax())
        # Inclusive time of first and last observed pose sample in the local receptive field.
        p = {
            "word": w,
            "count": ts.count(w),
            "peak_seconds": float(t[4 * peak]),
            "pose_span_seconds": span(max(0, 4 * peak - 4), min(len(t), 4 * peak + 8)),
        }
        if controls is not None:
            cuts = intervals(len(t))
            q = int(np.argmax([v[a // 4 : b // 4].max() for a, b in cuts]))
            removed = [i for i, s in enumerate(controls) if w not in tokens(s)]
            p.update(
                proposed_interval=q, removed_in=removed, only_proposed=removed == [q]
            )
        proposals.append(p)
    result = {"validated": False, "words": proposals}
    if controls is not None:
        result["interventions"] = [
            {"interval": j, "span_seconds": span(a, b), "hypothesis": controls[j]}
            for j, (a, b) in enumerate(intervals(len(t)))
        ]
    return result


@torch.inference_mode()
def probe(model, packed, data, encoder, text, intervene=False):
    if not model.units or not model.net.enabled:
        raise ValueError("model has no trained local head")
    x, sizes = collate([bins(packed).half()], model.device)
    scores = model.net.encode(x, sizes)[1][0].cpu().numpy()
    controls = None
    if intervene:
        if len(packed) < 16:
            return {"validated": False, "words": [], "reason": "insufficient_frames"}
        modified = [pack(erase(data, j), encoder) for j in range(4)]
        controls = [r["text"] for r in model.infer(modified)]
    return describe(text, model.info["words"], scores, data["times"], controls)
