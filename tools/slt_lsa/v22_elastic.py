"""Exploratory time alignment between two visual readings of one TRAIN video.

The learned metric and path search have no access to transcripts, the query
start, a clock transformation, or features outside a candidate window.
"""

import numpy as np

from .v17_features import WIDTH, track
from .v22_features import arms

BAND = 4


def geometry(x):
    if x.ndim != 2 or x.shape[1] != 505 or not np.isfinite(x).all():
        raise ValueError("expected one finite visual track")
    return np.column_stack([arms(x), track(x)])


def _mean(values):
    valid = np.isfinite(values)
    return np.where(valid, values, 0.0).sum(0) / valid.sum(0).clip(min=1)


def _cost(delta, scale):
    return np.minimum(8.0, np.log1p(np.square(delta / scale)))


def fit(pairs):
    """Fit on aligned, warning-free pairs in the training portion of one fold."""
    if not pairs or any(
        a.ndim != 2 or a.shape != b.shape or len(a) < WIDTH for a, b in pairs
    ):
        raise ValueError("expected aligned training sequences")
    archive = np.concatenate([a for a, _ in pairs]).astype(float)
    residual = np.concatenate([a - b for a, b in pairs])
    # Never form a negative across a video boundary.
    negative = np.concatenate(
        [v for a, b in pairs for v in (a[1:] - b[:-1], a[:-1] - b[1:])]
    )
    sigma = np.sqrt(_mean(np.square(archive - _mean(archive))))
    scale = np.maximum(0.025 * sigma, 1e-5)
    seen = np.isfinite(residual).any(0)
    scale[seen] = np.maximum(
        scale[seen], 1.4826 * np.nanmedian(np.abs(residual[:, seen]), axis=0)
    )
    same = _mean(_cost(residual, scale))
    shifted = _mean(_cost(negative, scale))
    margin = np.maximum(0, shifted - same) * seen
    if not np.isfinite(margin).all() or margin.sum() <= 0:
        raise ValueError("no discriminative visual features")
    w = margin / margin.sum()
    return {
        "scale": scale.tolist(),
        "weight": w.tolist(),
        "missing": (0.5 * (same + shifted)).tolist(),
        "penalty": float(0.12 * (w @ margin)),
    }


def distances(a, b, model):
    """Per-frame comparison, independent of sequence length and order."""
    scale, w, missing = [np.asarray(model[k]) for k in ("scale", "weight", "missing")]
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or any(
            u.shape != (a.shape[1],) or not np.isfinite(u).all()
            for u in (scale, w, missing)
        )
        or min(scale) <= 0
        or min(w) < 0
        or not np.isclose(w.sum(), 1)
    ):
        raise ValueError("invalid distance parameters")
    d = np.empty((len(a), len(b)))
    for i in range(0, len(a), 32):
        local = _cost(a[i : i + 32, None, :] - b[None, :, :], scale)
        d[i : i + 32] = np.where(np.isfinite(local), local, missing) @ w
    return d


def scores(costs, penalty):
    """Minimum path cost for every (query, candidate start).

    costs[q, i, j] is the discrepancy between sample i of query q and
    sample j in the gallery. Offset s at step i denotes gallery frame
    start + i + s. A move to s from s±1 advances by 0 or 2 samples.
    """
    if (
        costs.ndim != 3
        or costs.shape[1] != WIDTH
        or costs.shape[2] < WIDTH
        or not np.isfinite(costs).all()
        or not np.isfinite(penalty)
        or penalty < 0
    ):
        raise ValueError("invalid gallery or path cost")
    batch, _, length = costs.shape
    n = length - WIDTH + 1
    # The two guard cells remain infinite. Both endpoints have zero offset.
    prev = np.full((2 * BAND + 3, batch, n), np.inf)
    mid = BAND + 1
    prev[mid] = 2 * costs[:, 0, :n]
    for i in range(1, WIDTH):
        nxt = np.full_like(prev, np.inf)
        radius = min(BAND, i, WIDTH - 1 - i)
        for shift in range(-radius, radius + 1):
            j = mid + shift
            best = np.minimum(prev[j], penalty + np.minimum(prev[j - 1], prev[j + 1]))
            local = costs[:, i, i + shift : i + shift + n]
            nxt[j] = best + (2 if i == WIDTH - 1 else 1) * local
        prev = nxt
    return prev[mid]


def predict(query, gallery, model):
    """Input is a stack of windows, not indices into the archive."""
    if query.ndim != 3 or query.shape[1] != WIDTH:
        raise ValueError("expected a batch of 24-sample windows")
    # Many windows overlap. Cache exact frame vectors, including their NaNs.
    rows = np.ascontiguousarray(query, dtype=np.float64).reshape(-1, query.shape[-1])
    packed = rows.view(np.dtype((np.void, rows.strides[0]))).ravel()
    _, ix, back = np.unique(packed, return_index=True, return_inverse=True)
    d = distances(rows[ix], gallery, model)
    return (
        scores(d[back.reshape(len(query), WIDTH)], model["penalty"]).argmin(1).tolist()
    )
