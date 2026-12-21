"""Causal region measurements at 16 Hz on the compact V11 pose layout.

The geometry is two-dimensional. Axis displacements are observable proxies,
not calibrated 3-D angles. Missing values and differences across missing
samples are zero. Quality uses only masks. No clip statistics are computed.
"""

import numpy as np

DIMS = {"head": 24, "face": 36, "hands": 48, "quality": 8}
_WRISTS = np.array([17, 38])
# The middle metacarpophalangeal joint followed by the five fingertips.
_HAND = _WRISTS[:, None] + np.array([9, 4, 8, 12, 16, 20])
# Indices in visual.FACE for nose, eye corners, brows, lids and mouth.
_FACE = [0, 7, 25, 17, 35, 18, 36, 22, 39, 20, 38, 4, 5, 11, 29]


def _frame(axis):
    # A row vector times this matrix is expressed along and across the
    # given segment, divided by its length. The packed spans are near one.
    scale2 = np.sum(axis * axis, axis=1)
    valid = scale2 > 1e-8
    a, b = axis.T / np.where(valid, scale2, 1)
    return np.stack((a, -b, b, a), 1).reshape(-1, 2, 2), valid


def _diff(v, ok):
    delta = np.zeros_like(v)
    delta[1:] = (v[1:] - v[:-1]) * (ok[1:] & ok[:-1])
    return delta


def _dynamic(v, ok, indices):
    """Pose, one-step differences and four reversal magnitudes at lag 3."""
    v = np.where(ok, v, 0)
    w = v[:, indices]
    seen = np.broadcast_to(ok, v.shape)[:, indices]
    turn = np.zeros_like(w)
    if len(w) >= 7:
        prefix = np.vstack([np.zeros((1, 4), dtype=int), np.cumsum(~seen, axis=0)])
        complete = prefix[7:] == prefix[:-7]
        d = w[3:] - w[:-3]
        p, q = d[:-3], d[3:]
        turn[6:] = np.where(complete & (p * q < 0), np.minimum(abs(p), abs(q)), 0)
    return np.column_stack((v, _diff(v, ok), turn))


def _head(points, visible, origin, axes, reference):
    # BODY in visual.py begins with nose, eye pair, ear pair. In that
    # order, the axes point from anatomical right towards anatomical left.
    p = (points[:, :5] - origin) @ axes
    nose = p[:, 0]
    v = np.column_stack(
        (
            nose,
            nose - (p[:, 1] + p[:, 2]) / 2,
            nose - (p[:, 3] + p[:, 4]) / 2,
            p[:, 1] - p[:, 2],
            p[:, 3] - p[:, 4],
        )
    )
    n = visible[:, 0]
    eye = visible[:, 1] & visible[:, 2]
    ear = visible[:, 3] & visible[:, 4]
    ok = np.column_stack((n, n & eye, n & ear, eye, ear)) & reference[:, None]
    return _dynamic(v, ok.repeat(2, axis=1), [0, 1, 2, 3])


def _face(f, m):
    # Eye width in the mesh is independent of the body and hand tracker.
    axis = f[:, 25] - f[:, 7]
    axes, ok = _frame(axis)
    ok &= m[:, _FACE].all(1)
    p = (f - (f[:, 7:8] + f[:, 25:26]) / 2) @ axes
    u, v = p.transpose(2, 1, 0)
    left = v[22] - v[17]
    right = v[39] - v[35]
    roll = axis[:, 1] / np.maximum(np.linalg.norm(axis, axis=1), 1e-4)
    data = np.column_stack(
        (
            u[0],
            v[0],
            roll,
            left,
            right,
            v[22] - v[18],
            v[39] - v[36],
            v[20] - v[22],
            v[38] - v[39],
            v[5] - v[4],
            u[29] - u[11],
            v[11] - v[4],
            v[29] - v[4],
            (u[11] + u[29]) / 2 - u[0],
            left - right,
            v[11] - v[29],
        )
    )
    return _dynamic(data, ok[:, None], [0, 1, 2, 9])


def _hands(points, m, origin, axes, reference):
    wrists = (points[:, _WRISTS] - origin) @ axes
    # Only the wrist itself is absolute. visual.geometry encodes all
    # remaining landmarks as wrist offsets in triple shoulder units.
    offsets = (points[:, _HAND].reshape(len(m), 12, 2) @ axes) / 3
    seen = m[:, _WRISTS] & reference[:, None]
    valid = seen[:, :, None] & m[:, _HAND]
    pos = np.concatenate((wrists[:, :, None, :], offsets.reshape(-1, 2, 6, 2)), axis=2)
    ok = np.concatenate((seen[:, :, None], valid), axis=2)[..., None]
    pos = np.where(ok, pos, 0)
    # One hand contributes 14 coordinates, 6 signed changes (wrist, thumb,
    # index), and speeds of the wrist and the two wrist-relative fingertips.
    delta = _diff(pos, ok)[:, :, [0, 2, 3]]
    speed = np.linalg.norm(delta, axis=3)
    gap = (wrists[:, 0] - wrists[:, 1]) * seen.all(1)[:, None]
    return np.column_stack(
        (pos.reshape(-1, 28), gap, delta.reshape(-1, 12), speed.reshape(-1, 6))
    )


def signal(x):
    """Map compact [T, >=505] geometry to four [T, DIMS[key]] float32 arrays."""
    x = np.asarray(x)
    if x.ndim != 2 or len(x) == 0 or x.shape[1] < 505:
        raise ValueError("expected a nonempty packed sequence")
    m = x[:, 404:505]
    if not ((m == 0) | (m == 1)).all():
        raise ValueError("nonbinary observation mask")
    m = m.astype(bool)
    xy = x[:, :202].astype(np.float32).reshape(-1, 101, 2)
    xy[~m] = 0
    if not np.isfinite(xy).all():
        raise ValueError("nonfinite visible landmark")
    origin = (xy[:, 7:8] + xy[:, 8:9]) / 2
    axes, reference = _frame(xy[:, 7] - xy[:, 8])
    shoulders = m[:, 7] & m[:, 8]
    reference &= shoulders
    out = {
        "head": _head(xy, m, origin, axes, reference),
        "face": _face(xy[:, 59:], m[:, 59:]),
        "hands": _hands(xy, m, origin, axes, reference),
        "quality": np.column_stack(
            (
                shoulders,
                m[:, 0],
                m[:, 1] & m[:, 2],
                m[:, 3] & m[:, 4],
                m[:, 59:].mean(1),
                m[:, 17:38].mean(1),
                m[:, 38:59].mean(1),
                m[:, 17] & m[:, 38],
            )
        ).astype(np.float32),
    }
    if not all(np.isfinite(z).all() for z in out.values()):
        raise ValueError("invalid projected landmarks")
    return out
