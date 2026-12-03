"""T51 fixed48 features; repeated native timestamps carry no velocity evidence.

Same 873 input channels and edge graph as T50. Repetition is sampling, not an
observed time step: positions/masks remain, while derivative visibility is false.
This full-clip representation is offline, not a streaming-camera claim.
"""
import math
import numpy as np

STEPS, K = 48, 104
MODES = ("relation", "raw", "nuisance")
EDGES = []
for w in (33, 54):
    EDGES.extend((w+j, w+(j-1 if (j-1) % 4 else 0)) for j in range(1, 21))
    tips = [w+j for j in (4, 8, 12, 16, 20)]
    EDGES.extend((a, b) for i, a in enumerate(tips) for b in tips[i+1:])
    EDGES.extend((j, 0) for j in tips)
    EDGES.extend((w, j) for j in (0, 11, 12))
EDGES.extend([(33, 54)] + [(33+j, 54+j) for j in (4, 8, 12, 16, 20)])
EI, EJ = np.asarray(EDGES).T
FD = 6*K + 3*len(EDGES) + 3


def sample_indices(n):
    if int(n) != n or n < 1:
        raise ValueError("at least one native frame is required")
    return np.rint(np.linspace(0, int(n)-1, STEPS)).astype(np.int64)


def sampled_arrays(x, mask, fps, duration):
    x, mask = np.asarray(x), np.asarray(mask)
    if x.shape != (len(x), K, 2) or mask.shape != x.shape[:-1] or mask.dtype != np.bool_:
        raise ValueError("invalid native coordinate/mask layout")
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(duration) or duration <= 0:
        raise ValueError("invalid native clock")
    ix = sample_indices(len(x))
    q = (x[ix].copy(), mask[ix].copy(), ix.astype(np.float64)/float(fps), float(duration))
    return q, {"native_frames": len(x), "sampled_frames": STEPS,
               "unique_native_frames": int(len(np.unique(ix))),
               "duplicated_intervals": int((np.diff(ix) == 0).sum())}


def features(q, mode):
    x, m, times, duration = q
    x, m, times = np.asarray(x), np.asarray(m), np.asarray(times, dtype=np.float64)
    if x.shape != (STEPS, K, 2) or m.shape != (STEPS, K) or m.dtype != np.bool_:
        raise ValueError("invalid sampled layout")
    if times.shape != (STEPS,) or not np.isfinite(times).all():
        raise ValueError("invalid sampled clock")
    dt = np.diff(times)
    if (dt < 0).any() or not np.isfinite(duration) or duration <= 0 or not np.isfinite(x).all():
        raise ValueError("nonmonotonic clock or nonfinite source")
    x = np.where(m[..., None], x, 0).astype(np.float32)
    if mode == "nuisance":
        x[:] = 0
    elif mode not in MODES:
        raise ValueError("unknown feature mode")
    positive_dt = dt > 0
    dm = np.zeros_like(m)
    dm[1:] = m[1:] & m[:-1] & positive_dt[:, None]
    safe_dt = np.where(positive_dt, dt, 1.)
    v = np.zeros_like(x)
    v[1:] = np.clip(np.diff(x, axis=0)/safe_dt[:, None, None], -20, 20)
    v = np.where(dm[..., None], v, 0)
    pm = m[:, EI] & m[:, EJ]
    relation = x[:, EI]-x[:, EJ] if mode == "relation" else x[:, EI]
    relation = np.where(pm[..., None], relation, 0)
    elapsed = times-times[0]
    # A single native timestamp has no elapsed-time signal; never divide by zero.
    fractional = elapsed/elapsed[-1] if elapsed[-1] > 0 else np.zeros_like(elapsed)
    clock = np.stack([elapsed, fractional, np.full(STEPS, math.log(duration))], -1)
    z = np.concatenate([x.reshape(STEPS, -1), m, v.reshape(STEPS, -1), dm,
                        relation.reshape(STEPS, -1), pm, clock], -1).astype(np.float32)
    if z.shape != (STEPS, FD) or not np.isfinite(z).all():
        raise ValueError("feature contract failed")
    return z


def bucket_schedule(lengths, seed, epochs, batch=32, bucket_batches=16):
    """Lengths come only from frozen FIT targets; same agenda in all arms."""
    if not lengths or min(lengths) < 2 or batch < 1 or epochs < 1:
        raise ValueError("invalid target schedule")
    rng = np.random.default_rng(seed)
    agenda = []
    for _ in range(epochs):
        order = rng.permutation(len(lengths)).tolist()
        groups = []
        for start in range(0, len(order), batch*bucket_batches):
            bucket = sorted(order[start:start+batch*bucket_batches], key=lambda i: lengths[i])
            groups.extend(bucket[j:j+batch] for j in range(0, len(bucket), batch))
        rng.shuffle(groups)
        assert sorted(i for group in groups for i in group) == list(range(len(lengths)))
        agenda.append(groups)
    return agenda
