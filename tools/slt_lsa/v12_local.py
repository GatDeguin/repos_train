"""Local visual dictionary for V12. Fit only on the training part of one fold.

The input has V11's packed layout. Neither the cached motion channels nor
the optional RGB and context columns enter this representation. Each activation
indexes an observed interval, not an annotation or an inferred word boundary.
"""

import numpy as np

WIDTH = 9
STEP = 4
CENTERS = 128
FEATURES = 30 * 7
SIZE = 3 * CENTERS
MAX_WINDOWS = 24_000
ITERATIONS = 12
WRIST = np.array([17, 38])
TIPS = (WRIST[:, None] + np.array([4, 8, 12, 16, 20])).ravel()
FACE = 59 + np.array([7, 25, 9, 30, 4, 5, 11, 29])


def starts(n):
    """Start samples, including both endpoints without padding the signal."""
    if n < 1:
        raise ValueError("empty sequence")
    last = max(n - WIDTH, 0)
    a = np.arange(0, last + 1, STEP)
    return np.append(a, last) if a[-1] != last else a


def windows(x):
    """Return float32 rows, each with 30 pointwise blocks of seven features.

    Point order: two wrists, ten tips relative to shoulders, ten tips relative
    to the corresponding wrist, eight face points in eye-width units. Each block
    has mean xy, signed change xy, absolute change xy, and visibility fraction.
    No step crosses a missing sample, even if the two endpoints are visible.
    """
    x = np.asarray(x)
    if x.ndim != 2 or not len(x) or x.shape[1] < 505:
        raise ValueError("expected a nonempty packed pose sequence")
    m = x[:, 404:505]
    if not ((m == 0) | (m == 1)).all():
        raise ValueError("nonbinary mask")
    m = m.astype(bool)
    xy = x[:, :202].astype(np.float32).reshape(len(x), 101, 2)
    xy[~m] = 0
    if not np.isfinite(xy).all():
        raise ValueError("nonfinite visible coordinate")
    # visual.geometry encodes finger offsets at 3x shoulder scale.
    wrist = xy[:, WRIST]
    tip = xy[:, TIPS]
    absolute = np.repeat(wrist, 5, axis=1) + tip / 3
    valid_tips = m[:, TIPS] & np.repeat(m[:, WRIST], 5, axis=1)
    valid = np.concatenate((m[:, WRIST], valid_tips, valid_tips, m[:, FACE]), axis=1)
    coords = np.concatenate((wrist, absolute, tip, xy[:, FACE]), axis=1)
    coords[~valid] = 0
    ix = starts(len(x))[:, None] + np.arange(min(len(x), WIDTH))
    points = coords[ix]
    seen = valid[ix]
    joint = seen[:, 1:] & seen[:, :-1]
    delta = (points[:, 1:] - points[:, :-1]) * joint[..., None]
    frames = seen.sum(1, dtype=np.float32)[..., None]
    steps = np.maximum(1, joint.sum(1, dtype=np.float32))[..., None]
    out = np.concatenate(
        (
            points.sum(1) / np.maximum(1, frames),
            delta.sum(1) / steps,
            np.abs(delta).sum(1) / steps,
            frames / ix.shape[1],
        ),
        axis=2,
    )
    return out.reshape(len(ix), FEATURES)


def _rows(rows):
    result = []
    for a in rows:
        x = np.asarray(a, dtype=np.float32)
        if (
            x.ndim != 2
            or x.shape[1] != FEATURES
            or not len(x)
            or not np.isfinite(x).all()
        ):
            raise ValueError("expected a finite, nonempty window matrix per clip")
        result.append(x)
    return result


def _sample(rows, rng):
    # Draw uniformly over windows without materializing an entire fold.
    offsets = np.cumsum([0] + [len(x) for x in rows])
    n = int(offsets[-1])
    if not n:
        raise ValueError("empty training fold")
    selected = np.sort(rng.choice(n, min(n, MAX_WINDOWS), replace=False))
    limits = np.searchsorted(selected, offsets)
    out = np.empty((len(selected), FEATURES), dtype=np.float32)
    for i, row in enumerate(rows):
        a, b = limits[i : i + 2]
        out[a:b] = row[selected[a:b] - offsets[i]]
    return out


def _distance(x, centers):
    """Squared Euclidean distance with roundoff clipped at zero."""
    d = x @ centers.T
    d *= -2.0
    d += np.einsum("ij,ij->i", centers, centers)
    d += np.einsum("ij,ij->i", x, x)[:, None]
    return np.maximum(d, 0, out=d)


def _pool(activation):
    """Mean over three chronological parts, equivalent to np.array_split."""
    n = len(activation)
    step, rem = divmod(n, 3)
    pooled = np.zeros((3, CENTERS), dtype=np.float32)
    start = 0
    for j in range(3):
        end = start + step + int(j < rem)
        if end > start:
            pooled[j] = activation[start:end].mean(axis=0)
        start = end
    return pooled.ravel()


class Dictionary:
    """Fixed-budget k-means with fold-specific standardization and temperature."""

    def fit(self, rows, seed):
        rng = np.random.default_rng(seed)
        x = _sample(_rows(rows), rng)
        self.mean = x.mean(0, dtype=np.float64).astype(np.float32)
        self.scale = x.std(0, dtype=np.float64).clip(min=1e-4).astype(np.float32)
        x = (x - self.mean) / self.scale
        c = x[rng.choice(len(x), CENTERS, replace=len(x) < CENTERS)]
        for _ in range(ITERATIONS):
            chosen = _distance(x, c).argmin(1)
            counts = np.bincount(chosen, minlength=CENTERS)
            active = counts > 0
            idx = np.argsort(chosen, kind="stable")
            boundaries = np.r_[0, np.cumsum(counts[active])[:-1]]
            sums = np.add.reduceat(x[idx], boundaries, axis=0, dtype=np.float64)
            # Empty centers keep their previous positions.
            c[active] = sums / counts[active, None]
        self.centers = np.ascontiguousarray(c)
        nearest = np.partition(_distance(x, c), (0, 3), axis=1)
        temp = np.median(nearest[:, 3] - nearest[:, 0])
        self.temperature = np.array([max(temp, 1e-4)], dtype=np.float32)
        return self

    def _activate(self, x):
        # Double-precision distances keep activation stable across batch sizes.
        x = (x.astype(np.float64) - self.mean) / self.scale
        z = _distance(x, self.centers.astype(np.float64))
        z -= z.min(1, keepdims=True)
        z /= -self.temperature[0]
        np.exp(z, out=z)
        z /= z.sum(1, keepdims=True)
        return z.astype(np.float32)

    def activation(self, row):
        """One row per input window, in starts(n) order, no temporal pooling."""
        (x,) = _rows([row])
        return self._activate(x)

    def transform(self, rows):
        """Return 384 features per clip. Batch changes do not change the thirds."""
        rows = _rows(rows)
        result = np.empty((len(rows), SIZE), dtype=np.float32)
        for start in range(0, len(rows), 128):
            batch = rows[start : start + 128]
            a = self._activate(np.concatenate(batch))
            pos = 0
            for i, row in enumerate(batch):
                result[start + i] = _pool(a[pos : pos + len(row)])
                pos += len(row)
        return result

    def state(self):
        return {
            k: getattr(self, k).copy()
            for k in ("mean", "scale", "centers", "temperature")
        }

    @classmethod
    def from_state(cls, state):
        shapes = {
            "mean": (FEATURES,),
            "scale": (FEATURES,),
            "centers": (CENTERS, FEATURES),
            "temperature": (1,),
        }
        if set(state) != set(shapes):
            raise ValueError("wrong dictionary fields")
        model = cls()
        for name, shape in shapes.items():
            x = np.asarray(state[name], dtype=np.float32)
            if x.shape != shape or not np.isfinite(x).all():
                raise ValueError("invalid dictionary tensor")
            if name in ("scale", "temperature") and (x <= 0).any():
                raise ValueError("expected positive scales and temperature")
            setattr(model, name, np.ascontiguousarray(x).copy())
        return model
