"""Local hand configuration, bimanual coordination and matched ablations."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.distance import cdist
from sklearn.svm import SVC

from .v16_model import geometry
from .v17_features import smooth
from .v22_features import arms, baseline

WIDTH = 9
KINDS = ("M", "C", "V17", "V23")
WORDS = ("cuatro", "seis")


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 0.0001)


def block(x):
    """Hand coordinates relative to the wrist stored independently for each hand."""
    n = len(x)
    p = x[:, :202].reshape(n, 101, 2).astype(float)
    m = x[:, 404:505].astype(bool)
    z = []
    for h in [17, 38]:
        v = p[:, h + 1 : h + 21].reshape(n, 5, 4, 2)
        ok = m[:, h : h + 21].all(1)
        # Chain length stabilizes scale as the hand rotates in projection.
        b = np.diff(v, axis=2, prepend=np.zeros_like(v[:, :, :1]))
        arc = norm(b).sum(-1).clip(0.02)
        d = arc.mean(1)[:, None, None]
        tip = v[:, :, 3]
        reach = norm(tip) / arc
        chord = norm(tip - v[:, :, 0]) / norm(b[:, :, 1:]).sum(-1).clip(0.02)
        gap = norm(np.diff(tip, axis=1)) / d[:, :, 0]
        pose = np.column_stack([v[:, :, 1] / d, tip / d]).reshape(n, -1)
        orient = unit(tip).reshape(n, -1)
        shape = np.column_stack(
            [pose, 0.42 * orient, 0.84 * reach, 0.62 * chord, 0.65 * gap]
        )
        ok = ok & (arc.mean(1) > 0.04)
        z.append(np.column_stack([np.where(ok[:, None], shape, 0), ok.astype(float)]))
    return np.stack(z, 1)


def kernel(a, b):
    return 0.5 * np.exp(-cdist(a, b, "sqeuclidean") * 0.51) + 0.5 * np.exp(
        -cdist(a, b, "sqeuclidean") * 0.13
    )


def aggregate(z):
    # Local mean and variations. The window never reads outside the clip.
    avg = uniform_filter1d(z, size=5, axis=0, mode="nearest")
    outer = uniform_filter1d(z, size=9, axis=0, mode="nearest")
    sd = np.sqrt(
        np.maximum(
            0, uniform_filter1d(z * z, size=9, axis=0, mode="nearest") - outer * outer
        )
    )
    return np.column_stack([0.55 * z, 0.78 * avg, 0.34 * outer, 0.34 * sd])


def add_context(x):
    body = arms(x)
    f = geometry(x).numpy()[:, :14].astype(float)
    # Pose-relative differences and coordination with eyes, brow and mouth.
    context = np.nan_to_num(np.column_stack([body[:, :10], f]))
    center = np.median(context, axis=0)
    rel = (context - center) * np.r_[np.full(10, 0.42), np.full(14, 0.95)]
    hand = block(x)
    delta = hand[2:] - hand[:-2]
    speed = np.pad(norm(delta), ((1, 1), (0, 0)))
    vel = np.pad(rel[2:] - rel[:-2], ((1, 1), (0, 0)))
    cross = np.column_stack([speed.clip(0, 1), norm(vel[:, 10:]), norm(vel[:, :10])])
    return np.column_stack([rel, vel, 0.45 * cross]).clip(-1, 1)


def features(x, kind):
    if (
        x.ndim != 2
        or x.shape[1] != 505
        or len(x) < 2 * WIDTH + 1
        or not np.isfinite(x).all()
    ):
        raise ValueError("invalid sequence")
    if kind in ("M", "C"):
        z = aggregate(block(x).reshape(len(x), -1))
        if kind == "C":
            z = np.column_stack([z, 0.78 * aggregate(add_context(x))])
        return z
    ix = (np.arange(len(x))[:, None] + np.arange(-4, 5)).clip(0, len(x) - 1)
    g = geometry(x).numpy()
    if kind == "V17":
        j = np.rint(np.linspace(0, 8, 24)).astype(int)
        w = g[ix[:, j]]
        return baseline(smooth(w.transpose(1, 0, 2)).transpose(1, 0, 2)).astype(float)
    if kind == "V23":
        # Same statistics as V23 on 16 internal steps per local patch.
        j = np.rint(np.linspace(0, 8, 16)).astype(int)
        patches = np.column_stack([arms(x), g])[ix[:, j]]
        y = smooth(patches.transpose(1, 0, 2)).transpose(1, 0, 2)
        from .v23_motion import average

        mu = average(y, 1)
        bins = y.reshape(len(x), 4, 4, -1)
        rel = np.where(np.isfinite(bins).any(2), average(bins, 2) - mu[:, None], 0)
        vel = np.where(np.isfinite(y[:, 1:-1]), y[:, 2:] - y[:, :-2], np.nan)
        signed = average(vel.reshape(len(x), 2, 7, -1), 2)
        return np.column_stack(
            [
                mu,
                np.sqrt(average((y - mu[:, None]) ** 2, 1)),
                rel.reshape(len(x), -1),
                signed.reshape(len(x), -1),
                average(abs(vel), 1),
            ]
        )
    raise ValueError("unknown representation")


def mirror(x):
    z = x.copy()
    p = z[:, :202].reshape(len(z), 101, 2)
    m = z[:, 404:505]
    for l, r in [
        (list(range(17, 38)), list(range(38, 59))),
        ([1, 3, 5, 7, 9, 11, 13, 15], [2, 4, 6, 8, 10, 12, 14, 16]),
    ]:
        p[:, l + r] = p[:, r + l]
        m[:, l + r] = m[:, r + l]
    p[:, :59, 0] *= -1
    return z


def train(items, spans, kind):
    z = []
    target = []
    for k, x in sorted(items.items()):
        for seq in (x, mirror(x)):
            f = features(seq, kind)
            mask = np.full(len(seq), -1)
            for name, windows in spans.get(k, {}).items():
                for a, b in windows:
                    if not 0 <= a < b <= len(seq):
                        raise ValueError("bad span")
                    mask[max(a - 6, 0) : b + 6] = -2
                    mask[a:b] = WORDS.index(name)
            idx = np.flatnonzero(
                (mask >= 0) | ((mask == -1) & (np.arange(len(seq)) % 7 == 3))
            )
            z.append(f[idx])
            target.extend(mask[idx])
    y = np.array(target)
    x = np.vstack(z)
    scale = 1.0
    if kind in ("V17", "V23"):
        ref = x[:: max(1, len(x) // 128)]
        scale = (np.median(cdist(ref, ref, "sqeuclidean")) / 8.0) ** 0.5
    x = x / max(scale, 1e-8)
    gram = kernel(x, x)
    coef = np.zeros((len(x), 2))
    bias = []
    for j in range(2):
        model = SVC(C=4.0, kernel="precomputed", class_weight="balanced", tol=1.0e-5)
        model.fit(gram, (y == j).astype(int))
        coef[model.support_, j] = model.dual_coef_[0]
        bias.append(model.intercept_[0])
    keep = (coef != 0).any(1)
    return {
        "x": x[keep],
        "coeff": coef[keep],
        "bias": np.array(bias),
        "scale": np.array([scale]),
    }


def raw(model, x, kind):
    f = features(x, kind) / model["scale"][0]
    return kernel(f, model["x"]) @ model["coeff"] + model["bias"]


def readout(scores):
    n = len(scores)
    if n < 2 * WIDTH + 1 or not np.isfinite(scores).all():
        raise ValueError("invalid logits")
    sm = uniform_filter1d(scores, size=3, axis=0, mode="nearest")
    sm[:4] = sm[4]
    sm[-4:] = sm[-5]
    best = sm.max(0)
    y = int(np.argmax(best))
    i = max(4, int(sm[:, y].argmax()))
    return {
        "scores": best.tolist(),
        "choice": y,
        "word": WORDS[y] if best[y] > 0 else "",
        "span": [i - 4, i + 5],
    }


def matched(x, span):
    a, b = span
    h = np.nan_to_num(np.diff(arms(x)[:, 6:10], axis=0))
    e = norm(h)
    prev = np.r_[0, np.cumsum(e)]
    all_e = (prev[WIDTH - 1 :] - prev[: len(x) - WIDTH + 1]) / (WIDTH - 1)
    opts = [i for i in range(len(all_e)) if i + WIDTH <= a or i >= b]
    i = min(opts, key=lambda i: (abs(all_e[i] - all_e[a]), i))
    return [i, i + WIDTH], [float(all_e[a]), float(all_e[i])]


def hide(x, span, inner=False, region="digits"):
    a, b = span
    if not 0 <= a < b <= len(x):
        raise ValueError("invalid occlusion")
    if inner:
        a += 1
        b -= 1
    ids = {
        "digits": [*range(18, 38), *range(39, 59)],
        "face": [*range(7), *range(59, 101)],
        "hands": list(range(17, 59)),
        "wrists": [11, 12, 17, 38],
    }[region]
    idx = np.array(ids)
    z = x.copy()
    z[a:b, np.r_[2 * idx, 2 * idx + 1, 404 + idx]] = 0
    return z


def alter(x, mode):
    if mode == "null":
        return np.zeros_like(x)
    if mode == "static":
        return np.repeat(x[len(x) // 2 : len(x) // 2 + 1], len(x), 0)
    if mode == "reverse":
        return x[::-1].copy()
    if mode == "shuffle":
        return x[np.random.default_rng(2401).permutation(len(x))]
    if mode in ("early", "late"):
        u = np.linspace(0, 1, len(x))
        j = np.rint(
            (len(x) - 1) * u + (-1 if mode == "early" else 1) * 2 * np.sin(np.pi * u)
        ).astype(int)
        return x[j]
    if mode in ("face", "hands"):
        return hide(x, [0, len(x)], region=mode)
    if mode == "lag":
        z = x.copy()
        ix = np.r_[0:14, 118:202, 404:411, 463:505]
        z[:, ix] = x[np.maximum(np.arange(len(x)) - 5, 0)][:, ix]
        return z
    raise ValueError("bad control")
