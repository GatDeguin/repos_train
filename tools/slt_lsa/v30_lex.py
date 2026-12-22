"""Learn word evidence from bags of local motions, no sentence candidates at inference."""

from pathlib import Path

import numpy as np
from safetensors.numpy import load
from scipy.sparse import csr_matrix
from scipy.special import softmax

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import verify
from .v30_data import build
from .v30_model import norm


def unit(u):
    return u / np.linalg.norm(u, axis=-1, keepdims=True).clip(1.0e-5)


def patches(x):
    # Six phases, shape and change treated as separate channels.
    pos = [*range(16), *range(30, 176)]
    z = x[..., pos]
    z = z[:, np.arange(0, 38, 3)[:, None] + np.arange(0, 11, 2)]
    mu = z.mean(2)
    d = z - mu[:, :, None, :]
    return np.concatenate(
        (unit(mu) * 0.5, unit(d.reshape(len(x), len(mu[0]), -1))), axis=-1
    ).astype("f")


def fit(root):
    x, stats, texts, stamp = build(root)
    vocab = ["<pad>", "<s>", "</s>"] + sorted(set(" ".join(texts).split()))
    lookup = {w: i for i, w in enumerate(vocab)}
    p = patches(norm(x, stats).mean(1))
    mat = p.reshape(-1, p.shape[-1])
    mu = mat.mean(0)
    cov = (mat - mu).T @ (mat - mu) / len(mat)
    d, Q = np.linalg.eigh(cov)
    U = (Q[:, -96:] / d[-96:].clip(1.0e-5) ** 0.25).astype("f")
    vectors = unit((p - mu) @ U)
    ii, jj = zip(
        *[(i, lookup[w]) for i, s in enumerate(texts) for w in sorted(set(s.split()))],
        strict=True,
    )
    params = {
        "mu": mu,
        "U": U,
        "prototypes": vectors,
        "rows": np.array(ii),
        "cols": np.array(jj),
    }
    weights = write_arrays(root / "r30/lex.safetensors", params)
    return save(
        root / "r30/lex.json",
        {
            "train": stamp,
            "weights": weights,
            "vocab": vocab,
            "code": digest(Path(__file__)),
        },
    )


def restore(root, stamp, vocab):
    cfg = read(root / "r30/lex.json", stamp)
    path = root / "r30/lex.safetensors"
    verify(
        cfg["weights"] == digest(path)
        and cfg["code"] == digest(Path(__file__))
        and cfg["vocab"] == vocab
    )
    state = load(path.read_bytes())
    state["index"] = csr_matrix(
        (np.ones(len(state["rows"]), dtype="f"), (state["rows"], state["cols"])),
        shape=(len(state["prototypes"]), len(vocab)),
    )
    return state


def score(state, x):
    z = unit((patches(x) - state["mu"]) @ state["U"])
    p = state["prototypes"]
    # Average only the strongest local correspondences to tolerate subtitle lead and lag.
    out = []
    for i in range(0, len(z), 8):
        q = z[i : i + 8]
        sims = (q.reshape(-1, 96) @ p.reshape(-1, 96).T).reshape(
            len(q), q.shape[1], len(p), p.shape[1]
        )
        best = sims.max(3)
        local = best - best.mean(2, keepdims=True)
        peak = np.sort(local, axis=1)[:, -3:].mean(1)
        w = softmax(peak * 24, axis=1)
        prob = w @ state["index"]
        base = np.asarray(state["index"].mean(0))
        out.append(np.log((prob + 0.003) / (base + 0.003)).clip(-2.0, 3.0))
    return np.vstack(out)


if __name__ == "__main__":
    print(fit(Path(".")))
