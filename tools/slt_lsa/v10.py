"""V10 research pipeline. Clip inference never receives a caption or another clip id."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .transfer import digest
from .v6 import SEEDS
from .v6_score import load
from .v10_loop import cache, run
from .v10_mil import Detector
from .v10_spanish import Spanish


def nuisance(x):
    """Baseline using only the number and availability of observations."""
    x = torch.as_tensor(x)
    if x.ndim != 2 or x.shape[1] < 505 or not len(x):
        raise ValueError("incomplete observations")
    mask = x[:, 404:505].float()
    lengths = torch.tensor([len(x)], dtype=torch.float).log()
    parts = [lengths, lengths.square()]
    for a, b in [(0, 17), (17, 38), (38, 59), (59, 101)]:
        m = mask[:, a:b].mean(-1)
        parts.extend(
            [
                m.mean()[None],
                m.std(unbiased=False)[None],
                m.diff(prepend=m[:1]).abs().mean()[None],
                torch.stack(
                    [w.mean() for w in torch.tensor_split(m, 4)]
                    if len(m) >= 4
                    else [m.mean()] * 4
                ),
            ]
        )
    return torch.cat(parts)


def ridge(xs, y):
    f = torch.stack([nuisance(x) for x in xs]).double()
    y = y.double()
    mu = f.mean(0)
    sd = f.std(0, unbiased=False).clamp_min(1e-3)
    centered = ((f - mu) / sd).clamp(-4, 4)
    z = torch.cat([centered, centered.square()], 1)
    p = (y.sum(0) + 0.5) / (len(y) + 1)
    w = torch.linalg.solve(z.T @ z + len(y) * 0.3 * torch.eye(z.size(1)), z.T @ (y - p))
    return {"mu": mu, "sd": sd, "w": w.contiguous(), "freq": p}


def nuisance_scores(state, xs):
    f = torch.stack([nuisance(x) for x in xs]).double()
    z = ((f - state["mu"]) / state["sd"]).clamp(-4, 4)
    prob = state["freq"] + torch.cat([z, z.square()], 1) @ state["w"]
    return prob.clamp(0.0001, 0.9999).logit().float()


def get_net(root, name, classes, selected):
    folder = root / name
    if digest(folder / "fit.json") != selected["models"][name]:
        raise ValueError("wrong fit")
    cfg = load(folder / "fit.json")
    args = cfg["args"]
    if (
        args["cohort"] != selected["train"]
        or args["shuffled"] != (name == "permuted")
        or args["variant"] != selected["selected"]["arm"]
        or args["seed"] not in SEEDS
        or (
            name != "permuted"
            and name
            != f"{args['variant']}-{selected['selected']['budget']}-{args['seed']}"
        )
    ):
        raise ValueError("different cohort, architecture or seed")
    file = folder / "weights.safetensors"
    if digest(file) != cfg["sha"]:
        raise ValueError("invalid detector weights")
    net = Detector(classes, args["variant"])
    state = load_file(str(file))
    bias = state.pop("calibration")
    net.load_state_dict(state)
    return net.eval(), bias


def ensemble(networks, xs):
    """Return one independent logit vector per clip and per seed."""
    by_seed = []
    for i in range(0, len(xs), 32):
        items = cache(xs[i : i + 32])
        by_seed.append(torch.stack([run(net, items, b) for net, b in networks]))
    return torch.cat(by_seed, dim=1)


class Translator:
    """The primary translator uses only the 505 geometric features, on CPU."""

    def __init__(self, root, device="cpu"):
        root = Path(root)
        if str(device) != "cpu":
            raise ValueError("V10 replay requires CPU")
        card = load(root / "model.json")
        if (
            card["version"] != 10
            or card["release"]
            or digest(root / "frozen.json") != card["freeze"]
        ):
            raise ValueError("invalid V10 card")
        f = load(root / "frozen.json")
        s = load(root / "selected.json")
        if (
            digest(root / "selected.json") != f["selection"]
            or f["selected"] != s["selected"]
            or digest(root / "language/model.json") != f["language"]
            or digest(root / "concepts.json") != s["concepts"]
        ):
            raise ValueError("frozen model mismatch")
        self.language = Spanish(root / "language")
        self.concepts = load(root / "concepts.json")
        if self.language.concepts != self.concepts:
            raise ValueError("label mapping drift")
        self.names = [
            f"{s['selected']['arm']}-{s['selected']['budget']}-{seed}" for seed in SEEDS
        ]
        self.networks = [get_net(root, n, len(self.concepts), s) for n in self.names]
        self.selection = s

    @torch.inference_mode()
    def detect(self, xs):
        return ensemble(self.networks, xs)

    def generate(self, xs):
        return self.language.generate(self.detect(xs).mean(0))

    def infer(self, x):
        return self.generate([x])[0]


def transform(x, mode):
    """Intervene before binning. Remove stored velocities and recompute them."""
    if mode == "real":
        return x
    if mode == "static":
        out = np.repeat(x[len(x) // 2 : len(x) // 2 + 1], len(x), 0)
    elif mode == "blank":
        out = np.zeros_like(x)
    elif mode == "reverse":
        out = x[::-1].copy()
    elif mode == "trim":
        cut = min(7, (len(x) - 1) // 2)
        out = x[cut : len(x) - cut].copy()
    elif mode == "shuffle":
        out = x[np.random.default_rng(61410 + len(x)).permutation(len(x))]
    elif mode in ("no_hands", "no_face"):
        out = x.copy()
        a, b = (17, 59) if mode == "no_hands" else (59, 101)
        out[:, a * 2 : b * 2] = 0
        out[:, 404 + a : 404 + b] = 0
    else:
        raise ValueError("unexpected intervention")
    out[:, 202:404] = 0
    mask = out[:, 404:505] > 0
    out[1:, 202:404] = (
        2
        * np.diff(out[:, :202].astype("f"), axis=0)
        * np.repeat(mask[1:] & mask[:-1], 2, axis=1)
    ).astype(out.dtype)
    return out
