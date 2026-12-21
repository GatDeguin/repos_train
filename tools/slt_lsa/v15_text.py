"""Offline Spanish generation probe. No deployment or access to DEV references."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from .transfer import digest
from .v9_data import save
from .v10 import transform
from .v11_surface import SIGNED
from .v13_data import verified_json
from .v13_train import configure
from .v14_data import load_pose, read
from .v15_model import extract
from .v15_train import ARCHIVE, PROTOCOL, SOURCE

TEXT = PROTOCOL.with_name("SLT_V15_TEXT_PROTOCOL.md")
SEEDS = (15101, 15102)
EPOCHS = 48
MODES = ("real", "shuffle", "reverse", "static", "blank")


def packed(layer, x, n):
    seq = pack_padded_sequence(x, n.cpu(), batch_first=True, enforce_sorted=False)
    h, _ = layer(seq)
    return pad_packed_sequence(h, batch_first=True)[0]


class Generator(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.12)
        )
        self.enc = nn.GRU(128, 80, bidirectional=True, batch_first=True)
        self.rate = nn.Linear(160, 1)
        self.dec = nn.GRU(162, 80, batch_first=True, bidirectional=True)
        self.out = nn.Sequential(
            nn.LayerNorm(160), nn.Dropout(0.12), nn.Linear(160, size)
        )

    def encode(self, x, n):
        h = packed(self.enc, self.project(x), n)
        valid = torch.arange(h.shape[1])[None, :] < n[:, None]
        count = (F.softplus(self.rate(h).squeeze(-1)) * valid).sum(1)
        return h, count

    def decode(self, h, n, count):
        # Both sampling locations and the number of slots are inferred at test time.
        u = torch.arange(int(count.max()))[None, :]
        frac = ((u + 0.5) / count[:, None]).clamp(max=1.0)
        pos = frac * (n[:, None] - 1)
        lo = pos.floor().long()
        hi = pos.ceil().long()
        idx = torch.arange(len(n))[:, None]
        a = torch.lerp(h[idx, lo], h[idx, hi], (pos - lo).unsqueeze(-1))
        z = torch.cat(
            [a, frac[..., None], (1 / (1 + u)).expand(len(count), -1).unsqueeze(-1)], 2
        )
        seq = packed(self.dec, z, count)
        return self.out(seq[u < count[:, None]])


def batch(mats):
    return pad_sequence(mats, batch_first=True), torch.tensor(
        [len(x) for x in mats], dtype=torch.long
    )


def fit(mats, gold, seed, size):
    torch.manual_seed(seed)
    model = Generator(mats[0].shape[1], size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.0003
    )
    order = np.random.default_rng(seed)
    history = []
    for i in range(EPOCHS):
        epochs = []
        for ix in np.array_split(order.permutation(len(mats)), (len(mats) + 31) // 32):
            x, n = batch([mats[j] for j in ix])
            labels = [gold[j] for j in ix]
            m = torch.tensor([len(a) for a in labels])
            h, rate = model.encode(x, n)
            logits = model.decode(h, n, m)
            target = torch.cat(labels)
            token = F.cross_entropy(logits, target)
            length = F.smooth_l1_loss(rate.log(), m.float().log())
            loss = token + 2 * length
            if not torch.isfinite(loss):
                raise ValueError("nonfinite train loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            epochs.append([token.item(), length.item()])
        sched.step()
        history.append(np.mean(epochs, axis=0).tolist())
        if i % 8 == 7:
            print(seed, i + 1, history[-1], flush=True)
    return model.eval(), history


def load_input(folder, c):
    return load_pose(folder / (c["key"] + ".npz"), c["key"], c["pose"])


def normalize(x, state):
    return torch.from_numpy(
        np.clip((x - state["center"]) / state["scale"], -4, 4).astype("f")
    )


def training(root, out, check=False):
    configure()
    if not check:
        out.mkdir(parents=True, exist_ok=False)
    rows = verified_json(root / "r14/data.json", SOURCE)["clips"]
    clips = verified_json(root / "report14.json", ARCHIVE)["clips"]
    if [c["key"] for c in rows] != [c["key"] for c in clips]:
        raise ValueError("text/pose pairing drift")
    targets = [SIGNED.findall(c["text"].lower()) for c in clips]
    vocab = sorted({w for seq in targets for w in seq})
    index = {w: i for i, w in enumerate(vocab)}
    gold = [torch.tensor([index[w] for w in seq], dtype=torch.long) for seq in targets]
    if not all(len(seq) > 0 for seq in gold):
        raise ValueError("empty training label")
    matrices = [
        extract(load_input(root / "work/x", c), ("v15",))[0]["v15"] for c in rows
    ]
    v = np.vstack(matrices)
    state = {"center": v.mean(0), "scale": v.std(0).clip(1e-5)}
    mats = [normalize(a, state) for a in matrices]
    save(out / "vocab.json", vocab)
    if not check:
        np.savez(out / "norm.npz", **state)
    with np.load(out / "norm.npz", allow_pickle=False) as norm:
        if not all(np.array_equal(norm[k], a) for k, a in state.items()):
            raise ValueError("normalization changed")
    files = {f: digest(out / f) for f in ("norm.npz", "vocab.json")}
    for seed in SEEDS:
        model, history = fit(mats, gold, seed, len(vocab))
        path = out / f"{seed}.safetensors"
        if not check:
            save_file(model.state_dict(), str(path))
        weights = load_file(path)
        if set(model.state_dict()) != set(weights) or not all(
            torch.equal(w, weights[k]) for k, w in model.state_dict().items()
        ):
            raise ValueError("refit mismatch")
        files[path.name] = digest(path)
        save(out / f"{seed}.json", history)
    save(
        out / "fit.json",
        {
            "data": SOURCE,
            "protocol": digest(TEXT),
            "files": files,
            "epochs": EPOCHS,
            "seeds": list(SEEDS),
            "release": False,
        },
    )


def restore(out):
    fit = read(out / "fit.json")
    if (
        fit["data"] != SOURCE
        or fit["protocol"] != digest(TEXT)
        or fit["release"]
        or any(digest(out / k) != h for k, h in fit["files"].items())
    ):
        raise ValueError("changed model")
    vocab = read(out / "vocab.json")
    with np.load(out / "norm.npz", allow_pickle=False) as arr:
        norm = dict(arr)
    models = []
    for seed in SEEDS:
        model = Generator(len(norm["center"]), len(vocab))
        model.load_state_dict(load_file(out / f"{seed}.safetensors"))
        models.append(model.eval())
    return models, norm, vocab


def tokens(logits, count, vocab):
    ids = logits.argmax(1).split(count.tolist())
    return [
        " ".join(vocab[i] for i in seq.tolist()).replace("¿ ", "¿").replace(" ?", "?")
        for seq in ids
    ]


@torch.inference_mode()
def generate(models, mats, vocab, replicas):
    x, n = batch(mats)
    states = [model.encode(x, n) for model in models]
    count = torch.stack([q[1] for q in states]).mean(0).round().long().clamp(1, 128)
    z = torch.stack(
        [
            model.decode(h, n, count)
            for model, (h, _) in zip(models, states, strict=True)
        ]
    ).mean(0)
    outputs = {"ensemble": tokens(z, count, vocab)}
    if replicas:
        for seed, model, (h, rate) in zip(SEEDS, models, states, strict=True):
            m = rate.round().long().clamp(1, 128)
            outputs[f"seed{seed}"] = tokens(model.decode(h, n, m), m, vocab)
    return outputs


def probe(root, out, dev):
    configure()
    models, norm, vocab = restore(out)
    tag = "dev" if dev else "train"
    if dev:
        path = root / "held15/data.json"
        rows = verified_json(path, read(out.parent / "dev_seal.json")["data"])["clips"]
        folder = root / "held15/x"
    else:
        path = root / "r14/data.json"
        rows = verified_json(path, SOURCE)["clips"]
        folder = root / "work/x"
    data = {}
    for c in rows:
        x = load_input(folder, c)
        a, _ = extract(x, ("v15", "shuffle", "blank"))
        sets = {"real": a["v15"], "shuffle": a["shuffle"], "blank": a["blank"]}
        for mode in ("reverse", "static"):
            sets[mode] = extract(transform(x, mode), ("v15",))[0]["v15"]
        data[c["key"]] = {m: normalize(d, norm) for m, d in sets.items()}

    def infer(keys, bs):
        pred = {k: {} for k in keys}
        for i in range(0, len(keys), bs):
            part = keys[i : i + bs]
            for mode in MODES:
                vals = generate(
                    models, [data[k][mode] for k in part], vocab, mode == "real"
                )
                for t, v in vals.items():
                    for k, s in zip(part, v, strict=True):
                        pred[k][mode if t == "ensemble" else t] = s
        return pred

    result = infer(list(data), 24)
    if result != infer(list(data)[::-1], 13):
        raise ValueError("batch order drift")
    dest = out / f"{tag}.json"
    save(dest, result)
    save(
        out / f"{tag}_seal.json",
        {
            "pred": digest(dest),
            "data": digest(path),
            "fit": digest(out / "fit.json"),
            "vocab": digest(out / "vocab.json"),
            "release": False,
        },
    )
    print(tag, len(result), "sealed", digest(dest), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("out", type=Path)
    arg.add_argument("mode", choices=["fit", "refit", "train", "dev"])
    a = arg.parse_args()
    if a.mode in ("fit", "refit"):
        training(a.root, a.out, a.mode == "refit")
    else:
        probe(a.root, a.out, a.mode == "dev")
