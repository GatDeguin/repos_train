"""Controlled fine-tuning of V5 with ordered facial motion and Google GLR."""

import json
import re
from pathlib import Path

import sentencepiece as sp
import torch
from safetensors.torch import load_file
from torch import nn

from .model import BOS, EOS, WIDTH
from .transfer import digest
from .units import FEATURES, H, UnitTranslator, bins, collate

DYN = 4 * 42 * 2 * 2
DENSE = 729 * 2 * 2 * 2
ARMS = ("A", "B", "C")
SEEDS = (61201, 61202, 61203)
TOTAL = FEATURES + DYN + DENSE


def tile(x, steps):
    n = len(x)
    padded = torch.nn.functional.pad(x.reshape(n, -1), (0, 0, 0, (-n) % steps))
    return padded.reshape(len(padded) // steps, -1)


def ordered(x):
    """16 Hz. Position relative to a clip mean and signed velocities. Keep all phases."""
    v = x[:, 463:505].repeat_interleave(2, 1)
    coords = x[:, 118:202]
    center = (v * coords).sum(0) / v.sum(0).clamp_min(1)
    offset = (coords - center) * v
    delta = x[:, 320:404]  # already doubled by encode.pack, masked at observation gaps
    return tile(torch.cat((offset, delta), dim=1).mul(12).clamp(-4, 4), 4)


def dense(raw, box, n):
    """8 Hz. Preserve turns, suppress persistent shape and downweight uncertain points."""
    p = torch.as_tensor(raw, dtype=torch.float32)
    roi = torch.as_tensor(box, dtype=torch.float32)
    m = (n + 1) // 2
    if (
        p.shape != (m, 729, 3)
        or roi.shape != (m, 3)
        or not (p.isfinite().all() and roi.isfinite().all())
        or (p[:, :, 2] < 0).any()
    ):
        raise ValueError("invalid GLR trajectory")
    q = (roi[:, 2] > 0)[:, None, None] / (1 + (p[:, :, 2:] / 8).square())
    xy = p[:, :, :2]
    relative = xy - (q * xy).sum(0) / q.sum(0).clamp_min(1e-6)
    delta = torch.zeros_like(xy)
    delta[1:] = (xy[1:] - xy[:-1]) * torch.minimum(q[1:], q[:-1])
    z = torch.cat((relative * q, delta), dim=2)
    return tile((z / 14).clamp(-4, 4), 2)


def assemble(x, raw=None, box=None):
    x = torch.as_tensor(x, dtype=torch.float32)
    if x.ndim != 2 or x.shape[1] != WIDTH or len(x) == 0:
        raise ValueError("invalid frames")
    common = bins(x)
    extra = (
        dense(raw, box, len(x))
        if raw is not None
        else common.new_zeros(len(common), DENSE)
    )
    return torch.cat((common, ordered(x), extra), -1).half()


class Vocabulary:
    """Keep every V5 word id and append two independently generated punctuation tokens."""

    def __init__(self, path):
        self.sp = sp.SentencePieceProcessor(model_file=str(path))
        self.special = {"¿": len(self.sp), "?": len(self.sp) + 1}
        self.table = [self.sp.decode([i]) for i in range(len(self.sp))] + list(
            self.special
        )

    def __len__(self):
        return len(self.table)

    def encode(self, text):
        ids = []
        for tok in re.findall(r"\w+|[¿?]", text.lower()):
            if tok in self.special:
                ids.append(self.special[tok])
            else:
                ids.extend(self.sp.encode(tok))
        return [BOS, *ids, EOS]

    def decode(self, ids):
        stop = ids.index(EOS) if EOS in ids else len(ids)
        words = " ".join(self.table[j] for j in ids[:stop])
        return words.replace("¿ ", "¿").replace(" ?", "?").strip()


class V6Translator(UnitTranslator):
    def __init__(self, vocab, unit_ids, arm):
        if arm not in ARMS:
            raise ValueError("unknown V6 arm")
        super().__init__(vocab, unit_ids, True)
        self.arm = arm

        # The networks have identical tensor sizes and random draws in all arms.
        # Mask unused modalities before the bias-free projections.
        def projection(d):
            return nn.Sequential(
                nn.Dropout(0.18),
                nn.Linear(d, 48, bias=False),
                nn.LayerNorm(48, elementwise_affine=False),
                nn.GELU(),
                nn.Linear(48, H, bias=False),
            )

        self.ordered_face = projection(DYN)
        self.glr = projection(DENSE)
        self.detect = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, 2))

    def initialize(self, base):
        dst = self.state_dict()
        for name, src in base.items():
            if src.shape != dst[name].shape:
                if (
                    name
                    not in {
                        "embed.weight",
                        "output.4.weight",
                        "output.4.bias",
                        "lex.weight",
                        "lex.bias",
                    }
                    or dst[name].shape[0] != src.shape[0] + 2
                ):
                    raise ValueError("unexpected V5 parameter")
                dst[name][:-2].copy_(src)
                dst[name][-2:].copy_(src[4:].mean(0))
            else:
                dst[name].copy_(src)
        self.load_state_dict(dst)

    def visual_stream(self, x):
        if x.shape[-1] != TOTAL:
            raise ValueError("missing channels")
        main = super().visual_stream(x[:, :, :FEATURES])
        f = self.ordered_face(x[:, :, FEATURES : FEATURES + DYN] * (self.arm != "A"))
        g = self.glr(x[:, :, -DENSE:] * (self.arm == "C"))
        return main + 0.55 * f + 0.55 * g

    @torch.inference_mode()
    def predict(self, items, words):
        if self.training:
            raise ValueError("evaluation requires eval()")
        x, n = collate(items, self.bias.device)
        ids, _, _ = self.generate(x, n)
        score = self.detect(self.encode(x, n)[0][1]).sigmoid().cpu().tolist()
        return [
            {"text": words.decode(seq), "prob": pr, "terminated": EOS in seq}
            for seq, pr in zip(ids, score, strict=True)
        ]


class Translator:
    def __init__(self, folder, device="cpu"):
        root = Path(folder)
        self.config = json.loads((root / "model.json").read_bytes())
        if self.config["version"] != 6:
            raise ValueError("not V6")
        for name in ("adapter.safetensors", "es.model"):
            if digest(root / name) != self.config["hashes"][name]:
                raise ValueError("adapter integrity")
        self.vocab = Vocabulary(root / "es.model")
        self.net = V6Translator(
            len(self.vocab), self.config["unit_ids"], self.config["arm"]
        )
        self.net.load_state_dict(load_file(str(root / "adapter.safetensors")))
        self.net.to(device).eval()

    def infer(self, x, raw=None, box=None):
        if self.net.arm == "C" and raw is None:
            raise ValueError("GNM required for C")
        return self.net.predict([assemble(x, raw, box)], self.vocab)[0]
