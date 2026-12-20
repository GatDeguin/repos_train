"""V8 translator. Video only at inference. No tag assignment or phrase lookup."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .model import EOS
from .transfer import digest
from .units import H, average, collate, pool
from .v6 import SEEDS, V6Translator, Vocabulary, assemble
from .v7 import START
from .v8_ssl import CODES, WIDTH, Motion, visual

ARMS = ("Z", "V")
CUTS = ("no_ssl", "no_units", "no_roles", "no_alignment", "no_gate")
LATENT = 64


def project(n):
    return nn.Sequential(nn.Linear(n, LATENT), nn.LayerNorm(LATENT), nn.GELU())


class Evidence(nn.Module):
    def __init__(self, vocab, active, width, arm):
        super().__init__()
        if (
            arm not in ARMS
            or not active
            or len(set(active)) != len(active)
            or min(active) < 4
            or max(active) >= vocab
            or len(width) != 8
        ):
            raise ValueError("invalid V8 configuration")
        self.arm = arm
        self.register_buffer("active", torch.tensor(active))
        self.common = project(H)
        self.context = project(H)
        self.motion = project(WIDTH)
        self.units = nn.Linear(CODES, LATENT, bias=False)
        self.temporal = project(LATENT)
        self.attention = nn.Linear(LATENT, len(width))
        self.heads = nn.ModuleList([nn.Linear(LATENT, n) for n in width])
        self.composition = project((len(width) + 3) * LATENT)
        self.align = nn.Linear(LATENT, len(active))
        self.support = nn.Linear(LATENT, len(active))
        self.summary = project(LATENT * 3)
        self.shift = nn.Linear(LATENT, vocab)
        self.drop = nn.Dropout(0.20)
        nn.init.normal_(self.units.weight, std=0.5)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)

    def forward(self, h, ctx, valid, motion, codes, cut=None):
        if cut is not None and cut not in CUTS:
            raise ValueError("unknown cut")
        full = self.arm == "V"
        base = self.common(h)
        z = base
        if full and cut != "no_ssl":
            z = z + 0.65 * self.motion(motion)
            if cut != "no_units":
                z = z + 0.65 * self.units(codes)
        z = z + self.temporal(self.drop(z))
        energy = self.attention(z).masked_fill(~valid[:, :, None], -torch.inf)
        weights = energy.softmax(1)
        roles = weights.transpose(1, 2) @ z
        # Subject-action, action-object and quantity-referent interactions.
        relations = torch.cat(
            (
                roles.flatten(1),
                roles[:, 0] * roles[:, 1],
                roles[:, 1] * roles[:, 2],
                roles[:, 3] * roles[:, 4],
            ),
            1,
        )
        composition = (
            self.composition(relations)
            if full and cut != "no_roles"
            else torch.zeros_like(roles[:, 0])
        )
        shared = self.summary(
            torch.cat([self.context(ctx), average(z, valid), composition], 1)
        )
        local = self.align(z)
        aligned = pool(local, valid)
        global_logits = self.support(self.drop(shared))
        evidence = (
            global_logits + 0.85 * aligned
            if full and cut != "no_alignment"
            else global_logits
        )
        delta = self.shift(self.drop(shared))
        # Class-balanced presence learning sets zero at the training prior.
        # Negative support additionally suppresses unsupported lexical candidates.
        if full and cut != "no_gate":
            change = 0.52 * evidence - 0.33 * F.relu(-evidence)
            delta = delta.index_add(1, self.active, change.clamp(-4, 3))
        scores = [layer(roles[:, i]) for i, layer in enumerate(self.heads)]
        return delta, {
            "roles": scores,
            "local": local,
            "alignment": aligned,
            "evidence": evidence,
            "weights": weights,
        }


class VideoTranslator(V6Translator):
    def __init__(self, vocab, unit_ids, active, width, variant):
        super().__init__(vocab, unit_ids, "B")
        self.requires_grad_(False)
        self.motion = Motion().requires_grad_(False)
        self.adapter = Evidence(vocab, active, width, variant)
        self.cut = None
        self.eval()

    def encode(self, x, sizes):
        memory, _, units, vectors = super().encode(x, sizes)
        h, ctx, lex, valid = memory
        movement, codes = self.motion.encode(visual(x), sizes)
        delta, info = self.adapter(h, ctx, valid, movement, codes, self.cut)
        return (h, ctx, lex + delta / 0.7, valid), info, units, vectors

    @torch.inference_mode()
    def predict(self, items, words):
        if self.training or self.adapter.training:
            raise ValueError("eval mode required")
        ids, _, _ = self.generate(*collate(items, self.bias.device))
        return [{"text": words.decode(seq), "terminated": EOS in seq} for seq in ids]


class Translator:
    def __init__(self, path, device="cpu"):
        root = Path(path)
        cfg = json.loads((root / "model.json").read_bytes())
        if cfg["version"] != 8 or cfg["source"] != START[SEEDS.index(cfg["seed"])]:
            raise ValueError("unexpected V8 backbone")
        if any(
            digest(root / name) != cfg["hashes"][name]
            for name in ("adapter.safetensors", "es.model")
        ):
            raise ValueError("checkpoint integrity")
        self.config = cfg
        self.vocab = Vocabulary(root / "es.model")
        self.net = VideoTranslator(
            len(self.vocab), cfg["unit_ids"], cfg["active"], cfg["width"], cfg["arm"]
        )
        self.net.load_state_dict(load_file(str(root / "adapter.safetensors")))
        self.net.to(device).eval()

    def infer(self, x):
        return self.net.predict([assemble(x)], self.vocab)[0]
