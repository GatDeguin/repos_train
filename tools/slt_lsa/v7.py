"""Learned temporal adapters for the frozen V6-B. No reference text in inference."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .model import EOS
from .transfer import digest
from .units import FEATURES, H, collate, neighbor
from .v6 import DYN, SEEDS, V6Translator, Vocabulary, assemble

ARMS = ("0", "N", "Q", "D", "T")
R = 48
START = (
    "d8fbe33d597aae05ee1e2ace5d7ed7a361846ddcfc517867e80b5383f6a0a2dc",
    "694ef7a939195d47b90b72bfb21f12286bfa131d17a7aa5453c3a0af1d65224a",
    "029be321837b55374b01cc036d2af0d350361feef8975fa3e11dee36199622bb",
)
BASE = (
    "7df1a090ed2af08bf41a1127d32003859a4adf4211d3b67c8b20371faade1e55",
    "980d0acc657d06565ea5127151c689b3ef41859767610bfc47fb955ad0e5fa7c",
    "b362e90d01523cd258288c2dde51a5a4e8e604a9a2a92047aa3d876795eebe0c",
)


def block(n):
    return nn.Sequential(nn.Linear(n, R), nn.LayerNorm(R), nn.GELU())


class TemporalRoles(nn.Module):
    """Two latent temporal evidence distributions, both conditioned on the same video."""

    def __init__(self, lemmas, kinds):
        super().__init__()
        self.face = block(DYN)
        self.head = block(14 * 2)
        self.body = block(20 * 2)
        self.hands = block(84 * 2)
        self.source = block(H)
        self.cross = block(7 * R)
        self.context = block(3 * R)
        self.n_att = nn.Linear(R, 1)
        self.q_att = nn.Linear(R, 1)
        self.scope = nn.Linear(R, lemmas)
        self.interrogative = nn.Linear(R, kinds)
        self.topic = nn.Linear(R, lemmas)
        self.polarity = nn.Linear(R, 1)
        self.form = nn.Linear(R, 1)
        self.dropout = nn.Dropout(0.16)
        self.shift = nn.Linear(2 * R, H)
        self.detail = nn.Linear(R, H)
        for layer in (self.shift, self.detail):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, base, geometry, sizes):
        h, ctx, lex, valid = base
        # Geometry contains the first 118 position and first 118 velocity
        # coordinates, then the four directed facial samples for each 250 ms.
        pos, mov, face = geometry.split([118, 118, DYN], -1)

        def region(a, b):
            return torch.cat((pos[:, :, a:b], mov[:, :, a:b]), -1)

        f = self.face(face)
        g = self.head(region(0, 14))
        b = self.body(region(14, 34))
        m = self.hands(region(34, 118))
        joint = self.cross(torch.cat([self.source(h), f, g, b, m, f * m, g * b], -1))
        z = joint + self.context(neighbor(joint, sizes))

        def attend(layer):
            a = layer(z).squeeze(-1).masked_fill(~valid, -torch.inf).softmax(-1)
            return (a[:, :, None] * z).sum(1), a

        n, an = attend(self.n_att)
        q, aq = attend(self.q_att)
        delta = self.shift(self.dropout(torch.cat([n, q], -1)))
        # Preserve the initial decoder exactly. Padded frames never enter pooling.
        dh = self.detail(self.dropout(z)) * valid[:, :, None]
        aux = {
            "presence": torch.cat([self.polarity(n), self.form(q)], -1),
            "scope": self.scope(n),
            "kind": self.interrogative(q),
            "topic": self.topic(q),
            "attention": torch.stack([an, aq], 1),
        }
        return (h + dh, ctx + delta, lex, valid), aux


class V7Translator(V6Translator):
    def __init__(self, vocab, ids, arm, lemmas, kinds):
        if arm not in ARMS or min(lemmas, kinds) < 1:
            raise ValueError("invalid V7 configuration")
        super().__init__(vocab, ids, "B")
        self.requires_grad_(False)
        self.variant = arm
        self.roles = TemporalRoles(lemmas, kinds)
        self.eval()

    @torch.no_grad()
    def frozen(self, x, sizes):
        base, _, units, _ = super().encode(x, sizes)
        normalized = ((x[:, :, :FEATURES] - self.offset) / self.scale).clamp(-4, 4)
        geom = torch.cat(
            [
                normalized[:, :, :118],
                normalized[:, :, 202:320],
                x[:, :, FEATURES : FEATURES + DYN],
            ],
            -1,
        )
        return base, geom, units

    def adapt(self, base, geom, sizes):
        (h, ctx, lex, valid), aux = self.roles(base, geom, sizes)
        # Preserve local unit contributions while re-reading the contextual logits.
        return (
            h,
            ctx,
            lex + nn.functional.linear(ctx - base[1], self.lex.weight),
            valid,
        ), aux

    def encode(self, x, sizes):
        base, geom, units = self.frozen(x, sizes)
        memory, aux = self.adapt(base, geom, sizes)
        return memory, aux, units, None

    @torch.inference_mode()
    def predict(self, items, words):
        if self.training or self.roles.training:
            raise ValueError("evaluation requires eval()")
        x, n = collate(items, self.bias.device)
        ids, _, _ = self.generate(x, n)
        return [{"text": words.decode(seq), "terminated": EOS in seq} for seq in ids]


class Translator:
    def __init__(self, folder, device="cpu"):
        root = Path(folder)
        cfg = json.loads((root / "model.json").read_bytes())
        self.config = cfg
        if cfg["version"] != 7 or cfg["source"] != START[SEEDS.index(cfg["seed"])]:
            raise ValueError("V7 model required")
        for name in ("adapter.safetensors", "es.model"):
            if digest(root / name) != cfg["hashes"][name]:
                raise ValueError("V7 integrity")
        self.vocab = Vocabulary(root / "es.model")
        self.net = V7Translator(
            len(self.vocab), cfg["unit_ids"], cfg["arm"], cfg["lemmas"], cfg["kinds"]
        )
        self.net.load_state_dict(load_file(str(root / "adapter.safetensors")))
        self.net.to(device).eval()

    def infer(self, x):
        return self.net.predict([assemble(x)], self.vocab)[0]
