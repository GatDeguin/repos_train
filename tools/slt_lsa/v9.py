"""Ordered sequence adaptation of V8. The decoder sees only visual tensors."""

import copy
import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .model import EOS, PAD
from .transfer import digest
from .units import H, UnitTranslator, collate, neighbor
from .v6 import SEEDS, assemble
from .v6 import Vocabulary as Legacy
from .v6_score import load
from .v8 import VideoTranslator

ARMS = ("K", "L", "C")
START = (
    "a9aea3abf332b5001b02e9e3e7ab42ee39b7cc776ed5dcd0e5538b52679c34db",
    "237dadf6502440001909c1a13c6caf2065bfb360b0201e331dc3be46b463ffe5",
    "8d649abed060a1c17f0837c2a22b35ccada47e2adc71703c64ff1e66651aae66",
)
BASE = 2502


def words(text):
    return re.findall(r"\w+|[¿?]", text.lower())


class Vocabulary(Legacy):
    def __init__(self, path, extra):
        super().__init__(path)
        if (
            len(self.table) != BASE
            or sorted(set(extra)) != extra
            or set(self.table).intersection(extra)
            or any(words(w) != [w] for w in extra)
        ):
            raise ValueError("invalid extension")
        self.special.update({w: i + BASE for i, w in enumerate(extra)})
        self.table.extend(extra)

    def __len__(self):
        return len(self.table)


def extension(base, rows):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("vocabulary must use training data only")
    return sorted({w for r in rows for w in words(r["text"])} - set(base.table))


class Pieces(Vocabulary):
    """Word ids unchanged for known words, byte-backed BPE for unknowns."""

    def __init__(self, path, model):
        import sentencepiece as sp

        super().__init__(path, [])
        self.pieces = sp.SentencePieceProcessor(model_proto=model)
        if self.pieces.unk_id() != 0:
            raise ValueError("unexpected piece model")
        self.table.extend(
            self.pieces.id_to_piece(i) for i in range(1, len(self.pieces))
        )

    def encode(self, text):
        ids = [1]
        for w in words(text):
            ix = super().encode(w)[1:-1]
            if ix == [3]:
                parts = self.pieces.encode(w)
                if 0 in parts:
                    raise ValueError("byte coverage failed")
                ids.extend(BASE + t - 1 for t in parts)
            else:
                ids.extend(ix)
        return [*ids, EOS]

    def decode(self, ids):
        pieces = []
        out = []
        for t in [*ids, EOS]:
            if t >= BASE:
                pieces.append(t - BASE + 1)
                continue
            if pieces:
                out.append(self.pieces.decode(pieces))
                pieces = []
            if t == EOS:
                break
            out.append(self.table[t])
        return " ".join(out).replace("¿ ", "¿").replace(" ?", "?").strip()


class Readout(nn.Module):
    """New temporal branch, with decoding initialized from V8."""

    step = UnitTranslator.step
    generate = UnitTranslator.generate

    def __init__(self, base, amount):
        super().__init__()
        self.extra = amount
        self.reduce = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, 96), nn.GELU())
        self.local = nn.Sequential(nn.Linear(3 * 96, H), nn.LayerNorm(H), nn.GELU())
        self.pool = nn.Sequential(
            nn.LayerNorm(4 * H),
            nn.Dropout(0.10),
            nn.Linear(4 * H, H),
            nn.LayerNorm(H),
            nn.GELU(),
        )
        self.change = nn.Linear(H, H)
        self.shift = nn.Linear(H, BASE + amount)
        self.frame = nn.Linear(H, H)
        for m in (self.change, self.frame, self.shift):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.embed = nn.Embedding(BASE + amount, H, padding_idx=PAD)
        self.decoder = copy.deepcopy(base.decoder)
        self.query = copy.deepcopy(base.query)
        self.output = copy.deepcopy(base.output)
        self.output[3] = nn.Dropout(0.08)
        self.output[4] = nn.Linear(H, BASE + amount)
        with torch.no_grad():
            self.embed.weight[:BASE].copy_(base.embed.weight)
            self.output[4].weight[:BASE].copy_(base.output[4].weight)
            self.output[4].bias[:BASE].copy_(base.output[4].bias)
            self.output[4].bias[BASE:].fill_(-1.0)
        self.requires_grad_(True)
        self.length = copy.deepcopy(base.length).requires_grad_(False)
        self.register_buffer("anchors", torch.linspace(0.125, 0.875, 4))

    def encode(self, memory, sizes):
        h, ctx, lex, valid = memory
        t = torch.arange(h.size(1), device=h.device)
        pos = (t[None] + 0.5) / sizes[:, None]
        affinity = -28 * (pos[:, :, None] - self.anchors).square()
        att = affinity.masked_fill(~valid[:, :, None], -torch.inf).softmax(1)
        z = self.local(neighbor(self.reduce(h), sizes))
        ordered = self.pool((att.transpose(1, 2) @ z).flatten(1))
        h = h + self.frame(z)
        ctx = ctx + self.change(ordered)
        lex = F.pad(lex, (0, self.extra)) + self.shift(ordered)
        # The legacy generate API returns diagnostic units alongside token ids.
        return (h, ctx, lex, valid), None, ordered, None

    @torch.inference_mode()
    def predict(self, memory, sizes, vocab):
        if self.training:
            raise ValueError("eval mode required")
        ids, _, _ = self.generate(memory, sizes)
        return [{"text": vocab.decode(seq), "terminated": EOS in seq} for seq in ids]


class Pipeline(nn.Module):
    def __init__(self, base, head):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.head = head

    @torch.inference_mode()
    def predict(self, items, vocab):
        x, n = collate(items, self.base.bias.device)
        return self.head.predict(self.base.encode(x, n)[0], n, vocab)


class Translator:
    def __init__(self, path, device="cpu"):
        root = Path(path)
        cfg = load(root / "model.json")
        if (
            cfg["version"] != 9
            or cfg["arm"] not in (*ARMS, "D")
            or cfg["source"] != START[SEEDS.index(cfg["seed"])]
        ):
            raise ValueError("invalid checkpoint")
        for f in ("adapter.safetensors", "es.model"):
            if digest(root / f) != cfg["hashes"][f]:
                raise ValueError("integrity failure")
        if (cfg["arm"] in ("K", "D")) != (len(cfg["extra"]) == 0):
            raise ValueError("extension mismatch")
        self.config = cfg
        if cfg["arm"] == "D":
            if digest(root / "pieces.model") != cfg["hashes"]["pieces.model"]:
                raise ValueError("changed BPE")
            self.vocab = Pieces(root / "es.model", (root / "pieces.model").read_bytes())
        else:
            self.vocab = Vocabulary(root / "es.model", cfg["extra"])
        base = VideoTranslator(BASE, cfg["unit_ids"], cfg["active"], cfg["width"], "V")
        self.net = Pipeline(base, Readout(base, len(self.vocab) - BASE))
        self.net.load_state_dict(load_file(str(root / "adapter.safetensors")))
        self.net.to(device).eval()

    def infer(self, x):
        return self.net.predict([assemble(x)], self.vocab)[0]
