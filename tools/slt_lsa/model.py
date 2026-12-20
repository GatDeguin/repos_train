"""Trainable fusion, sequence translator and auxiliary visual word prediction."""

import json
import math
from pathlib import Path

import numpy as np
import sentencepiece as sp
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .transfer import digest

PAD, BOS, EOS = 0, 1, 2
D = 96
P = 202
WIDTH = 2 * P + 104 + 768


def position(x):
    t = torch.arange(x.size(1), device=x.device)[:, None]
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, D, 2, device=x.device) / D)
    return x + torch.cat([(t * freq).sin(), (t * freq).cos()], -1)


def compact(x):
    # Uniform downsampling for long clips. Keep all observed time intervals.
    x = torch.as_tensor(x, dtype=torch.float32)
    if x.ndim != 2 or x.size(1) != WIDTH or len(x) < 1 or not torch.isfinite(x).all():
        raise ValueError("invalid visual sequence")
    return F.adaptive_avg_pool1d(x.T[None], min(112, (len(x) + 1) // 2))[
        0
    ].T.contiguous()


def pad(seqs, device):
    lengths = torch.tensor([len(x) for x in seqs], device=device)
    seq = nn.utils.rnn.pad_sequence(seqs, batch_first=True).to(device)
    mask = torch.arange(seq.size(1), device=device)[None, :] >= lengths[:, None]
    return seq, mask


class SLT(nn.Module):
    def __init__(self, vocab, keywords, arm="fusion"):
        super().__init__()
        if arm not in ("fusion", "pose", "mask"):
            raise ValueError(arm)
        self.arm = arm

        def stream(n):
            return nn.Sequential(
                nn.Linear(n, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(0.18)
            )

        self.posture = stream(P)
        self.motion = stream(P)
        self.support = stream(104)
        self.pretrained = stream(768)
        self.local = nn.Sequential(
            nn.Conv1d(D, D, 5, padding=2), nn.GELU(), nn.Conv1d(D, D, 3, padding=1)
        )
        self.norm = nn.LayerNorm(D)
        self.context = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(D, 4, 3 * D, 0.13, "gelu", batch_first=True),
            2,
            enable_nested_tensor=False,
        )
        self.lexical = nn.Linear(D, keywords)
        self.embedding = nn.Embedding(vocab, D, padding_idx=PAD)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(D, 4, 3 * D, 0.15, "gelu", batch_first=True), 2
        )
        self.out = nn.Linear(D, vocab)
        self.condition = nn.Linear(D, D)

    def encode(self, x, mask):
        raw, vel, seen, transfer = torch.split(x, [P, P, 104, 768], dim=-1)
        h = self.support(seen) * 0.33
        if self.arm != "mask":
            h = h + self.posture(raw) + self.motion(vel)
            if self.arm == "fusion":
                z = self.pretrained(transfer) * seen[:, :, -3:].amax(-1, keepdim=True)
                if self.training:
                    z = z * (torch.rand(len(z), 1, 1, device=z.device) > 0.12)
                h = h + z
        h = h.masked_fill(mask.unsqueeze(-1), 0)
        # The first convolution produces nonzero boundaries even on padded steps.
        # Suppress them before the second one, as for single-clip inference.
        edge = self.local[1](self.local[0](h.transpose(1, 2)))
        edge = edge.masked_fill(mask[:, None, :], 0)
        h = self.norm(h + self.local[2](edge).transpose(1, 2))
        memory = self.context(position(h), src_key_padding_mask=mask)
        mean = memory.masked_fill(mask.unsqueeze(-1), 0).sum(1) / (~mask).sum(
            1, keepdim=True
        )
        return memory, mean

    def decode(self, y, mem, mean, mask):
        q = position(self.embedding(y) + self.condition(mean)[:, None])
        causal = torch.triu(
            torch.ones(y.size(1), y.size(1), device=y.device, dtype=torch.bool), 1
        )
        return self.out(
            self.decoder(q, mem, tgt_mask=causal, memory_key_padding_mask=mask)
        )

    def forward(self, x, mask, y):
        mem, mean = self.encode(x, mask)
        return self.decode(y, mem, mean, mask), self.lexical(mean)

    @torch.inference_mode()
    def generate(self, x, mask, max_tokens=96):
        mem, mean = self.encode(x, mask)
        hyp = torch.full((len(x), 1), BOS, device=x.device, dtype=torch.long)
        done = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        log = []
        for _ in range(max_tokens):
            pred = self.decode(hyp, mem, mean, mask)[:, -1]
            pred[:, [PAD, BOS, 3]] = -torch.inf
            scores, tok = pred.log_softmax(-1).max(1)
            tok = tok.masked_fill(done, EOS)
            hyp = torch.cat([hyp, tok[:, None]], 1)
            log.append(scores)
            done = done | (tok == EOS)
            if done.all():
                break
        return (
            hyp[:, 1:].tolist(),
            torch.stack(log, 1).cpu().numpy(),
            self.lexical(mean).cpu().numpy(),
        )


class Predictor:
    def __init__(self, folder, device="cpu"):
        self.device = device
        folder = Path(folder)
        self.info = json.loads((folder / "model.json").read_text())
        for name, h in self.info["hashes"].items():
            if digest(folder / name) != h:
                raise ValueError("model digest")
        self.sp = sp.SentencePieceProcessor(model_file=str(folder / "es.model"))
        version = self.info.get("version", 1)
        self.trajectory = version in (2, 3, 4)
        self.units = version == 5
        if self.units:
            from .units import UnitTranslator

            if (
                self.info["rate"] != 4
                or [self.sp.decode([i]) for i in self.info["unit_ids"]]
                != self.info["words"]
            ):
                raise ValueError("unit vocabulary mismatch")
            self.net = UnitTranslator(
                len(self.sp), self.info["unit_ids"], self.info["enabled"]
            ).to(device)
        elif version == 4:
            from .temporal import STEPS, TimedTranslator

            if self.info["steps"] != STEPS:
                raise ValueError("wrong temporal resolution")
            self.net = TimedTranslator(len(self.sp), len(self.info["words"])).to(device)
        elif version == 3:
            from .grounded import STEPS, Grounded

            if self.info["steps"] != STEPS:
                raise ValueError("wrong temporal resolution")
            self.net = Grounded(len(self.sp), len(self.info["words"])).to(device)
        elif self.trajectory:
            from .trajectory import Trajectory

            self.net = Trajectory(len(self.sp), self.info["arm"]).to(device)
        else:
            self.net = SLT(len(self.sp), len(self.info["words"]), self.info["arm"]).to(
                device
            )
        self.net.load_state_dict(load_file(str(folder / "adapter.safetensors")))
        self.net.eval()

    def infer(self, visual):
        # The public prediction interface receives only numeric arrays.
        if self.units:
            from .units import bins, collate

            ids, logs, aux = self.net.generate(
                *collate([bins(x).half() for x in visual], self.device)
            )
        elif self.trajectory:
            from .trajectory import summarize

            xx = torch.stack(
                [summarize(x, self.info.get("steps", 20)) for x in visual]
            ).to(self.device)
            ids, logs, aux = self.net.generate(xx)
        else:
            xx, mask = pad([compact(x) for x in visual], self.device)
            ids, logs, aux = self.net.generate(xx, mask)
        out = []
        for seq, log, word_logits in zip(ids, logs, aux):
            n = seq.index(EOS) if EOS in seq else len(seq)
            out.append(
                {
                    "text": self.sp.decode(seq[:n]).strip(),
                    "ending": EOS in seq,
                    "mean_logp": float(np.mean(log[: n + 1])),
                    "aux_logits": word_logits.tolist(),
                }
            )
        return out
