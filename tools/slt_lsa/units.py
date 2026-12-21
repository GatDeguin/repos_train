"""Fixed-rate visual units shared by the translation and localization paths."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import BOS, EOS, PAD, WIDTH

H = 128
D = 96
POSE = 202 + 118 * 2 + 80 + 40 + 44 + 101 + 84
FEATURES = POSE + 768


def bins(sequence):
    x = torch.as_tensor(sequence, dtype=torch.float32)
    if x.ndim != 2 or x.shape[1] != WIDTH or not len(x) or not bool(x.isfinite().all()):
        raise ValueError("invalid continuous sequence")
    p = x[:, :202].reshape(-1, 101, 2)
    mask = x[:, 404:505] > 0.5
    # The hand input already uses wrist-relative positions except at the wrist itself.
    tips = torch.stack((p[:, 18:38], p[:, 39:59]), dim=1)
    valid = torch.stack((mask[:, 18:38], mask[:, 39:59]), dim=1)
    length = tips.norm(dim=-1)
    scale = length.amax(-1, keepdim=True).clamp_min(0.12)
    shape = tips / scale[..., None] * valid[..., None]
    radius = length / scale * valid
    a = [17, 38] * 11
    b = [0, 0, 5, 6, 7, 8, 8, 7, 9, 10, 11, 12, 38, 17, 15, 16, 3, 4, 1, 2, 6, 5]
    rel = (p[:, a] - p[:, b]) * (mask[:, a] & mask[:, b])[..., None]
    motion = x[:, 202:320]
    z = torch.cat(
        [
            x[:, :202],
            motion,
            motion.abs(),
            shape.flatten(1),
            radius.flatten(1),
            rel.flatten(1),
            mask.float(),
            x[:, 320:404].abs(),
            x[:, 508:],
        ],
        -1,
    )
    # Four 16 Hz samples per bin. The last bin averages observed frames only.
    return F.avg_pool1d(
        z.T.unsqueeze(0), 4, stride=4, ceil_mode=True, count_include_pad=False
    )[0].T.contiguous()


def collate(items, device="cpu"):
    if not items or any(len(x) < 1 for x in items):
        raise ValueError("empty input")
    sizes = torch.tensor([len(x) for x in items], device=device)
    x = nn.utils.rnn.pad_sequence(items, batch_first=True).to(
        device=device, dtype=torch.float32
    )
    return x, sizes


def neighbor(z, sizes):
    # Replicate each sample's own first and last step, independent of batch padding.
    left = torch.cat((z[:, :1], z[:, :-1]), 1)
    ix = torch.minimum(
        torch.arange(1, z.shape[1] + 1, device=z.device)[None], sizes[:, None] - 1
    )
    right = z.gather(1, ix[..., None].expand_as(z))
    return torch.cat([left, z, right], -1)


def average(h, valid):
    return (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)


def pool(local, valid):
    return (
        torch.logsumexp(2 * local.masked_fill(~valid[..., None], -torch.inf), 1)
        - valid.sum(1, keepdim=True).log()
    ) / 2


class UnitTranslator(nn.Module):
    def __init__(self, vocab, unit_ids, enabled=True):
        super().__init__()
        if (
            not unit_ids
            or len(set(unit_ids)) != len(unit_ids)
            or min(unit_ids) < 4
            or max(unit_ids) >= vocab
        ):
            raise ValueError("invalid word mapping")
        self.enabled = enabled
        self.register_buffer("offset", torch.zeros(FEATURES))
        self.register_buffer("scale", torch.ones(FEATURES))
        self.register_buffer("unit_ids", torch.tensor(unit_ids))
        self.geometry = nn.Sequential(
            nn.Dropout(0.16), nn.Linear(POSE, H), nn.LayerNorm(H), nn.GELU()
        )
        self.rgb = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(768, H), nn.LayerNorm(H), nn.GELU()
        )
        self.windows = nn.Sequential(
            nn.Linear(3 * H, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(0.14)
        )
        self.project = nn.Sequential(nn.Linear(H, D), nn.LayerNorm(D))
        self.prototypes = nn.Parameter(torch.randn(len(unit_ids), D))
        self.bias = nn.Parameter(torch.full((len(unit_ids),), -3.0))
        self.mix = nn.Parameter(torch.tensor(-0.4))
        self.global_context = nn.Sequential(
            nn.Linear(H * 2, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(0.2)
        )
        self.lex = nn.Linear(H, vocab)
        self.embed = nn.Embedding(vocab, H, padding_idx=PAD)
        self.decoder = nn.GRU(H * 2, H, batch_first=True)
        self.query = nn.Linear(H, H)
        self.output = nn.Sequential(
            nn.Linear(H * 2, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Dropout(0.16),
            nn.Linear(H, vocab),
        )
        self.length = nn.Linear(H, 1)

    @torch.no_grad()
    def normalize(self, items):
        total = torch.zeros(FEATURES, dtype=torch.float64)
        square = total.clone()
        count = total.clone()
        for i in range(0, len(items), 128):
            sample = torch.cat(items[i : i + 128]).float()
            total += sample.sum(0)
            square += sample.square().sum(0)
            count[:POSE] += len(sample)
            count[POSE:] += sample[:, POSE:].ne(0).any(1).sum()
        count.clamp_min_(1)
        self.offset.copy_(total / count)
        self.scale.copy_(
            (square / count - (total / count).square())
            .clamp_min(0)
            .sqrt()
            .clamp_min(0.025)
        )

    def visual_stream(self, x):
        visible = x[:, :, POSE:].ne(0).any(-1, keepdim=True)
        if self.training:
            visible = visible & (torch.rand(len(x), 1, 1, device=x.device) > 0.25)
        z = ((x - self.offset) / self.scale).clamp(-4, 4)
        return self.geometry(z[:, :, :POSE]) + 0.45 * self.rgb(z[:, :, POSE:]) * visible

    def encode(self, x, sizes):
        valid = torch.arange(x.shape[1], device=x.device)[None] < sizes[:, None]
        h = self.visual_stream(x)
        h = h + self.windows(neighbor(h, sizes))
        if self.enabled or not self.training:
            vectors = F.normalize(self.project(h), dim=-1)
            raw = vectors @ F.normalize(self.prototypes, dim=-1).T * 14.0
            # Remove energy shared by every word at a step. No end-of-clip token.
            local = raw - raw.mean(-1, keepdim=True) + self.bias
            units = pool(local, valid)
        else:
            vectors = local = units = None
        ctx = self.global_context(
            torch.cat(
                [
                    average(h, valid),
                    h.masked_fill(~valid[..., None], -torch.inf).amax(1),
                ],
                -1,
            )
        )
        logits = self.lex(ctx)
        if self.enabled:
            logits = logits.index_add(
                1, self.unit_ids, (units - self.bias) * torch.sigmoid(self.mix)
            )
        return (h, ctx, logits, valid), local, units, vectors

    def step(self, words, memory, state, target=None):
        h, ctx, logits, valid = memory
        y = self.embed(words)
        if self.training:
            y = y * (torch.rand(*words.shape, 1, device=words.device) > 0.14)
        out, state = self.decoder(torch.cat([y, ctx[:, None].expand_as(y)], -1), state)
        energy = (self.query(out) @ h.transpose(1, 2)) / H**0.5
        weights = energy.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
        joined = torch.cat([out, weights @ h], -1)
        if target is not None:
            # Apply the large word projection only to nonpadding targets.
            i, j = target.nonzero(as_tuple=True)
            return self.output(joined[i, j]) + 0.7 * logits[i], state
        return self.output(joined) + 0.7 * logits[:, None], state

    @torch.inference_mode()
    def generate(self, x, sizes, limit=96):
        memory, _local, units, _ = self.encode(x, sizes)
        state = memory[1][None].contiguous()
        expected = self.length(memory[1]).squeeze(1).exp().clamp(1, limit)
        # Shared by raw sequences and a pre-encoded V9 memory tuple.
        batch, device = len(memory[0]), memory[0].device
        current = torch.full((batch, 1), BOS, dtype=torch.long, device=device)
        done = torch.zeros(batch, dtype=torch.bool, device=device)
        ids = []
        logs = []
        for i in range(limit):
            logits, state = self.step(current, memory, state)
            scores = logits[:, 0]
            if i >= 3:
                old = torch.stack(ids, 1)
                seen = (old[:, :-2] == old[:, -2:-1]) & (old[:, 1:-1] == old[:, -1:])
                scores.scatter_add_(1, old[:, 2:], -2 * seen.float())
            scores[:, EOS] += 9 * (i / expected - 1).clamp_min(0)
            scores[:, [PAD, BOS, 3]] = -torch.inf
            log, idx = scores.log_softmax(-1).max(-1)
            ids.append(idx.masked_fill(done, EOS))
            logs.append(log)
            current = ids[-1][:, None]
            done = done | (idx == EOS)
            if done.all():
                break
        return (
            torch.stack(ids, 1).tolist(),
            torch.stack(logs, 1).cpu().numpy(),
            units.cpu().numpy(),
        )
