"""T41 variable-length version of the T34 continuous Atlas.

The learned parameter names and dimensions match T34. ``valid`` describes
real timesteps, not landmark visibility; landmark masks remain in ``features``.
Padding is excluded from every temporal reduction and remasked between layers.
This module contains no data acquisition, targets, or linguistic rules.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

K = 104
D = 80
H = 4
R = 24
FEATURE_DIM = 12 * K + 1


def _masked_group_norm(x: torch.Tensor, valid: torch.Tensor,
                       norm: nn.GroupNorm) -> torch.Tensor:
    """GroupNorm over channels within each group and valid timesteps only.

Keep the original ``nn.GroupNorm`` modules so T34 state dictionaries load
strictly. The variance uses the population convention, as GroupNorm does.
``torch.where`` removes arbitrary padding values before any reduction.
"""
    batch, channels, steps = x.shape
    groups = norm.num_groups
    grouped = x.reshape(batch, groups, channels // groups, steps)
    keep = valid[:, None, None, :]
    clean = torch.where(keep, grouped, torch.zeros_like(grouped))
    count = (valid.sum(1).to(x.dtype) * (channels // groups))[:, None, None, None]
    mean = clean.sum((2, 3), keepdim=True) / count
    centered = torch.where(keep, clean - mean, torch.zeros_like(clean))
    variance = centered.square().sum((2, 3), keepdim=True) / count
    normalized = (centered * torch.rsqrt(variance + norm.eps)).reshape_as(x)
    if norm.affine:
        normalized = normalized * norm.weight[None, :, None] + norm.bias[None, :, None]
    return torch.where(valid[:, None, :], normalized, torch.zeros_like(normalized))


class Atlas(nn.Module):
    """T34 continuous Atlas with a mask for variable-length temporal support.

    Args:
        nw: Fixed vocabulary size.
        prior: Fixed vocabulary log-odds, shape ``[nw]``.

    ``forward(features, valid)`` returns evidence ``[B, nw]`` and local logits
    ``[B, L, nw]``. Local logits at invalid steps are exactly zero. Valid steps
    must have finite features. Each clip must contain at least one valid step.
    """

    def __init__(self, nw: int, prior: torch.Tensor):
        super().__init__()
        if nw < 1 or prior.ndim != 1 or prior.shape[0] != nw:
            raise ValueError("prior must have shape [nw], with nw positive")
        self.mode = "continuous"
        self.input = nn.Linear(FEATURE_DIM, D)
        self.conv = nn.ModuleList([
            nn.Conv1d(D, D, 5, padding=2),
            nn.Conv1d(D, D, 5, padding=4, dilation=2),
        ])
        self.norm = nn.ModuleList([nn.GroupNorm(8, D) for _ in range(2)])
        self.factor = nn.Linear(D, H * R)
        self.factor_norm = nn.LayerNorm(R)
        self.compose = nn.Conv1d(H * R, H * R, 3, padding=1, groups=H)
        self.mix = nn.Linear(H * R, H * R)
        self.mix_norm = nn.LayerNorm(H * R)
        self.queries = nn.Parameter(torch.randn(H, R) * .15)
        self.local = nn.Linear(H * R, nw)
        self.global_head = nn.Sequential(
            nn.Linear(3 * H * R, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(.12),
            nn.Linear(160, nw),
        )
        self.register_buffer("prior", prior.detach().clone())

    def forward(self, features: torch.Tensor, valid: torch.Tensor):
        if features.ndim != 3 or features.shape[-1] != FEATURE_DIM:
            raise ValueError(f"features must have shape [B, L, {FEATURE_DIM}]")
        if valid.dtype != torch.bool or valid.ndim != 2 or valid.shape != features.shape[:2]:
            raise ValueError("valid must be a boolean mask of shape [B, L]")
        if features.device != valid.device:
            raise ValueError("features and valid must be on the same device")
        if features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError("empty batches or temporal axes are not supported")
        if not features.is_floating_point():
            raise ValueError("features must be floating point")
        lengths = valid.sum(1)
        if bool((lengths == 0).any()):
            raise ValueError("each clip must contain at least one valid timestep")

        keep = valid[..., None]
        clean = torch.where(keep, features, torch.zeros_like(features))
        if not bool(torch.isfinite(clean).all()):
            raise ValueError("features at valid timesteps must be finite")
        steps = features.shape[1]
        batch = features.shape[0]

        h = F.gelu(self.input(clean)).transpose(1, 2)
        h = torch.where(valid[:, None, :], h, torch.zeros_like(h))
        for conv, norm in zip(self.conv, self.norm):
            q = conv(h)
            q = _masked_group_norm(q, valid, norm)
            h = h + F.gelu(q)
            h = torch.where(valid[:, None, :], h, torch.zeros_like(h))

        factors = self.factor(h.transpose(1, 2)).reshape(batch, steps, H, R)
        u = self.factor_norm(factors).flatten(2)
        u = torch.where(keep, u, torch.zeros_like(u))
        composed = self.compose(u.transpose(1, 2)).transpose(1, 2)
        composed = torch.where(keep, composed, torch.zeros_like(composed))
        mixed = F.gelu(self.mix(composed))
        mixed = torch.where(keep, mixed, torch.zeros_like(mixed))
        u = self.mix_norm(u + mixed)
        u = torch.where(keep, u, torch.zeros_like(u))

        factors = u.reshape(batch, steps, H, R)
        scores = (F.normalize(factors, dim=-1)
                  * F.normalize(self.queries, dim=-1)[None, None]).sum(-1)
        attention = scores.masked_fill(~keep, -torch.inf).softmax(1)
        slots = (factors * attention[..., None]).sum(1).flatten(1)

        local = self.local(u)
        local = torch.where(keep, local, torch.zeros_like(local))
        length_float = lengths.to(u.dtype)
        mil = (torch.logsumexp(local.masked_fill(~keep, -torch.inf), dim=1)
               - length_float.log()[:, None])
        mean = u.sum(1) / length_float[:, None]
        maximum = u.masked_fill(~keep, -torch.inf).amax(1)
        evidence = .55 * mil + .45 * self.global_head(torch.cat([mean, maximum, slots], -1))
        return evidence, local
