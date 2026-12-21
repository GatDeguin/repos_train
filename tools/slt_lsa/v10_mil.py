"""Weak clip supervision of recurrent visual patterns. No words at inference.

Inputs are compact TRAIN or camera geometry from visual.geometry, 16 Hz.
Output j summarizes samples [4*j, 4*j+4), with up to two adjacent bins on
either side and one preceding sample for the first difference. Invalid bins
are -inf. A local maximum proposes evidence, never a certified sign boundary.
"""

import torch
from torch import nn
from torch.nn import functional as F

# BODY subset, including both body wrists and higher precision hand wrists.
_BODY = (0, 3, 4, 7, 8, 9, 10, 11, 12, 17, 38)
# Each finger contributes its base, a joint and its tip. In visual.geometry
# only the wrist itself is body-relative. The 20 other points are offsets.
_FINGERS = (2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20)
# Mouth aperture and width, eyes, eyebrows, chin and head tilt in FACE order.
_FACE_A = (4, 11, 22, 39, 10, 28, 21, 7)
_FACE_B = (5, 29, 20, 38, 22, 39, 0, 25)
_POINTS = (
    *_BODY,
    *(j + k for j in (17, 38) for k in _FINGERS),
    *(59 + k for k in (*_FACE_A, *_FACE_B)),
)
_DIM = (len(_BODY) + 3 + 2 * len(_FINGERS) + len(_FACE_A)) * 2


def _lengths(n, b, t):
    if (
        n.shape != (b,)
        or n.dtype not in (torch.int32, torch.int64)
        or (n < 1).any()
        or (n > t).any()
    ):
        raise ValueError("expected valid sample counts")


class FeatureDropout(nn.Dropout):
    """Apply the same random feature mask to every bin in each clip."""

    def forward(self, x):
        if not self.training:
            return x
        return x * F.dropout(torch.ones_like(x[:, :1]), p=self.p)


class Context(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Linear(h * 3, h, bias=False),
            nn.LayerNorm(h),
            nn.GELU(),
            FeatureDropout(0.15),
        )

    def forward(self, h):
        # The outer loop zeros invalid bins before each temporal step.
        padded = F.pad(h, (0, 0, 1, 1))
        joined = torch.cat((padded[:, :-2], h, padded[:, 2:]), -1)
        return h + self.mix(joined)


class Detector(nn.Module):
    """Shared local encoder with log-mean-exp or global average pooling.

    prepare() is deterministic and can be cached (B, ceil(T/4), FEATURES).
    Both forward() and from_prepared() take lengths n in original 16 Hz samples.
    Regenerate the cache after every intervention on observations or time.
    """

    STRIDE = 4
    FEATURES = 5 * _DIM + 1

    def __init__(self, classes: int, variant: str = "mil"):
        super().__init__()
        if variant not in ("mil", "pool") or classes < 1:
            raise ValueError("expected a positive vocabulary and mil or pool")
        self.variant = variant
        h = 64
        self.start = nn.Sequential(
            FeatureDropout(0.10),
            nn.Linear(self.FEATURES - 1, h, bias=False),
            nn.LayerNorm(h),
            nn.GELU(),
        )
        self.temporal = nn.ModuleList([Context(h), Context(h)])
        self.finish = nn.Sequential(nn.LayerNorm(h), FeatureDropout(0.15))
        self.lex = nn.Linear(h, classes)
        nn.init.zeros_(self.lex.bias)

    @staticmethod
    def prepare(x, n):
        if x.ndim != 3 or x.shape[2] != 505 or not x.is_floating_point():
            raise ValueError("expected floating (batch, time, 505) observations")
        b, t, _ = x.shape
        _lengths(n, b, t)
        ids = torch.as_tensor(_POINTS, device=x.device)
        v = x[..., 404:].index_select(2, ids) > 0
        v = v & (torch.arange(t, device=x.device)[None, :, None] < n[:, None, None])
        p = x[..., :202].reshape(b, t, 101, 2).index_select(2, ids).float()
        p = p.masked_fill(~v[..., None], 0)
        body, hands, face = p.split((11, 30, 16), 2)
        vb, vh, vf = v.split((11, 30, 16), 2)
        # Additional relations to nose and opposite wrist. Arm positions are
        # already centered on the shoulders and scaled by shoulder distance.
        wrist = body[:, :, 9:11]
        both = vb[:, :, 9:11]
        rel = torch.cat([wrist - body[:, :, :1], wrist[:, :, 1:] - wrist[:, :, :1]], 2)
        vr = torch.cat([both & vb[:, :, :1], both[:, :, 1:] & both[:, :, :1]], 2)
        rel = rel * vr[..., None]
        hand = hands.reshape(b, t, 2, 15, 2)
        seen = vh.reshape(b, t, 2, 15)
        # RMS wrist-to-knuckle scale, invariant to common changes in image size.
        palm = hand[:, :, :, 3::3]
        denom = seen[:, :, :, 3::3].sum(-1).clamp_min(1)
        scale = (palm.square().sum((-1, -2)) / denom).clamp_min(0.04).sqrt()
        shape = (hand / scale[..., None, None]).clamp(-2.5, 2.5)
        valid_face = vf[:, :, :8] & vf[:, :, 8:]
        diff = (face[:, :, :8] - face[:, :, 8:]) * valid_face[..., None]
        # Face is already scaled by interocular span. Amplify small changes.
        expr = torch.cat(
            (diff[:, :, :1] * 6, diff[:, :, 1:2], diff[:, :, 2:6] * 4, diff[:, :, 6:]),
            2,
        )
        coords = torch.cat((body * 1.5, rel, shape.flatten(2, 3), expr), 2)
        valid = torch.cat((vb, vr, vh, valid_face), 2)
        # Recompute dynamics. Neither deleted data nor original-order velocities
        # should survive a masking, shuffling, reversal or still-frame control.
        motion = torch.zeros_like(coords)
        motion[:, 1:] = (coords[:, 1:] - coords[:, :-1]) * (
            valid[:, 1:] & valid[:, :-1]
        )[..., None]

        def bins(q):
            return F.pad(q.flatten(2), (0, 0, 0, (-t) % 4)).view(b, -1, 4, _DIM)

        pos, vel = bins(coords), bins(motion)
        energy = (vel.abs().mean((2, 3)) * 18).clamp_max(1)
        return torch.cat(
            (pos.flatten(2), vel.sum(2).clamp(-2, 2), energy[:, :, None]), 2
        )

    def from_prepared(self, z, n):
        if z.ndim != 3 or z.shape[-1] != self.FEATURES:
            raise ValueError("wrong feature layout")
        b, t, _ = z.shape
        _lengths(n, b, t * self.STRIDE)
        count = (n + 3) // 4
        keep = (torch.arange(t, device=n.device)[None, :] < count[:, None])[:, :, None]
        gate = z[:, :, -1:].masked_fill(~keep, 0)
        h = self.start(z[:, :, :-1].masked_fill(~keep, 0))
        for layer in self.temporal:
            h = layer(h * gate)
        local = self.lex(self.finish(h) * gate).masked_fill(~keep, -torch.inf)
        if self.variant == "pool":
            logits = local.masked_fill(~keep, 0).sum(1) / count[:, None]
        else:
            # Subtract log of the observed number of bins. Identical repeated
            # evidence alone should not increase the score of a longer clip.
            temp = 0.65
            logits = (
                torch.logsumexp(local / temp, dim=1) - count[:, None].float().log()
            ) * temp
        return logits, local

    def forward(self, x, n):
        return self.from_prepared(self.prepare(x, n), n)
