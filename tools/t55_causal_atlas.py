"""Research-only causal atlas; T54 feature dimension 873, no pretrained weights.
No full-clip duration, no learned word-to-sign lookup. Padding is not a frame.
"""
import torch
from torch import nn
import torch.nn.functional as F


class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.history = 2*dilation
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, cache):
        joined = torch.cat((cache, x), dim=1)
        y = self.conv(joined.transpose(1, 2)).transpose(1, 2)
        return self.norm(x + F.gelu(y)), joined[:, -self.history:]


class Atlas(nn.Module):
    def __init__(self, features=873, width=96, units=64, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.width, self.units, self.features = width, units, features
        self.input = nn.Linear(features, width)
        self.blocks = nn.ModuleList(CausalBlock(width, d) for d in dilations)
        self.context = nn.GRU(width, width, batch_first=True)
        self.unit = nn.Linear(width, units)
        self.codebook = nn.Parameter(torch.randn(units, width)/width**.5)
        self.event = nn.Linear(width, 1)

    def initial(self, x):
        b = x.shape[0]
        return ([x.new_zeros(b, block.history, self.width) for block in self.blocks],
                x.new_zeros(1, b, self.width), x.new_zeros(b, self.units),
                x.new_zeros(b, 1), x.new_zeros(b, self.width))

    def forward(self, x, valid, state=None):
        """Chunk or entire prefix. valid is a right-padding mask, NOT landmark visibility.
        For live streams use one valid sample per step. Padded tails do not advance state.
        Batch members may have different valid lengths; cache/GRU freeze after last sample.
        """
        if x.ndim != 3 or x.shape[-1] != self.features or valid.shape != x.shape[:2] or valid.dtype != torch.bool:
            raise ValueError('invalid layout')
        if x.shape[1] == 0 or (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError('empty chunk or non-right-padding mask')
        if not torch.isfinite(x[valid]).all():
            raise ValueError('nonfinite observed input')
        cache, h, mass, count, evidence = self.initial(x) if state is None else state
        n = valid.sum(1)
        x = torch.where(valid[..., None], x, 0.)
        y = self.input(x)
        new_cache = []
        for block, c in zip(self.blocks, cache):
            # Select the actual last history window of each member, not the padded tail.
            joined = torch.cat((c, y), 1)
            ix = n[:, None] + torch.arange(block.history, device=x.device)[None, :]
            new_cache.append(joined.gather(1, ix[..., None].expand(-1, -1, self.width)))
            y, _ = block(y, c)
        y, _ = self.context(y, h)
        last = y.gather(1, (n-1).clamp_min(0)[:, None, None].expand(-1, 1, self.width))
        new_h = torch.where((n>0)[None,:,None], last.transpose(0,1), h)
        p = self.unit(y).softmax(-1)
        p = torch.where(valid[...,None], p, 0.)
        event = torch.where(valid, self.event(y).squeeze(-1), 0.)
        # Prefix-level unit histogram and context-weighted evidence; bounded state.
        mass = mass + p.sum(1)
        count = count + n[:,None]
        evidence = evidence + torch.where(valid[...,None], y + p @ self.codebook, 0.).sum(1)
        pooled = torch.cat((mass, evidence), -1)/count.clamp_min(1)
        return {'units':p, 'event_logits':event, 'pooled':pooled,
                'context':torch.where(valid[...,None], y, 0.)}, (new_cache,new_h,mass,count,evidence)


def reciprocal_loss(scores, pairs, margin=.1):
    """Scores[i,j] is compatibility of visual i and text j; pairs pre-certified
    cross-record and semantically distinct. No automatic word/gesture identification.
    Hinge requires both row and column preferences; additive source/text biases alone
    cannot satisfy both row/column swaps with positive margin.
    """
    if scores.ndim!=2 or scores.shape[0]!=scores.shape[1] or pairs.ndim!=2 or pairs.shape[1]!=2 or pairs.numel()==0:
        raise ValueError('invalid score or pair shape')
    a,b=pairs.T
    if (a==b).any() or (pairs<0).any() or (pairs>=scores.shape[0]).any() or margin<=0:
        raise ValueError('invalid pair or margin')
    aa,ab,ba,bb=scores[a,a],scores[a,b],scores[b,a],scores[b,b]
    gaps=torch.stack((aa-ab, bb-ba, aa-ba, bb-ab), -1)
    return F.relu(margin-gaps).mean(), gaps
