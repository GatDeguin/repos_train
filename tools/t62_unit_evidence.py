"""T62 research-only readouts and pair objective; no fixed language prior."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from t55_causal_atlas import Atlas
from t61_unit_readout import UnitReadout

K, FD, WIDTH, UNITS = 104, 873, 48, 64
ARMS = ('context', 'units', 'hist', 'units_raw', 'nuisance')


def support_masks(x, valid):
    """Conservative manual visibility; not physical identity certification."""
    vis = x[..., 2*K:3*K] > .5
    dv = x[..., 5*K:6*K] > .5
    def hand(m):
        return (m[...,33] & (m[...,33:54].sum(-1)>=5)) | (m[...,54] & (m[...,54:75].sum(-1)>=5))
    obs = valid & hand(vis)
    link = obs & hand(dv) & (x[..., -1] > .5)
    return obs, link


class Evidence(nn.Module):
    def __init__(self, vocab, arm):
        super().__init__()
        if arm not in ARMS: raise ValueError('arm')
        self.arm = arm
        self.atlas = Atlas(FD, WIDTH, UNITS)
        self.readout = UnitReadout(UNITS)
        gen = torch.Generator().manual_seed(620001)
        self.register_buffer('sketch', torch.randn(UNITS*UNITS, WIDTH, generator=gen)/math.sqrt(WIDTH))
        self.head = nn.Linear(UNITS+WIDTH, vocab, bias=False)

    def forward(self, x, valid, force='normal'):
        if force not in ('normal', 'uniform', 'hard'): raise ValueError('force')
        obs, link = support_masks(x, valid)
        o, _ = self.atlas(x, valid)
        p = o['units']
        if force == 'uniform': p = torch.full_like(p, 1/UNITS)
        elif force == 'hard': p = F.one_hot(p.argmax(-1), UNITS).to(p.dtype)
        r, _ = self.readout(p, valid, obs, link)
        hist = r['hist'] - r['has_observation'][:, None]/UNITS
        if self.arm == 'context':
            ctx = o['context'] + p @ self.atlas.codebook
            ext = (ctx*obs[...,None]).sum(1)/obs.sum(1,keepdim=True).clamp_min(1)
        elif self.arm == 'hist':
            ext = torch.zeros_like(hist[:, :WIDTH])
        else:
            c = r['directed'].flatten(1) - r['has_transition'][:,None]/(UNITS*UNITS)
            ext = c @ self.sketch
        logits = self.head(torch.cat((hist,ext),-1))
        # No bias, and no emission on a clip without an admitted observation.
        logits = torch.where(r['has_observation'][:,None],logits,0.)
        entropy = -(p*p.clamp_min(1e-12).log()).sum(-1)
        return logits, {'obs':r['has_observation'], 'edge':r['has_transition'], 'hist':r['hist'],
                        'local_entropy':(entropy*obs).sum(1)/obs.sum(1).clamp_min(1),
                        'observations':obs.sum(1)}


def text_embedding(y, idf, fit_center):
    z = F.normalize(y*idf, dim=-1)
    return F.normalize(z-fit_center, dim=-1)


def pair_objective(logits, z, supported, admitted, margin=.1):
    """Unnormalized visual evidence vs fixed FIT-centered caption vectors.
    No per-pair centering (would manufacture strict row/column agreement).
    Rows are adjacent pairs. Both supported and observed required for the loss.
    """
    if len(logits)%2 or logits.shape!=z.shape or len(supported)!=len(logits)//2: raise ValueError('pair layout')
    scores = torch.bmm(logits.reshape(-1,2,logits.shape[-1]),z.reshape(-1,2,z.shape[-1]).transpose(1,2))
    aa,ab,ba,bb = scores[:,0,0],scores[:,0,1],scores[:,1,0],scores[:,1,1]
    gaps = torch.stack((aa-ab,bb-ba,aa-ba,bb-ab),-1)
    ok = supported & admitted.reshape(-1,2).all(-1)
    terms = F.softplus((margin-gaps)/.1).mean(-1)
    loss = (terms*ok).sum()/ok.sum().clamp_min(1)
    loss = loss + .001*logits.square().mean()
    return loss, scores, gaps, ok
