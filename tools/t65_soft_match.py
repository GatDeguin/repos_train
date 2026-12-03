"""Research-only local hand transport. No anatomical identity or physical velocity claim."""
import torch
from torch import nn


class SoftMatch(nn.Module):
    """Enumerate null, four single-edge and two perfect matchings of two slots.

    Inputs are already normalized planar hand landmarks [B,2,21,2] and
    Boolean masks [B,2,21]. Independent permutations of the slots at either
    time permute edge marginals but leave the pooled descriptor unchanged.
    Scores are learned; no hard identity is emitted. A match requires the
    wrist and at least min_common joint numbers observed at both instants.
    """
    def __init__(self, min_common=5, width=24):
        super().__init__()
        if not 1 <= min_common <= 21:
            raise ValueError('min_common')
        self.min_common = min_common
        self.scorer = nn.Sequential(nn.Linear(8, width), nn.GELU(), nn.Linear(width, 1))
        self.size_bias = nn.Parameter(torch.zeros(3))
        self.register_buffer('hyp', torch.tensor([[0,0,0,0],[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,0,0,1],[0,1,1,0]], dtype=torch.bool))
        self.register_buffer('size', self.hyp.sum(1))

    def forward(self, a, ma, b, mb):
        if a.ndim != 4 or a.shape[1:] != (2,21,2) or b.shape != a.shape or ma.shape != a.shape[:-1] or mb.shape != ma.shape:
            raise ValueError('layout')
        if ma.dtype != torch.bool or mb.dtype != torch.bool:
            raise ValueError('mask type')
        if not torch.isfinite(a[ma]).all() or not torch.isfinite(b[mb]).all():
            raise ValueError('nonfinite observed point')
        a=torch.where(ma[...,None],a,0.)
        b=torch.where(mb[...,None],b,0.)
        common=ma[:,:,None,:]&mb[:,None,:,:]
        count=common.sum(-1)
        valid=common[...,0]&(count>=self.min_common)
        den=count.clamp_min(1).to(a.dtype)[...,None]
        delta=b[:,None,:,:,:]-a[:,:,None,:,:]
        wrist=delta[...,0,:]
        rel=delta-wrist[...,None,:]
        mean=(delta*common[...,None]).sum(-2)/den
        sq=(delta.square()*common[...,None]).sum((-1,-2))/den[...,0]
        shape=(rel.square()*common[...,None]).sum((-1,-2))/den[...,0]
        feat=torch.cat((mean,wrist,sq[...,None],shape[...,None],count[...,None].to(a.dtype)/21,valid[...,None].to(a.dtype)), -1)
        feat=torch.where(valid[...,None],feat,0.).reshape(-1,4,8)
        valid=valid.reshape(-1,4)
        edge=self.scorer(feat).squeeze(-1)
        feasible=((~self.hyp[None])|valid[:,None,:]).all(-1)
        # Normalize multiplicity within each feasible cardinality. Otherwise a
        # cardinality can receive more mass just because it has more encodings.
        multiplicity=torch.stack([(feasible&(self.size==k)).sum(1) for k in range(3)],1).clamp_min(1)
        score=edge@self.hyp.to(edge.dtype).T + self.size_bias[self.size] - multiplicity[:,self.size].to(edge.dtype).log()
        prob=score.masked_fill(~feasible,float('-inf')).softmax(-1)
        marginal=prob@self.hyp.to(edge.dtype)
        mass=marginal.sum(-1)
        desc=(marginal[...,None]*feat).sum(1)/mass.clamp_min(1e-8)[...,None]
        entropy=-(prob*prob.clamp_min(1e-12).log()).sum(-1)
        return {'descriptor':desc,'expected_matches':mass,'null_probability':prob[:,0],
                'entropy':entropy,'marginal':marginal.reshape(-1,2,2),
                'probability':prob,'feasible':feasible,'has_support':valid.any(-1)}
