"""Unit-only, causal directed transitions. Research; no LSA labels or weights."""
import torch
from torch import nn


class UnitReadout(nn.Module):
    """No direct context path. Each transition uses consecutive observed units.

    `valid` is right padding; `observed` denotes eligible observations;
    `continuous` certifies the edge from the previous input (including across chunks).
    A missing observation breaks the edge; padding never advances state.
    """
    def __init__(self, units):
        super().__init__()
        self.units = units

    def initial(self, p):
        b = p.shape[0]; k = self.units
        return (p.new_zeros(b,k),p.new_zeros(b,1),p.new_zeros(b,k,k),
                p.new_zeros(b,1),p.new_zeros(b,k),
                torch.zeros(b,dtype=torch.bool,device=p.device))

    def forward(self,p,valid,observed,continuous,state=None):
        if p.ndim!=3 or p.shape[-1]!=self.units or p.shape[1]==0:
            raise ValueError('invalid unit layout')
        for m in (valid,observed,continuous):
            if m.shape!=p.shape[:2] or m.dtype!=torch.bool:
                raise ValueError('invalid masks')
        if (valid[:,1:] & ~valid[:,:-1]).any() or (observed & ~valid).any():
            raise ValueError('invalid padding/observation')
        a=p[observed]
        if not torch.isfinite(a).all() or (a<0).any() or not torch.allclose(a.sum(-1),torch.ones_like(a[:,0]),atol=1e-5,rtol=1e-5):
            raise ValueError('invalid unit probabilities')
        mass,count,trans,edges,prev,prev_ok=self.initial(p) if state is None else state
        # Explicitly zero all unobserved slots (including NaN padding).
        q=torch.where(observed[...,None],p,0.)
        prior=torch.cat((prev[:,None],q[:,:-1]),1)
        prior_ok=torch.cat((prev_ok[:,None],observed[:,:-1]),1)
        link=observed & prior_ok & continuous
        trans=trans+torch.bmm((prior*link[...,None]).transpose(1,2),q)
        mass=mass+q.sum(1);count=count+observed.sum(1,keepdim=True)
        edges=edges+link.sum(1,keepdim=True)
        n=valid.sum(1);i=(n-1).clamp_min(0)
        ix=torch.arange(len(p),device=p.device)
        prev=torch.where((n>0)[:,None],q[ix,i],prev)
        prev_ok=torch.where(n>0,observed[ix,i],prev_ok)
        hist=mass/count.clamp_min(1)
        directed=trans/edges.clamp_min(1)[...,None]
        return {'hist':hist,'directed':directed,'has_observation':count[:,0]>0,
                'has_transition':edges[:,0]>0},(mass,count,trans,edges,prev,prev_ok)
