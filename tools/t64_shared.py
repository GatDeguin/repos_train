"""T64 research-only shared 75-point encoder; native frame order, not physical time."""
import torch
from torch import nn
from torch.nn import functional as F
from t55_causal_atlas import Atlas

K=75
WIDTH=48
UNITS=64
OUT=WIDTH+UNITS
TIP_PAIRS=tuple((a,b) for i,a in enumerate((4,8,12,16,20)) for b in (4,8,12,16,20)[i+1:])

def normalize(x,m):
    """Normalized image-plane coordinates. No aspect-ratio or depth inference."""
    if x.shape[-2:]!=(K,2) or m.shape!=x.shape[:-1] or m.dtype!=torch.bool:raise ValueError('layout')
    if not torch.isfinite(x[m]).all():raise ValueError('nonfinite observed coordinates')
    x=torch.where(m[...,None],x,0.)
    scale=(x[...,11,:]-x[...,12,:]).norm(dim=-1)
    body=m[...,11]&m[...,12]&(scale>1e-5)
    mask=m&body[...,None]
    hand=mask[...,33:].reshape(*mask.shape[:-1],2,21)
    hand=hand&hand[...,0:1]
    mask=torch.cat((mask[...,:33],hand.flatten(-2)),dim=-1)
    ctr=(x[...,11,:]+x[...,12,:])/2
    q=(x-ctr[...,None,:])/scale.clamp_min(1e-5)[...,None,None]
    return torch.where(mask[...,None],q.clamp(-8,8),0.),mask

def swap_hands(x,m):
    return torch.cat((x[...,:33,:],x[...,54:75,:],x[...,33:54,:]),-2),torch.cat((m[...,:33],m[...,54:75],m[...,33:54]),-1)

def collate(seq):
    n=max(len(x) for x,m in seq)
    x=torch.zeros(len(seq),n,K,2);m=torch.zeros(len(seq),n,K,dtype=torch.bool);v=torch.zeros(len(seq),n,dtype=torch.bool)
    for i,(a,b) in enumerate(seq):
        if len(a)==0:raise ValueError('empty source must abstain')
        x[i,:len(a)]=torch.as_tensor(a);m[i,:len(a)]=torch.as_tensor(b);v[i,:len(a)]=True
    return x,m,v

class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.hand=nn.Linear(83,32)
        self.body=nn.Linear(99,32)
        self.atlas=Atlas(features=195,width=WIDTH,units=UNITS)
        self.register_buffer('ti',torch.tensor(TIP_PAIRS,dtype=torch.long))

    def frame(self,x,m):
        # Inputs normalized before interventions; preserve masks even with zero geometry.
        x=torch.where(m[...,None],x,0.)
        hand=x[...,33:,:].reshape(*x.shape[:-2],2,21,2)
        hm=m[...,33:].reshape(*m.shape[:-1],2,21)
        good=hm[...,0]&(hm.sum(-1)>=5)
        relative=torch.cat((hand[...,:1,:],hand[...,1:,:]-hand[...,:1,:]),-2)
        relative=torch.where(hm[...,None],relative,0.)
        a,b=self.ti.T
        pm=hm[...,a]&hm[...,b]
        d=(hand[...,a,:]-hand[...,b,:]).norm(dim=-1)*pm
        hf=torch.cat((relative.flatten(-2),hm.float(),d,pm.float()),-1)
        h=F.gelu(self.hand(hf))*good[...,None]
        torso=F.gelu(self.body(torch.cat((x[...,:33,:].flatten(-2),m[...,:33].float()),-1)))
        # Shared weights and symmetric fusion: even a per-frame slot swap is invisible.
        f=torch.cat((torso,h[...,0,:]+h[...,1,:],(h[...,0,:]-h[...,1,:]).abs(),good.sum(-1,keepdim=True)/2),-1)
        return f,good.any(-1)

    def forward(self,x,m,valid):
        if x.ndim!=4 or m.shape!=x.shape[:-1] or valid.shape!=x.shape[:2]:raise ValueError('layout')
        m=m&valid[...,None];x=torch.where(m[...,None],x,0.)
        f,obs=self.frame(x,m)
        # Native-frame differences of invariant features, not physical velocities.
        link=obs[:,1:]&obs[:,:-1]&valid[:,1:]&valid[:,:-1]
        d=torch.cat((torch.zeros_like(f[:,:1]),(f[:,1:]-f[:,:-1])*link[...,None]),1)
        links=torch.cat((torch.zeros_like(obs[:,:1]),link),1)
        o,_=self.atlas(torch.cat((f,d,links[...,None].float()),-1),valid)
        # Pool only on manually admitted observations. No direct prediction for empty inputs.
        hist=(o['units']*obs[...,None]).sum(1)
        ctx=((o['context']+o['units']@self.atlas.codebook)*obs[...,None]).sum(1)
        z=torch.cat((hist,ctx),-1)/obs.sum(1,keepdim=True).clamp_min(1)
        return z,obs.any(-1)

    def evidence(self,x,m,valid,mode='visual'):
        null,admit=self(torch.zeros_like(x),m,valid)
        if mode=='nuisance':return null,admit
        if mode!='visual':raise ValueError('mode')
        visual,observed=self(x,m,valid)
        if not torch.equal(admit,observed):raise RuntimeError('support changed')
        return visual-null,admit
