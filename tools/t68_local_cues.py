"""Research-only local cue evidence, no inference-time caption or pair input."""
import torch
from torch import nn
from torch.nn import functional as F
K=104
WIDTH=64
ARMS=("local","global","nuisance","permuted")
TIPS=[4,8,12,16,20]
PAIRS=tuple((w+a,w+b) for w in (33,54) for i,a in enumerate(TIPS) for b in TIPS[i+1:])+tuple((w+j,r) for w in (33,54) for j in (0,4,8,12,16,20) for r in (0,11,12))+tuple((33+j,54+j) for j in (0,4,8,12,16,20))
def collate(seq):
    B=len(seq);T=max(len(x) for x,m in seq)
    x=torch.zeros(B,T,K,2);m=torch.zeros(B,T,K,dtype=torch.bool);v=torch.zeros(B,T,dtype=torch.bool)
    for i,(a,b) in enumerate(seq):
        n=len(a);assert n>0 and a.shape==(n,K,2) and b.shape==(n,K)
        x[i,:n]=torch.as_tensor(a);m[i,:n]=torch.as_tensor(b);v[i,:n]=True
    return x,m,v
def obs_mask(m,v):
    return v&((m[...,33]&(m[...,33:54].sum(-1)>=5))|(m[...,54]&(m[...,54:75].sum(-1)>=5)))
class Model(nn.Module):
    def __init__(self,V,arm):
        super().__init__();assert arm in ARMS;self.arm=arm
        self.register_buffer("pairs",torch.tensor(PAIRS,dtype=torch.long))
        self.project=nn.Linear(6*K+2*len(PAIRS),WIDTH)
        self.c1=nn.Conv1d(WIDTH,WIDTH,5)
        self.c2=nn.Conv1d(WIDTH,WIDTH,5,dilation=2)
        self.norm1=nn.LayerNorm(WIDTH);self.norm2=nn.LayerNorm(WIDTH)
        self.head=nn.Linear(WIDTH,V,bias=False)
    def frames(self,x,m,v):
        m=m&v[...,None];x=torch.where(m[...,None],x,0.)
        dm=m[:,1:]&m[:,:-1]
        d=torch.cat((torch.zeros_like(x[:,:1]),torch.where(dm[...,None],x[:,1:]-x[:,:-1],0.)),1)
        dm=torch.cat((torch.zeros_like(m[:,:1]),dm),1)
        a,b=self.pairs.T;pm=m[...,a]&m[...,b]
        dist=torch.where(pm,(x[...,a,:]-x[...,b,:]).norm(dim=-1),0.)
        z=torch.cat((x.flatten(-2),m.float(),d.flatten(-2),dm.float(),dist,pm.float()),-1)
        h=F.gelu(self.project(z))*v[...,None]
        h=self.norm1(h+F.gelu(self.c1(F.pad(h.transpose(1,2),(4,0))).transpose(1,2)))*v[...,None]
        h=self.norm2(h+F.gelu(self.c2(F.pad(h.transpose(1,2),(8,0))).transpose(1,2)))*v[...,None]
        return self.head(h),obs_mask(m,v)
    def evidence_frames(self,x,m,v):
        null,obs=self.frames(torch.zeros_like(x),m,v)
        if self.arm=="nuisance":return null,obs
        a,b=self.frames(x,m,v)
        assert torch.equal(obs,b)
        return a-null,obs
    def forward(self,x,m,v,detail=False):
        z,obs=self.evidence_frames(x,m,v)
        # fixed nonoverlapping 4-frame blocks with a masked final partial block.
        # Each frame score has a causal receptive field of <=14 original sampled frames.
        pad=(-z.shape[1])%4
        z=F.pad(z*obs[...,None],(0,0,0,pad));o=F.pad(obs,(0,pad),value=False).reshape(len(z),-1,4)
        q=z.reshape(len(z),-1,4,z.shape[-1]).sum(2)/o.sum(2).clamp_min(1)[...,None]
        valid=o.any(-1);count=valid.sum(-1,keepdim=True);admit=count[:,0]>0
        if self.arm=="global":
            score=(q*valid[...,None]).sum(1)/count.clamp_min(1)
        else:
            # Normalized smooth maximum: a larger number of windows alone adds no offset.
            tau=.5
            score=tau*(torch.logsumexp((q/tau).masked_fill(~valid[...,None],-1e4),1)-count.clamp_min(1).log())
        score=torch.where(admit[:,None],score,0.)
        return (score,admit,q,valid) if detail else (score,admit)
def matrices(score,z):
    return torch.bmm(score.reshape(-1,2,score.shape[-1]),z.reshape(-1,2,z.shape[-1]).transpose(1,2))
def margins(s):
    a,b,c,d=s[:,0,0],s[:,0,1],s[:,1,0],s[:,1,1]
    return torch.stack((a-b,d-c,a-c,d-b),1)
def loss_fn(score,admit,y,z,support,prior,weight):
    ok=support&admit.reshape(-1,2).all(-1)
    ix=ok.repeat_interleave(2)
    if not ok.any():return score.sum()*0,ok
    bce=F.binary_cross_entropy_with_logits(score[ix]+prior,y[ix],pos_weight=weight)
    g=margins(matrices(score,z))
    contrast=F.softplus((.1-g[ok])/.1).mean()
    return bce+.25*contrast+.001*score[ix].square().mean(),ok
def smoke():
    torch.set_num_threads(2);torch.manual_seed(6800)
    x=torch.randn(2,19,K,2);m=torch.rand(2,19,K)>.1;v=torch.ones(2,19,dtype=torch.bool)
    m[:,0:2]=False;x[~m]=0
    # identical support for the paired fixture, including padding.
    m[1]=m[0];x[~m]=0
    z=torch.eye(5)[:2];y=z.clone();s=torch.tensor([True]);p=torch.zeros(5);w=torch.ones(5)
    counts=[]
    for arm in ARMS:
        net=Model(5,arm);counts.append(sum(t.numel() for t in net.parameters()))
        q,ad=net(x,m,v);assert ad.all()
        lo,ok=loss_fn(q,ad,y,z,s,p,w);lo.backward();assert torch.isfinite(lo)
        assert all(t.grad is None or torch.isfinite(t.grad).all() for t in net.parameters())
        net.eval()
        with torch.no_grad():
            zz,ob=net.evidence_frames(x,m,v)
            a,b=net.evidence_frames(x[:,:10],m[:,:10],v[:,:10])
            assert torch.allclose(zz[:,:10],a,atol=2e-6,rtol=2e-5) and torch.equal(ob[:,:10],b)
            xx=F.pad(x,(0,0,0,0,0,5));mm=F.pad(m,(0,0,0,5),value=False);vv=F.pad(v,(0,5),value=False)
            r,rr=net(xx,mm,vv);assert torch.allclose(q,r,atol=2e-6,rtol=2e-5) and torch.equal(ad,rr)
            if arm=="nuisance":assert torch.equal(q[0],q[1])
            else:
                q0,_=net(torch.zeros_like(x),m,v);assert q0.abs().max()<1e-6
            emp,ea=net(x,m&False,v);assert not ea.any() and not emp.any()
    assert len(set(counts))==1
    return {"passed":True,"synthetic_only":True,"causal_frame_scores":True,"padding_invariance":True,"zero_geometry_residual":True,"nuisance_equal_support":True,"empty_rejection":True,"equal_parameters":counts[0]}
