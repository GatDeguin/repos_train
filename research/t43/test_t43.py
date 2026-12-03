"""Synthetic tests with a shape-compatible random-weight fixture."""
import json
import torch
from torch import nn
from t43_causal_train import causal_forward

class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(1249,80)
        self.conv=nn.ModuleList([nn.Conv1d(80,80,5,padding=2),nn.Conv1d(80,80,5,padding=4,dilation=2)])
        self.norm=nn.ModuleList([nn.GroupNorm(8,80) for _ in range(2)])
        self.factor=nn.Linear(80,96); self.factor_norm=nn.LayerNorm(24)
        self.compose=nn.Conv1d(96,96,3,padding=1,groups=4)
        self.mix=nn.Linear(96,96); self.mix_norm=nn.LayerNorm(96)
        self.queries=nn.Parameter(torch.randn(4,24)*.15)
        self.local=nn.Linear(96,101)
        self.global_head=nn.Sequential(nn.Linear(288,160),nn.LayerNorm(160),nn.GELU(),nn.Dropout(.12),nn.Linear(160,101))

def main():
    torch.set_num_threads(1); torch.manual_seed(431202)
    net=Fixture().eval(); x=torch.randn(3,49,1249)
    lengths=torch.tensor([1,17,49]); mask=torch.arange(49)[None,:]<lengths[:,None]
    x[~mask]=float('nan'); x.requires_grad_()
    e,l=causal_forward(net,x,mask)
    assert torch.isfinite(e).all() and torch.isfinite(l).all() and (l[~mask]==0).all()
    err=0.
    for i,n in enumerate(lengths.tolist()):
        a,b=causal_forward(net,x[i:i+1,:n],mask[i:i+1,:n])
        err=max(err,float((a-e[i:i+1]).abs().max().detach()),float((b-l[i:i+1,:n]).abs().max().detach()))
    prefixerr=0.
    for n in [1,2,7,17,31]:
        _,p=causal_forward(net,x[2:3,:n],mask[2:3,:n]); prefixerr=max(prefixerr,float((p-l[2:3,:n]).abs().max().detach()))
    g=torch.autograd.grad(l[2,:17].square().sum(),x,retain_graph=True)[0]
    future=float(g[2,17:].abs().max()); assert future==0 and torch.isfinite(g).all()
    loss=e.square().mean()+l.square().mean(); loss.backward()
    assert torch.isfinite(x.grad).all() and (x.grad[~mask]==0).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert err<1e-5 and prefixerr<1e-5
    opt=torch.optim.AdamW(net.parameters(),lr=.001); net.train(); opt.zero_grad(); ee,_=causal_forward(net,x.detach(),mask); ee.square().mean().backward(); old=net.input.weight.detach().clone(); opt.step(); assert not torch.equal(old,net.input.weight)
    invalid=mask.clone(); invalid[0,2]=True
    try: causal_forward(net,x.detach(),invalid)
    except ValueError: pass
    else: raise AssertionError('interior hole accepted')
    print(json.dumps(dict(scope='synthetic shape-compatible random model',torch=torch.__version__,seed=431202,lengths=lengths.tolist(),padding_max_error=err,prefix_local_max_error=prefixerr,future_gradient_max=future,padding_gradient_max=float(x.grad[~mask].abs().max()),optimizer_step=True,interior_hole_rejected=True),indent=2))
if __name__=='__main__': main()
