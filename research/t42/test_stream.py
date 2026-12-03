"""Run with the actual T41 model module on PYTHONPATH, or --fixture for shape-compatible random model."""
import sys, time, json, hashlib
import torch
from torch import nn
from t42_stream import Stream,causal_batch
class Fixture(nn.Module):
    def __init__(self):
        super().__init__(); self.input=nn.Linear(1249,80); self.conv=nn.ModuleList([nn.Conv1d(80,80,5,padding=2),nn.Conv1d(80,80,5,padding=4,dilation=2)]); self.norm=nn.ModuleList([nn.GroupNorm(8,80) for _ in range(2)]); self.factor=nn.Linear(80,96); self.factor_norm=nn.LayerNorm(24); self.compose=nn.Conv1d(96,96,3,padding=1,groups=4); self.mix=nn.Linear(96,96); self.mix_norm=nn.LayerNorm(96); self.queries=nn.Parameter(torch.randn(4,24)*.15); self.local=nn.Linear(96,101); self.global_head=nn.Sequential(nn.Linear(288,160),nn.LayerNorm(160),nn.GELU(),nn.Dropout(.12),nn.Linear(160,101))
torch.set_num_threads(1); torch.manual_seed(421202)
if '--fixture' in sys.argv: net=Fixture().eval(); scope='shape-compatible random-weight fixture'
else:
    from t41_temporal_model import Atlas
    net=Atlas(101,torch.zeros(101)).eval(); scope='actual Atlas architecture, random weights'
x=torch.randn(256,1249); stream=Stream(net); err=0.; localerr=0.; checks=0
for i,f in enumerate(x):
    ev,loc=stream.step(f)
    if i in (0,1,2,7,15,31,63,127,255):
        e,l=causal_batch(net,x[:i+1]); err=max(err,float((e-ev).abs().max())); localerr=max(localerr,float((l[-1]-loc).abs().max())); checks+=1
_,l1=causal_batch(net,x[:64]); _,l2=causal_batch(net,torch.cat((x[:64],x[64:]*10)))
future=float((l1-l2[:64]).abs().max()); assert max(err,localerr,future)<1e-5
stream.reset(); a=stream.step(x[0]); b=causal_batch(net,x[:1]); assert torch.allclose(a[0],b[0],atol=1e-5,rtol=0)
# Timing includes the adapter, not camera, feature extraction or translation.
stream.reset(); times=[]
for f in x:
    t=time.perf_counter(); stream.step(f); times.append((time.perf_counter()-t)*1000)
state_numel=sum(t.numel() for t in stream.hist+[stream.total,stream.maximum,stream.mil,stream.attmax,stream.attden,stream.attnum])
print(json.dumps(dict(scope=scope,torch=torch.__version__,seed=421202,frames=256,prefix_checks=checks,max_evidence_error=err,max_local_error=localerr,future_perturbation_error=future,state_tensor_numel=state_numel,state_float32_bytes=state_numel*4,median_step_ms=sorted(times)[128],p95_step_ms=sorted(times)[243],reset_pass=True),indent=2))
