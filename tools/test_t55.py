import hashlib,json,platform,time,resource
from pathlib import Path
import numpy as np
import torch
from t55_causal_atlas import Atlas, reciprocal_loss

torch.set_num_threads(1)
torch.manual_seed(551203)
model=Atlas().eval()
checks=0; max_error=0.; shape=(3,121,873)
def same(a,b):
    global checks,max_error
    err=(a-b).abs().max().item();max_error=max(max_error,err)
    torch.testing.assert_close(a,b,atol=3e-6,rtol=2e-5);checks+=1

def states(a,b):
    for u,v in zip(a[0],b[0]):same(u,v)
    for u,v in zip(a[1:],b[1:]):same(u,v)

x=torch.randn(shape); lengths=torch.tensor([121,83,1]); mask=torch.arange(121)[None,:]<lengths[:,None]
with torch.no_grad():
    full,s=model(x,mask)
    for cuts in [[0,1,5,12,121],list(range(122)),[0,57,83,121]]:
        prev=None; chunks=[]
        for a,b in zip(cuts,cuts[1:]):
            o,prev=model(x[:,a:b],mask[:,a:b],prev);chunks.append(o)
        for key in ['units','event_logits','context']:same(full[key],torch.cat([o[key] for o in chunks],1))
        same(full['pooled'],chunks[-1]['pooled']);states(s,prev)
    for i,n in enumerate(lengths.tolist()):
        o,t=model(x[i:i+1,:n],mask[i:i+1,:n]);same(o['pooled'],full['pooled'][i:i+1]);same(o['units'],full['units'][i:i+1,:n]);same(t[1],s[1][:,i:i+1]);
    dirty=x.clone();dirty[~mask]=float('nan');o,t=model(dirty,mask);same(full['pooled'],o['pooled']);states(s,t)
    prefix=torch.ones((1,27),dtype=torch.bool);short,_=model(x[:1,:27],prefix)
    changed=x[:1].clone();changed[:,27:]=100*torch.randn_like(changed[:,27:]);o,_=model(changed,mask[:1]);same(short['context'],o['context'][:,:27]);same(short['units'],o['units'][:,:27]);same(short['event_logits'],o['event_logits'][:,:27]);
    empty=torch.zeros((3,5),dtype=torch.bool);o,t=model(x[:,:5],empty,s);states(s,t);same(o['pooled'],full['pooled'])
    for bad in [torch.tensor([[True,False,True]]),torch.tensor([[False,True,False]])]:
        try:model(x[:1,:3],bad);raise AssertionError('accepted hole')
        except ValueError:checks+=1
    bad=x[:1,:3].clone();bad[0,0,0]=float('nan')
    try:model(bad,mask[:1,:3]);raise AssertionError('accepted NaN')
    except ValueError:checks+=1
    pair=torch.tensor([[0,1]]);good=torch.eye(2);l,g=reciprocal_loss(good,pair);assert l.item()==0 and (g>0).all();checks+=1
    for bad in [torch.ones(2,2),torch.tensor([[3.,3.],[1.,1.]]),torch.tensor([[3.,1.],[3.,1.]])]:
        l,g=reciprocal_loss(bad,pair);assert l.item()>0 and not (g>0).all();checks+=1
    frame=x[:1,:1];vm=mask[:1,:1];state=None
    for i in range(50):_,state=model(frame,vm,state)
    def statebytes(st):return sum(t.numel()*t.element_size() for t in [*st[0],*st[1:]])
    b0=statebytes(state);times=[]
    for i in range(500):
        t0=time.perf_counter_ns();_,state=model(frame,vm,state);times.append((time.perf_counter_ns()-t0)/1e6)
    assert statebytes(state)==b0;checks+=1
# Autograd smoke test only; no optimizer, no updates or training.
o,_=model(x[:2,:9],mask[:2,:9]);loss=o['pooled'].square().mean()+o['event_logits'].square().mean();loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters());checks+=1
result={'scope':'synthetic contract only; untrained random weights; no LSA inference, training or camera','seed':551203,'checks_passed':checks,'max_abs_difference':max_error,'parameters':sum(p.numel() for p in model.parameters()),'state_bytes_single_stream_fp32':b0,'cpu_step_ms':{'n':len(times),'median':float(np.median(times)),'p95':float(np.percentile(times,95))},'rss_peak_kib_process':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['t55_causal_atlas.py','test_t55.py']}}
print(json.dumps(result,indent=2));Path('results.json').write_text(json.dumps(result,indent=2)+'\n')
