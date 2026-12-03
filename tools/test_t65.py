import json, hashlib, time
from pathlib import Path
import torch
from t65_soft_match import SoftMatch

torch.manual_seed(651203)
torch.set_num_threads(1)
model=SoftMatch().eval()
checks=0

def ck(x):
    global checks
    assert bool(x)
    checks+=1

a=torch.randn(9,2,21,2)*.25
b=a+torch.randn_like(a)*.03
ma=torch.rand(9,2,21)>.15; mb=torch.rand(9,2,21)>.15
ma[:,:,0]=True;mb[:,:,0]=True
base=model(a,ma,b,mb)
err=0.
for sa in (False,True):
    for sb in (False,True):
        ap=a.flip(1) if sa else a; amp=ma.flip(1) if sa else ma
        bp=b.flip(1) if sb else b; bmp=mb.flip(1) if sb else mb
        q=model(ap,amp,bp,bmp)
        for k in ('descriptor','expected_matches','null_probability','entropy'):
            delta=float((base[k]-q[k]).abs().max().detach());err=max(err,delta)
            ck(torch.allclose(base[k],q[k],atol=2e-6,rtol=1e-5))
        marginal=q['marginal']
        if sa:marginal=marginal.flip(1)
        if sb:marginal=marginal.flip(2)
        ck(torch.allclose(marginal,base['marginal'],atol=2e-6,rtol=1e-5))
        ck(torch.allclose(q['probability'].sum(1),torch.ones(9)))
        ck((q['marginal'].sum(1)<=1+1e-6).all() and (q['marginal'].sum(2)<=1+1e-6).all())

# Both endpoints contain one independently admitted hand but share only wrist.
m0=torch.zeros(1,2,21,dtype=torch.bool);m1=m0.clone()
m0[0,0,[0,1,2,3,4]]=True;m1[0,0,[0,5,6,7,8]]=True
q=model(a[:1],m0,b[:1],m1)
ck(m0[0,0].sum()>=5 and m1[0,0].sum()>=5)
ck(not q['has_support'].any());ck(q['null_probability'].item()==1.)
ck(q['expected_matches'].item()==0.);ck(not q['descriptor'].any())

# Two destination slots are observationally identical; no direct/cross preference.
full=torch.ones(1,2,21,dtype=torch.bool)
z=b[:1,:1].expand(-1,2,-1,-1).clone()
r=model(a[:1],full,z,full)
ck(torch.allclose(r['probability'][:,5],r['probability'][:,6],atol=1e-7))

# Only cross-slot observation can be matched: no forced same-slot identity.
left=full.clone();left[:,1]=False
right=full.clone();right[:,0]=False
r=model(a[:1],left,b[:1],right)
ck(r['feasible'].sum().item()==2);ck(r['marginal'][0,0,1]>0)
ck(r['marginal'].sum()==r['marginal'][0,0,1]);ck(r['null_probability'].item()>0)

# Hidden NaNs must not alter the result, observed NaNs must fail closed.
x=a.clone();x[~ma]=float('nan');q=model(x,ma,b,mb)
ck(torch.equal(q['descriptor'],base['descriptor']))
x[ma]=float('nan');failed=False
try:model(x,ma,b,mb)
except ValueError:failed=True
ck(failed)

# All trainable parameters receive finite gradients from a hypothetical downstream loss.
model.zero_grad();q=model(a,ma,b,mb)
loss=q['descriptor'].square().mean()+q['null_probability'].mean()+q['entropy'].mean()
loss.backward()
for p in model.parameters():ck(p.grad is not None and torch.isfinite(p.grad).all())

# Fully feasible equal logits and cardinality priors -> 1/3 per cardinality.
flat=SoftMatch()
for p in flat.parameters():p.data.zero_()
r=flat(a[:1],full,b[:1],full)['probability'][0]
ck(torch.allclose(torch.stack((r[0],r[1:5].sum(),r[5:].sum())),torch.ones(3)/3,atol=1e-6))
with torch.inference_mode():
    for _ in range(20):model(a,ma,b,mb)
    t=[]
    for _ in range(200):
        start=time.perf_counter();model(a,ma,b,mb);t.append((time.perf_counter()-start)*1000)
    t.sort()
result={'checks':checks,'max_permutation_difference':err,'parameters':sum(p.numel() for p in model.parameters()),'median_ms_batch_9':(t[99]+t[100])/2,'p95_ms_batch_9':t[189], 'torch':torch.__version__, 'threads':torch.get_num_threads(), 'seed':651203,'scope':'synthetic software fixtures; untrained weights; no identity or linguistic claim'}
result['sha256']={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in ['t65_soft_match.py','test_t65.py']}
Path('T65_SOFT_MATCH_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
