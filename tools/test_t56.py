import hashlib,json,subprocess,time,platform
from pathlib import Path
import numpy as np
import torch
from t56_features import Features,transform,collate,K,FD,E
from t55_causal_atlas import Atlas

rng=np.random.default_rng(561203); torch.manual_seed(561203); torch.set_num_threads(1)
checks=0

def ck(q):
    global checks
    assert q
    checks+=1

fixtures=[]; inputs=[]
for fps in (24,29.97,30):
    n=97; t=np.arange(n)/fps+10.; t[51:]+=.23
    x=rng.normal(0,.3,(n,K,2)).astype(np.float32); m=(rng.random((n,K))>.07).astype(int)
    m[20:25,33:54]=0; b=(rng.random((n,K))<.02).astype(int); g=np.zeros(n,int); g[71]=1
    for hz in (8,16,30):
        for mode in ('relation','raw','nuisance'):
            config=dict(hz=hz,mode=mode)
            fixtures.append(dict(t=t.tolist(),x=x.tolist(),m=m.tolist(),b=b.tolist(),g=g.tolist(),config=config))
            inputs.append((t,x,m,b,g,config))
ref=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('t54_reference.cjs'))],input=json.dumps(fixtures).encode()))
maxerr=0.; values=0; frames=0; exact=0; allz=[]
for (t,x,m,b,g,c),r in zip(inputs,ref):
    ix,z=transform(t,x,m,b,g,**c); rz=np.asarray(r['z'],np.float32)
    ck(np.array_equal(ix,r['ix'])); ck(z.shape==rz.shape)
    maxerr=max(maxerr,float(np.max(np.abs(z-rz)))); ck(np.allclose(z,rz,atol=1e-7,rtol=1e-7)); exact+=int((z==rz).sum()); values+=z.size; frames+=len(z)
    k=37; ip,zp=transform(t[:k],x[:k],m[:k],b[:k],g[:k],**c); ck(np.array_equal(z[ix<k],zp)); ck(np.array_equal(ix[ix<k],ip))
    x2=x.copy(); x2[m==0]=np.nan; _,z2=transform(t,x2,m,b,g,**c); ck(np.array_equal(z,z2))
    if c['mode']=='nuisance':
        _,alt=transform(t,rng.normal(size=x.shape),m,b,g,**c); ck(np.array_equal(z,alt))
    allz.append(z)
for i in range(0,len(allz),3):
    a,b,c=allz[i:i+3]; maskix=np.r_[2*K:3*K,5*K:6*K,6*K+2*len(E):FD]
    ck(np.array_equal(a[:,maskix],b[:,maskix])); ck(np.array_equal(a[:,maskix],c[:,maskix])); ck(np.any(a!=b))
    geomix=np.r_[0:2*K,3*K:5*K,6*K:6*K+2*len(E)]; ck(not np.any(c[:,geomix]))
model=Atlas().eval(); seq=[allz[3],allz[12][:31],allz[21][:9]]; x,v=collate(seq)
with torch.inference_mode():
    y,_=model(x,v); max_model=0.
    for i,s in enumerate(seq):
        single=torch.from_numpy(s)[None]; valid=torch.ones(1,len(s),dtype=torch.bool); full,_=model(single,valid)
        state=None
        for j in range(len(s)): step,state=model(single[:,j:j+1],valid[:,j:j+1],state)
        for a,b in [(y['pooled'][i],full['pooled'][0]),(step['pooled'][0],full['pooled'][0])]:
            max_model=max(max_model,float((a-b).abs().max())); ck(torch.allclose(a,b,atol=3e-6,rtol=2e-5))
# Gradient plumbing, not training or evidence of semantic learning.
model.train(); model.zero_grad(); y,_=model(x,v); loss=y['pooled'].square().mean()+y['event_logits'][v].square().mean(); loss.backward(); ck(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
# CPU feature latency measured in isolation, including all native input steps.
t,xx,m,b,g,_=inputs[3]; timings=[]
for rep in range(12):
    f=Features(); start=time.perf_counter_ns()
    for i in range(len(t)): f.push(float(t[i]),xx[i],m[i],b[i],bool(g[i]))
    if rep>=2: timings.append((time.perf_counter_ns()-start)/1e6/len(t))
result=dict(scope='synthetic software integration, no real LSA or optimizer',seed=561203,checks=checks,fixtures=len(fixtures),retained_frames=frames,compared_values=values,exact_values=exact,max_feature_abs_error=maxerr,max_atlas_abs_error=max_model,feature_ms_per_native_frame_median=float(np.median(timings)),feature_ms_per_native_frame_run_average_p95=float(np.percentile(timings,95)),python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
print(json.dumps(result,indent=2)); Path(__file__).with_name('results.json').write_text(json.dumps(result,indent=2)+'\n')
