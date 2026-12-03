import json
import numpy as np
from t42_features import Features,K
rng=np.random.default_rng(421203); t=np.cumsum(rng.uniform(.017,.063,400)); x=rng.normal(size=(len(t),K,2)).astype(np.float32); m=rng.random((len(t),K))>.2; x[~m]=np.nan

def run(n, suffix=False):
    s=Features(); out={}; peak=0
    for i in range(n):
        a=x[i].copy()
        if suffix and i>=160: a[m[i]]*=100
        f=s.step(t[i],a,m[i]); peak=max(peak,len(s.h))
        if f is not None: out[i]=f
    return out,peak
full,peak=run(len(t)); pre,_=run(160); altered,_=run(len(t),True)
assert pre.keys()=={i for i in full if i<160}
for i,f in pre.items(): assert np.array_equal(f,full[i]) and np.array_equal(f,altered[i])
# Independent direct full-array lookup for physical velocities of each emitted frame.
err=0
for i,f in full.items():
    for j,lag in enumerate((1/16,.25)):
        candidates=np.flatnonzero(t[:i+1]<=t[i]-lag+1e-10)
        dm=np.zeros(K,bool); expected=np.zeros((K,2),np.float32)
        if len(candidates):
            p=candidates[-1]; dm=m[i]&m[p]; expected[dm]=(x[i,dm]-x[p,dm])/(t[i]-t[p])
        actual=f[(4+2*j)*K:(6+2*j)*K].reshape(K,2)
        err=max(err,float(np.max(np.abs(actual-expected))))
        assert np.array_equal(f[(10+j)*K:(11+j)*K].astype(bool),dm)
assert err<1e-5
s=Features(); s.step(t[0],x[0],m[0]); rejected=False
try:s.step(t[0],x[0],m[0])
except ValueError:rejected=True
assert rejected
print(json.dumps(dict(scope='synthetic normalized landmarks, irregular timestamps',native_frames=len(t),emitted_frames=len(full),prefix_identical_frames=len(pre),physical_velocity_max_error=err,peak_native_history_frames=peak,nonmonotonic_rejected=rejected),indent=2))
