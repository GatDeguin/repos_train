"""T107: numerically guarded replacement for T106 codebook; no tuning on dev."""
import numpy as np

K=32
SEED=106

def checked(z, limit, name):
    z=np.asarray(z,dtype=np.float64)
    if z.ndim!=2 or not z.size or not np.isfinite(z).all():
        raise ValueError(f'{name}: invalid shape or nonfinite input')
    if np.max(np.abs(z))>limit:
        raise ValueError(f'{name}: exceeds declared bound {limit}')
    return z

def distances(z,c):
    z=checked(z, 1000., 'normalized windows')
    c=checked(c, 1000., 'centers')
    if z.shape[1]!=c.shape[1]: raise ValueError('dimension mismatch')
    # Direct float64 differences, blocked to bound intermediate memory.
    d=np.empty((len(z),len(c)),dtype=np.float64)
    for i in range(0,len(z),128):
        for j in range(len(c)):
            delta=z[i:i+128]-c[j]
            d[i:i+128,j]=np.sum(delta*delta,axis=1)
    if not np.isfinite(d).all(): raise ValueError('nonfinite distances')
    return d

def normalize(z,scale):
    z=checked(z, 64., 'raw windows')
    scale=np.asarray(scale,dtype=np.float64)
    if scale.shape!=(z.shape[1],) or not np.isfinite(scale).all() or np.any(scale<.05):
        raise ValueError('invalid scale')
    return z/scale/np.sqrt(z.shape[1])

def fit_codebook(train):
    z=checked(np.concatenate(train),64.,'training windows')
    scale=np.maximum(np.sqrt(np.mean(z*z,axis=0)),.05)
    z=normalize(z,scale)
    rng=np.random.default_rng(SEED)
    centers=z[rng.choice(len(z),K,replace=False)].copy()
    for _ in range(20):
        labels=distances(z,centers).argmin(1)
        for k in range(K):
            if np.any(labels==k): centers[k]=z[labels==k].mean(0)
    return scale,centers

def motif(z,scale,c):
    d=distances(normalize(z,scale),c)
    p=np.exp(-8*(d-d.min(1,keepdims=True)))
    p/=p.sum(1,keepdims=True)
    if len(p)<3 or not np.isfinite(p).all() or not np.allclose(p.sum(1),1.):
        raise ValueError('invalid assignment probabilities')
    out=np.concatenate([p.mean(0),*(q.mean(0) for q in np.array_split(p,3)),(p[:-1].T@p[1:]/(len(p)-1)).ravel()])
    if not np.isfinite(out).all(): raise ValueError('invalid motif')
    return out

def selftest():
    import json,hashlib
    rng=np.random.default_rng(107)
    z=rng.uniform(-45.3,45.3,(160,852)).astype(np.float32)
    z[:,::4]=0
    cb=fit_codebook([z]); cb2=fit_codebook([z]);
    assert all(np.array_equal(a,b) for a,b in zip(cb,cb2))
    n=normalize(z,cb[0]); d=distances(n,cb[1]); ref=((n[:,None,:]-cb[1][None,:,:])**2).sum(2)
    assert np.allclose(d,ref,rtol=1e-12,atol=1e-12)
    cases=[z[:14],z[:14][::-1],np.zeros_like(z[:14]),np.full_like(z[:14],45.3),np.full_like(z[:14],-45.3)]
    for q in cases:
        a=motif(q,*cb); assert a.shape==(1152,) and np.isfinite(a).all()
        assert np.allclose([a[i:i+32].sum() for i in range(0,128,32)]+[a[128:].sum()],1.)
    assert np.array_equal(motif(cases[2],*cb),motif(cases[2],*cb))
    rejected=0
    for val in [np.nan,np.inf,1e30,65.]:
        q=z[:14].copy();q[0,0]=val
        try: motif(q,*cb)
        except ValueError: rejected+=1
    assert rejected==4
    print('T107_SELFTEST '+json.dumps(dict(finite_cases=len(cases),rejected=rejected,deterministic=True,distance_max_abs_error=float(np.max(np.abs(d-ref))),numpy=np.__version__,centers_sha256=hashlib.sha256(cb[1].tobytes()).hexdigest()),sort_keys=True))

if __name__=='__main__':
    import sys
    selftest()
    if '--selftest-only' not in sys.argv:
        import t106_motif_grounding as t
        t.fit_codebook=fit_codebook
        t.motif=motif
        t.main()
