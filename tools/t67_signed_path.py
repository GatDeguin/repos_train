"""T67: signed-path features on shared visual support. Research-only."""
import numpy as np
K=104
D=2*K
LAGS=(1,2,4,8)
BINS=256
U,V=np.triu_indices(D,1)
UE,VE=np.triu_indices(D)
ARMS={
 "base":(("base",1.),),
 "even":(("base",.5),("even",.5)),
 "directed":(("base",.5),("even",.25),("odd",.25)),
 "random_direction":(("base",.5),("even",.25),("odd",.25)),
 "odd_only":(("odd",1.),),
 "nuisance":(("nuisance",1.),)
}
def sample(x,m,fps):
    if not len(x) or not np.isfinite(fps) or fps<=0: raise ValueError("clock")
    ix=np.unique(np.floor(np.arange(0,len(x)/fps,1/16)*fps+1e-9).astype(int).clip(0,len(x)-1))
    return x[ix],m[ix]
def match(a,b):
    """Full-clip normalized positions, no repeated index, common mask."""
    n=min(len(a[0]),len(b[0]))
    if n<1: raise ValueError("empty match")
    xa,ma=a;xb,mb=b
    i=np.linspace(0,len(xa)-1,n).round().astype(int)
    j=np.linspace(0,len(xb)-1,n).round().astype(int)
    assert len(np.unique(i))==len(np.unique(j))==n
    m=ma[i]&mb[j]
    return (np.where(m[...,None],xa[i],0.),m),(np.where(m[...,None],xb[j],0.),m)
def admitted(m):
    return bool(((m[:,33]&(m[:,33:54].sum(1)>=5))|(m[:,54]&(m[:,54:75].sum(1)>=5))).any())
def geom_valid(x,m):
    for w in (33,54):
        h=m[:,w:w+21]
        d=np.linalg.norm(x[:,w+1:w+21]-x[:,w:w+1],axis=-1)
        if (h[:,0]&(h.sum(1)>=5)&((d>1e-5)&h[:,1:]).any(1)).any():return True
    return False
def control(x,m,kind,rng):
    if kind=="global_reverse":return x[::-1].copy(),m[::-1].copy()
    q=x.copy()
    if kind in ("reverse","shuffle"):
        groups={}
        for i,k in enumerate(np.packbits(m,axis=1)):groups.setdefault(k.tobytes(),[]).append(i)
        for v in groups.values():
            ix=np.array(v,dtype=int);p=ix[::-1] if kind=="reverse" else rng.permutation(ix)
            q[ix]=x[p]
    elif kind in ("static","track_shuffle"):
        for j in range(m.shape[1]):
            ix=np.flatnonzero(m[:,j])
            if len(ix):q[ix,j]=x[ix,j].mean(0) if kind=="static" else x[rng.permutation(ix),j]
    elif kind=="zero":q[:]=0
    elif kind!="original":raise ValueError(kind)
    assert np.array_equal(q[~m],x[~m])
    return q,m
def maps(seed):
    r=np.random.default_rng(seed)
    return {k:(r.integers(BINS,size=n),r.choice([-1.,1.],size=n)) for k,n in (("even",len(UE)),("odd",len(U)),("mask",len(UE)))}
def sketch(v,k,mp):
    ix,s=mp[k];return np.bincount(ix,weights=v*s,minlength=BINS)
def features(x,m,mp):
    assert x.shape==(len(m),K,2) and m.dtype==np.bool_ and np.isfinite(x).all()
    assert not x[~m].any()
    z=x.reshape(len(x),D).astype(np.float32)
    mask=np.repeat(m,2,axis=1);base=[(z.sum(0)/mask.sum(0).clip(1))];ev=[];odd=[];nuis=[]
    for d in LAGS:
        if len(z)>d:
            keep=np.logical_and.reduce([mask[k:len(z)-d+k] for k in range(d+1)])
            delta=np.where(keep,z[d:]-z[:-d],0.)
            den=keep.sum(0).clip(1)
            base.extend((delta.sum(0)/den,np.abs(delta).sum(0)/den))
        else:base.extend((np.zeros(D),np.zeros(D)))
        if len(z)>2*d:
            keep=np.logical_and.reduce([mask[k:len(z)-2*d+k] for k in range(2*d+1)])
            a=np.where(keep,z[d:-d]-z[:-2*d],0.)
            b=np.where(keep,z[2*d:]-z[d:-d],0.)
            k=keep.astype(np.float32);n=k.T@k;ab=a.T@b;den=n.clip(1.)
            e=((ab+ab.T)*.5/den)[UE,VE]
            o=((ab-ab.T)*.5/den)[U,V]
            n=n[UE,VE]/(len(z)-2*d)
        else:
            e=np.zeros(len(UE));o=np.zeros(len(U));n=np.zeros(len(UE))
        ev.append(sketch(e,"even",mp));odd.append(sketch(o,"odd",mp));nuis.append(sketch(n,"mask",mp))
    return {"base":np.concatenate(base),"even":np.concatenate(ev),"odd":np.concatenate(odd),
            "nuisance":np.r_[m.mean(0),np.log1p(len(m)),np.concatenate(nuis)]}
def scales(X,arm,ix,sign):
    out={}
    for k,_ in ARMS[arm]:
        v=X[k][ix]*(sign[ix,None] if arm=="random_direction" and k=="odd" else 1)
        rms=np.sqrt(np.mean(v*v,0));pos=rms[rms>1e-12]
        floor=max(1e-8,.1*np.median(pos)) if len(pos) else 1.
        out[k]=np.maximum(rms,floor)
    return out
def design(X,arm,scale,sign=None):
    return np.concatenate([X[k]*(sign[:,None] if k=="odd" and sign is not None else 1)/scale[k]*np.sqrt(w/X[k].shape[1]) for k,w in ARMS[arm]],1)
def fit_model(X,z,ok,arm,sign,alpha):
    # Same paired target support, fit-only RMS, no output bias; zero maps to zero.
    ix=np.flatnonzero(np.repeat(ok,2))
    if not len(ix):raise ValueError("no fit")
    scale=scales(X,arm,ix,sign)
    a=design(X,arm,scale,sign if arm=="random_direction" else None)[ix]
    y=z[ix]
    # Equal contribution of individual targets and pair difference, normalized by sqrt(2).
    a=np.concatenate([a,(a[::2]-a[1::2])/np.sqrt(2)],0)
    y=np.concatenate([y,(y[::2]-y[1::2])/np.sqrt(2)],0)
    w=a.T@np.linalg.solve(a@a.T+alpha*np.eye(len(a)),y)
    return scale,w
def scores(model,X,arm,z):
    scale,w=model;out=design(X,arm,scale)@w
    return out,np.einsum("piv,pjv->pij",out.reshape(-1,2,z.shape[1]),z.reshape(-1,2,z.shape[1]))
def decisions(s,ok):
    a,b,c,d=s[:,0,0],s[:,0,1],s[:,1,0],s[:,1,1]
    g=np.stack([a-b,d-c,a-c,d-b],1);margin=(a+d-b-c)/2
    strict=ok&(g>1e-6).all(1);win=ok&(margin>1e-6);tie=ok&(np.abs(margin)<=1e-6);wrong=ok&(margin< -1e-6)
    assert np.array_equal(win|tie|wrong,ok)
    return strict,win,tie,wrong,margin
def smoke():
    rng=np.random.default_rng(6700);mp=maps(6701)
    x=rng.normal(size=(43,K,2)).astype(np.float32);m=rng.random((43,K))>.1;x[~m]=0
    y=rng.normal(size=(38,K,2)).astype(np.float32);n=rng.random((38,K))>.2;y[~n]=0
    a,b=match((x,m),(y,n));assert np.array_equal(a[1],b[1]) and len(a[0])==len(b[0])==38
    f=features(*a,mp);r=features(a[0][::-1],a[1][::-1],mp)
    assert np.allclose(f["even"],r["even"],atol=1e-5,rtol=1e-5)
    assert np.allclose(f["odd"],-r["odd"],atol=1e-5,rtol=1e-5)
    assert np.array_equal(f["nuisance"],features(*b,mp)["nuisance"])
    q=features(np.zeros_like(a[0]),a[1],mp);assert all(not q[k].any() for k in ("base","even","odd"))
    ss=features(*control(*a,"static",rng),mp);assert not ss["odd"].any()
    for kind in ("reverse","shuffle","track_shuffle","zero","static"):
        v=control(*a,kind,rng);assert np.array_equal(v[1],a[1])
    X={k:np.stack([f[k],features(*b,mp)[k]]) for k in f};z=np.eye(2);ok=np.array([True])
    for arm in ARMS:
        model=fit_model(X,z,ok,arm,np.array([1.,-1.]),.1);out,s=scores(model,X,arm,z)
        assert np.isfinite(s).all()
        if arm=="nuisance":assert decisions(s,ok)[2].all()
    return {"matched_support":True,"even_invariant":True,"odd_reversal":True,"zero_geometry":True,"static_odd_zero":True,"nuisance_tie":True,"fit_all_arms":True}
if __name__=="__main__": print(smoke())
