"""FIT-calibrated causal displacement baselines. No future clock at inference."""
import numpy as np

H=(1,2,4,8)
LAGS=(1,2,4,8)
L=12
K=104
RIDGE=.001
IRLS=12


def features(x,m,t):
    x=np.asarray(x,dtype=np.float64);m=np.asarray(m,dtype=bool);t=np.asarray(t,dtype=np.float64)
    if x.ndim!=4 or x.shape[1:]!=(L,K,2) or m.shape!=x.shape[:-1] or t.shape!=x.shape[:2]:
        raise ValueError('layout')
    if not np.isfinite(x[m]).all() or not np.isfinite(t).all() or not (np.diff(t,axis=1)>0).all():
        raise ValueError('observations or clock')
    q=np.where(m[...,None],x,0.)[:,:,33:75]
    v=m[:,:,33:75].copy()
    for w in (0,21):v[:,:,w:w+21]&=v[:,:,w:w+1]
    out=[]
    for lag in LAGS:
        dt=t[:,-1]-t[:,-1-lag]
        ok=v[:,-1-lag:].all(1)&(np.diff(t[:,-1-lag:],axis=1)<=.15+1e-6).all(1)[:,None]
        delta=(q[:,-1]-q[:,-1-lag])/dt[:,None,None]/16
        out.append(np.where(ok[...,None],delta.clip(-1.25,1.25),0.))
    wrist=[np.repeat(z[:,[0,21]],21,axis=1) for z in out]
    f=np.stack(out+wrist,-1)
    return np.where(v[:,-1,:,None,None],f,0.)


def weighted_median(x,w):
    if not len(x) or not np.isfinite(w).all() or (w<0).any():raise ValueError('weights')
    order=np.argsort(x,kind='stable');w=w[order];x=x[order]
    return float(x[np.searchsorted(np.cumsum(w),w.sum()/2)]) if w.sum()>0 else 0.


def fit(x,m,t,y,mask):
    f=features(x,m,t)
    if y.shape!=(len(f),len(H),42,2) or mask.shape!=y.shape[:-1] or not np.isfinite(y[mask]).all():raise ValueError('target')
    beta=np.zeros((len(H),2));w=np.zeros((len(H),2,8))
    groups=(np.array([0,21]),np.array([i for i in range(42) if i not in (0,21)]))
    for hi,h in enumerate(H):
        for gi,g in enumerate(groups):
            valid=np.broadcast_to(mask[:,hi,g,None],(len(f),len(g),2))
            X=f[:,g][valid];Y=y[:,hi,g][valid].astype(np.float64)
            if len(Y)<20:raise ValueError('insufficient target support')
            v=X[:,0];nz=np.abs(v)>1e-8
            if nz.any():beta[hi,gi]=np.clip(weighted_median(Y[nz]/v[nz],np.abs(v[nz])),0,h)
            scale=np.sqrt(np.mean(X*X,axis=0)).clip(1e-5)
            A=X/scale;n=len(A);reg=RIDGE*n*np.eye(A.shape[1]);u=np.zeros(A.shape[1]);weights=np.ones(n)
            for _ in range(IRLS):
                u=np.linalg.solve(A.T@(weights[:,None]*A)+reg,A.T@(weights*Y))
                weights=1/np.sqrt((A@u-Y)**2+.001**2);weights/=weights.mean()
            w[hi,gi]=u/scale
    return beta,w


def predict(model,x,m,t,arm):
    f=features(x,m,t);beta,w=model
    group=np.ones(42,dtype=int);group[[0,21]]=0
    if arm=='damped':q=f[...,0][:,None]*beta[:,group][None,:,:,None]
    elif arm=='multilag':q=np.einsum('npcd,hpd->nhpc',f,w[:,group],optimize=True)
    else:raise ValueError('arm')
    if not np.isfinite(q).all():raise ValueError('nonfinite prediction')
    return q.astype(np.float32)


def smoke():
    rng=np.random.default_rng(701203);n=96
    t=np.broadcast_to(np.arange(L,dtype=np.float64)/16,(n,L)).copy()
    x=rng.normal(0,.1,(n,L,K,2)).astype(np.float32);m=np.ones(x.shape[:-1],bool)
    m[::3,3:7,36]=False;m[::5,-1,54]=False;x[~m]=0.
    f=features(x,m,t);mask=np.broadcast_to(m[:,-1,33:75,None].transpose(0,2,1),(n,len(H),42)).copy()
    y=np.stack([f[...,0]*h*.5 for h in H],1).astype(np.float32)
    model=fit(x[:64],m[:64],t[:64],y[:64],mask[:64]);checks=0
    def ck(b):
        nonlocal checks
        assert bool(b);checks+=1
    z=predict(model,x[64:],m[64:],t[64:],'damped');ck(np.max(np.abs(z-y[64:])[mask[64:]])<1e-6)
    ck(np.allclose(model[0],np.array(H)[:,None]*.5,atol=1e-6))
    target=np.stack([f[...,0]*(h*.4)+f[...,2]*(h*.25)-f[...,5]*(h*.1) for h in H],1).astype(np.float32)
    model=fit(x[:64],m[:64],t[:64],target[:64],mask[:64]);z=predict(model,x[64:],m[64:],t[64:],'multilag')
    denom=int(2*mask[64:].sum());mae=float((abs(z-target[64:])*mask[64:,...,None]).sum()/denom)
    persistence=float((abs(target[64:])*mask[64:,...,None]).sum()/denom)
    ck(mae<persistence*.05)
    hidden=x.copy();hidden[~m]=np.nan
    for arm in ('damped','multilag'):
        ck(np.array_equal(predict(model,x,m,t,arm),predict(model,hidden,m,t,arm)))
        ck(not predict(model,np.zeros_like(x),m,t,arm).any())
        ck(not predict(model,x,np.zeros_like(m),t,arm).any())
        ck(np.allclose(predict(model,x,m,t,arm),predict(model,x,m,t+100,arm),atol=1e-6))
    # An intermediate missing joint must break its own displacement edge.
    mm=m.copy();mm[:, -3, 37]=False
    g=features(x,mm,t);ck(not g[:,4,:,2:4].any());ck(np.isfinite(g).all())
    return {'checks':checks,'synthetic_multilag_mae':mae,'synthetic_persistence_mae':persistence,'scope':'synthetic contract, no authentic LSA result'}

if __name__=='__main__':
    import json
    print(json.dumps(smoke(),indent=2))
