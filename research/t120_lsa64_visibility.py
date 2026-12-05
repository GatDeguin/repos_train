"""T120: LSA64 TRAIN-only, fixed signer split, no external weights or corpus publication."""
import collections, concurrent.futures, hashlib, json, math, time
import numpy as np
import t109_transfer as src
import t119_centered_support as c
t=c.t
SEED=120
N=48
def emit(stage,**kw):
    print("T120 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def features(x,m):
    # All operations use actual observed coordinates, never hidden values.
    i,j=t.b.ei,t.b.ej
    v=np.concatenate((x.reshape(len(x),-1),np.linalg.norm(x[:,i]-x[:,j],axis=-1)),1)
    mask=np.concatenate((np.repeat(m,2,axis=1),m[:,i]&m[:,j]),1)
    return np.concatenate((np.where(mask,v,0),mask),1).astype(np.float32)
def sampled(q):
    x,m=q[:2]
    ids=np.rint(np.linspace(0,len(x)-1,N)).astype(int)
    return x[ids].copy(),m[ids].copy()
def occlude(m,rng):
    out=m.copy()
    # Joint dropout is temporally consistent; block dropout models partial occlusion.
    out[:,7:49] &= rng.random(42)[None,:] >= .20
    a=int(rng.integers(0,N-8)); side=int(rng.integers(0,2))
    lo=7+21*side;out[a:a+8,lo:lo+21]=False
    # Do not claim invariance when too much evidence is removed.
    if out[:,7:49].sum()<.55*m[:,7:49].sum(): return m.copy()
    return out
def center(q,mean):
    d=len(mean);v=q[:,:d];m=q[:,d:]
    out=np.zeros_like(q);out[:,:d]=np.where(m>0,v-mean,0)
    return out
def prepare(q,mean,scale,kind):
    if kind=="mask_only": return t.lagged(q,scale,"mask")
    return t.lagged(center(q,mean),scale,"motion")
def softmax(o):
    a=np.exp(o-o.max(1,keepdims=True));return a/a.sum(1,keepdims=True)
def fit(clean,aug,y,kind):
    rng=np.random.default_rng(SEED)
    P=rng.normal(0,.07,(clean[0].shape[-1],32)).astype(np.float32)
    C=rng.normal(0,.03,(192,64)).astype(np.float32)
    B=np.zeros(64,np.float32);params=[P,C,B]
    ms=[np.zeros_like(q) for q in params];vs=[np.zeros_like(q) for q in params];step=0
    for ep in range(20):
        for ids in np.array_split(rng.permutation(len(y)),math.ceil(len(y)/24)):
            a,w=t.pad([clean[i] for i in ids]);o,h,p=t.forward(a,w,P,C,B)
            g=softmax(o);g[np.arange(len(ids)),y[ids]]-=1;g/=len(ids)
            gg=t.grads(a,w,P,C,B,g,h,p)
            z,ww=t.pad([aug[ep%4][i] for i in ids] if kind=="centered_visibility_aug" else [clean[i] for i in ids])
            oo,hh,pp=t.forward(z,ww,P,C,B)
            dg=softmax(oo);dg[np.arange(len(ids)),y[ids]]-=1;dg/=len(ids)
            # Both arms have exactly two supervised views and the same updates.
            ga=t.grads(z,ww,P,C,B,dg,hh,pp)
            step+=1
            for q,d,e,m,v in zip(params,gg,ga,ms,vs):
                grad=(d+e)*.5+1e-4*q;m[:]=.9*m+.1*grad;v[:]=.999*v+.001*grad*grad
                q-=.003*m/(1-.9**step)/(np.sqrt(v/(1-.999**step))+1e-8)
    assert all(np.isfinite(q).all() for q in params)
    return params
def duration_fit(x,y):
    # Independently trained non-geometry baseline.
    x=np.log1p(np.asarray(x,dtype=np.float64));mu=x.mean();sd=max(x.std(),.01)
    z=np.column_stack(((x-mu)/sd,((x-mu)/sd)**2,np.ones(len(x))))
    W=np.zeros((3,64))
    for _ in range(500):
        s=softmax(z@W);s[np.arange(len(y)),y]-=1
        W-=.1*(z.T@s/len(y)+.001*W)
    return mu,sd,W
def metrics(o,y,active,signer):
    prob=softmax(o);order=np.argsort(-prob,axis=1,kind="stable")
    pred=order[:,0];hit=(pred==y)&active
    def metric(ix):
        truth=y[ix];p=pred[ix];a=active[ix];correct=hit[ix]
        tp=np.bincount(truth[correct],minlength=64)
        fp=np.bincount(p[a&~correct],minlength=64)
        fn=np.bincount(truth[~correct],minlength=64)
        n=len(ix);present=np.bincount(truth,minlength=64)>0
        return dict(n=n,top1=int(correct.sum()),top3=int(((order[ix,:3]==truth[:,None]).any(1)&a).sum()),top5=int(((order[ix,:5]==truth[:,None]).any(1)&a).sum()),coverage=float(a.mean()),conditional_accuracy=float(correct.sum()/max(1,a.sum())),macro_f1=float(np.mean(2*tp[present]/np.maximum(1,(2*tp+fp+fn)[present]))),per_class=[[int(a),int(b),int(c)] for a,b,c in zip(tp,fp,fn)])
    res=metric(np.arange(len(y)))
    res["per_signer"]={str(s):metric(np.flatnonzero(signer==s)) for s in sorted(set(signer))}
    res["selective"]={str(th):dict(n=int((active&(prob.max(1)>=th)).sum()),correct=int((hit&(prob.max(1)>=th)).sum())) for th in (.5,.8)}
    return res
def selftest():
    rng=np.random.default_rng(SEED)
    x=rng.normal(size=(N,57,2)).astype(np.float32);m=rng.random((N,57))>.2
    q=features(x,m);xx=x.copy();xx[~m]=900
    assert np.array_equal(q,features(xx,m))
    mm=occlude(m,rng);assert not np.any(mm&~m)
    mu=c.train_mean([q]);assert np.all(center(t.template(q,mu),mu)==0)
    assert np.all(center(features(x,np.zeros_like(m)),mu)==0)
    emit("selftest",synthetic=True,hidden_invariance=True,occlusion_subset=True,template_zero=True,blank_zero=True)
def main():
    st=time.perf_counter();selftest()
    rows=[r for r in src.b.cat.read64() if r["split"]=="train"]
    tr=sorted([r for r in rows if r["signer"] in (1,2,3,4) and r["repetition"] in (1,2,3,4,5)],key=lambda r:r["id"])
    va=sorted([r for r in rows if r["signer"] in (5,6) and r["repetition"] in (3,4,5)],key=lambda r:r["id"])
    assert len(tr)==1280 and len(va)==384
    assert not {r["signer"] for r in tr}&{r["signer"] for r in va}
    emit("selection",train=len(tr),validation=len(va),train_signers=[1,2,3,4],validation_signers=[5,6],previous_exposure=True,train_sha256=src.b.H("\n".join(r["id"] for r in tr)),validation_sha256=src.b.H("\n".join(r["id"] for r in va)),official_dev=0,official_test=0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        allq=list(pool.map(src.read64,tr+va))
    emit("acquisition",selected=len(allq),downloaded=sum(h is not None for r,q,e,h,nb in allq),admitted=sum(q is not None for r,q,e,h,nb in allq),bytes=sum(nb for r,q,e,h,nb in allq),errors=dict(collections.Counter(e for r,q,e,h,nb in allq if e)),receipt=src.b.H("\n".join(r["id"]+":"+str(h) for r,q,e,h,nb in allq)))
    train=[(r,q) for r,q,e,h,nb in allq[:len(tr)] if q is not None]
    val=[(r,q) for r,q,e,h,nb in allq[len(tr):] if q is not None]
    if len(train)<900 or len(val)<250 or len({r["class_id"] for r,q in train})<64:
        return emit("blocked",reason="insufficient admitted samples",train=len(train),validation=len(val))
    ty=np.asarray([r["class_id"]-1 for r,q in train]);vy=np.asarray([r["class_id"]-1 for r,q in val]);vs=np.asarray([r["signer"] for r,q in val])
    assert ty.min()==0 and ty.max()==63
    trxy=[sampled(q) for r,q in train];vaxy=[sampled(q) for r,q in val]
    raw=[features(x,m) for x,m in trxy];mean=c.train_mean(raw)
    sc=t.scale_fit([center(q,mean) for q in raw]);ms=t.scale_fit(raw)
    clean=[prepare(q,mean,sc,"centered_clean") for q in raw]
    masks=[prepare(q,mean,ms,"mask_only") for q in raw]
    rng=np.random.default_rng(SEED+1)
    aug=[[prepare(features(x,occlude(m,rng)),mean,sc,"centered_clean") for x,m in trxy] for _ in range(4)]
    weights={}
    for kind in ("centered_clean","centered_visibility_aug","mask_only"):
        weights[kind]=fit(masks if kind=="mask_only" else clean,aug,ty,kind)
        emit("fit",kind=kind,params=sum(q.size for q in weights[kind]),weights_sha256=digest(np.concatenate([q.ravel() for q in weights[kind]])))
    dm,ds,dw=duration_fit([len(q[0]) for r,q in train],ty)
    durations=np.log1p([len(q[0]) for r,q in val]);z=(durations-dm)/ds
    emit("evaluation",kind="duration_only",mode="original",metrics=metrics(np.column_stack((z,z*z,np.ones(len(z))))@dw,vy,np.ones(len(vy),bool),vs))
    for mode in ("original","occlusion","static","shuffle","reverse","blank","mask_only","training_mean_geometry","unrelated_train_geometry"):
        st2=time.perf_counter();seq=[]
        for (r,_),(x,m) in zip(val,vaxy):
            rr=np.random.default_rng(int(src.b.H("T120:"+r["id"])[:8],16))
            q=features(x,m)
            if mode=="occlusion":q=features(x,occlude(m,rr))
            elif mode=="static":q=np.repeat(q[N//2:N//2+1],N,axis=0)
            elif mode=="shuffle":q=q[rr.permutation(N)]
            elif mode=="reverse":q=q[::-1].copy()
            elif mode=="blank":q=np.zeros_like(q)
            elif mode=="mask_only":q=t.template(q,mean) # centered zero, support exactly preserved
            elif mode=="training_mean_geometry":q=t.template(q,mean)
            elif mode=="unrelated_train_geometry":q=c.donor(q,raw[int(rr.integers(len(raw)))],mean)
            seq.append(q)
        feat_ms=(time.perf_counter()-st2)*1000
        for kind,par in weights.items():
            st3=time.perf_counter()
            inp=[prepare(q,mean,ms if kind=="mask_only" else sc,kind) for q in seq]
            out=[]
            for i in range(0,len(inp),32):
                a,w=t.pad(inp[i:i+32]);out.append(t.forward(a,w,*par)[0])
            o=np.concatenate(out);active=np.asarray([np.any(q!=0) for q in inp])
            emit("evaluation",kind=kind,mode=mode,metrics=metrics(o,vy,active,vs),feature_and_score_ms=feat_ms+1000*(time.perf_counter()-st3))
    emit("done",seconds=time.perf_counter()-st,peak_rss_kib=src.b.resource.getrusage(src.b.resource.RUSAGE_SELF).ru_maxrss,promotion=False,translation_measured=False,official_test=0)
if __name__=="__main__":main()
