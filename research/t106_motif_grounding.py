"""T106 research only: local recurrent geometry motifs, no test acquisition.
Each clip is encoded alone. Controls transform complete frames, including masks.
Train-only codebook; historical T105 dev clip IDs excluded from new panel.
"""
import t105_pair_grounding as b
import numpy as np
import hashlib, json, time, collections, concurrent.futures, itertools
SEED=106; K=32; W=5
MODES=("original","static","shuffle","reverse","blank","mask_only","wrong_video")
def emit(stage,**kw):
    print("T106 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def valid(a):
    return a[0] is not None and int(a[1][:,7:49].sum())>=b.T*6
def control(a,mode,identifier):
    x,m=a[:2]
    rng=np.random.default_rng(int(b.H(str(SEED)+identifier)[:8],16))
    if mode=="static":
        j=int(np.argmax(m[:,7:49].sum(1)))
        idx=np.full(b.T,j)
    elif mode=="reverse":idx=np.arange(b.T)[::-1]
    elif mode=="shuffle":idx=rng.permutation(b.T)
    else:idx=np.arange(b.T)
    x=x[idx].copy();m=m[idx].copy()
    if mode in ("blank","mask_only"):x[:]=0
    if mode=="blank":m[:]=False
    return x,m
def windows(x,m):
    mm=m[:,b.ei]&m[:,b.ej]
    dist=np.linalg.norm(x[:,b.ei]-x[:,b.ej],axis=-1)
    v=np.concatenate((x.reshape(b.T,-1),dist),1)
    mask=np.concatenate((np.repeat(m,2,axis=1),mm),1)
    result=[]
    for i in range(0,b.T-W+1,2):
        a=v[i:i+W];q=mask[i:i+W]
        d=a[1:]-a[:-1];dm=q[1:]&q[:-1]
        result.append(np.concatenate((b.summary(a,q,1),b.summary(d,dm,1))))
    return np.asarray(result,np.float32)
def fit_codebook(train):
    z=np.concatenate(train)
    scale=np.maximum(np.sqrt(np.mean(z*z,axis=0)),.05)
    z=z/scale/np.sqrt(z.shape[1])
    rng=np.random.default_rng(SEED)
    centers=z[rng.choice(len(z),K,replace=False)].copy()
    for _ in range(20):
        d=((z*z).sum(1)[:,None]+(centers*centers).sum(1)[None,:]-2*z@centers.T)
        labels=d.argmin(1)
        for k in range(K):
            if np.any(labels==k):centers[k]=z[labels==k].mean(0)
    return scale,centers
def motif(z,scale,c):
    z=z/scale/np.sqrt(z.shape[1])
    d=np.maximum(0,(z*z).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*z@c.T)
    p=np.exp(-8*(d-d.min(1,keepdims=True)));p/=p.sum(1,keepdims=True)
    return np.concatenate([p.mean(0),*(q.mean(0) for q in np.array_split(p,3)),(p[:-1].T@p[1:]/(len(p)-1)).ravel()])
def rep(r,a,kind,mode,cb):
    x,m=control(a,mode,r["id"])
    if kind=="nuisance":
        # Includes visibility over time, raw duration and recording position.
        # Recording position is a diagnostic only, not deployable metadata.
        return np.concatenate([m.mean(0),*(q.mean(0) for q in np.array_split(m,4)),[np.log(b.duration(r)),float(r["start"])/600]])
    if kind=="motif":return motif(windows(x,m),*cb)
    return b.features(x,m,kind)
def build(groups,bank,kind,mode,cb):
    xx=[]; yy=[]; gg=[]
    for g,pairs in groups:
        for i,(a,c) in enumerate(pairs):
            aa,cc=bank[a["id"]],bank[c["id"]]
            if mode=="wrong_video":
                # Swap complete clips from a different pair in same recording.
                j=(i+1)%len(pairs); a2,c2=pairs[j]
                aa,cc=bank[a2["id"]],bank[c2["id"]]
            xx.append(rep(a,aa,kind,mode,cb)-rep(c,cc,kind,mode,cb))
            yy.append(b.textvec(a["text"])-b.textvec(c["text"]));gg.append(b.H(g)[:16])
    return np.array(xx),np.array(yy),np.array(gg)
def scores(x,y,scale,w):
    return np.sum(((x/scale/np.sqrt(x.shape[1]))@w)*y,1)
def summarize(s,g):
    def count(t):return dict(n=len(t),win=int((t>1e-8).sum()),tie=int((abs(t)<=1e-8).sum()),loss=int((t< -1e-8).sum()),margin=float(t.mean()))
    return dict(**count(s),groups={k:count(s[g==k]) for k in sorted(set(g))})
def main():
    start=time.perf_counter()
    rows=b.cat.read_t()
    old=b.pair_rows(rows,"dev",8)
    excluded={r["id"] for _,pp in old for p in pp for r in p}
    b.SEED=SEED
    train=b.pair_rows(rows,"train",40)
    dev=b.pair_rows([r for r in rows if r["id"] not in excluded],"dev",8)
    assert not {g for g,_ in train}&{g for g,_ in dev}
    selected=[r for _,pp in train+dev for p in pp for r in p]
    assert len(selected)==len({r["id"] for r in selected})
    assert not {r["id"] for _,pp in dev for p in pp for r in p}&excluded
    emit("selection",train_groups=len(train),dev_groups=len(dev),train_pairs=sum(len(p) for _,p in train),dev_pairs=sum(len(p) for _,p in dev),excluded_t105_dev=len(excluded),selection_sha256=b.H("\n".join(r["id"] for r in selected)),revision=b.cat.SOURCE["lsat"]["revision"],test_acquired=0,signer_certified=False)
    bank={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(b.acquire,r):r["id"] for r in selected}
        for f in concurrent.futures.as_completed(futures):bank[futures[f]]=f.result()
    def admit(groups):
        out=[]
        for g,pp in groups:
            p=[(a,c) for a,c in pp if valid(bank[a["id"]]) and valid(bank[c["id"]])]
            if len(p)>=2:out.append((g,p))
        return out
    train,dev=admit(train),admit(dev)
    emit("acquisition",selected=len(bank),downloaded=sum(a[0] is not None for a in bank.values()),bytes=sum(a[3] for a in bank.values()),errors=dict(collections.Counter(a[4] for a in bank.values() if a[4])),train_pairs=sum(len(p) for _,p in train),dev_pairs=sum(len(p) for _,p in dev),receipt_sha256=b.H("\n".join(k+":"+str(v[2]) for k,v in sorted(bank.items()))))
    assert sum(len(p) for _,p in train)>=60 and len(dev)>=4
    cb=fit_codebook([windows(*bank[r["id"]][:2]) for _,pp in train for p in pp for r in p])
    emit("codebook",k=K,window=W,scale_sha256=digest(cb[0]),centers_sha256=digest(cb[1]))
    allres={}
    for kind in ("bag","temporal","nuisance","motif"):
        x,y,g=build(train,bank,kind,"original",cb);scale,w=b.fit(x,y)
        res={};ss={}
        for mode in MODES:
            st=time.perf_counter()
            v,t,h=build(dev,bank,kind,mode,cb)
            s=scores(v,t,scale,w)
            res[mode]=summarize(s,h);res[mode]["feature_and_score_ms"]=1000*(time.perf_counter()-st);ss[mode]=s
        strict=(ss["original"]>1e-8)
        for mode in ("static","shuffle","reverse","blank","mask_only","wrong_video"):
            strict &= ss["original"]>ss[mode]+1e-8
        emit("model",kind=kind,parameters=int(w.size),weights_sha256=digest(w),dev=res,strict=int(strict.sum()))
        allres[kind]=ss
    # paired cluster sign-flip for motif vs temporal, descriptive on dev.
    h=build(dev,bank,"bag","original",cb)[2]
    diff=(allres["motif"]["original"]>1e-8).astype(int)-(allres["temporal"]["original"]>1e-8).astype(int)
    ds=np.array([diff[h==k].sum() for k in sorted(set(h))])
    p=float(np.mean([np.dot(ds,s)>=ds.sum() for s in itertools.product((-1,1),repeat=len(ds))]))
    emit("done",paired_delta=int(ds.sum()),group_deltas=ds.tolist(),cluster_signflip_one_sided=p,seconds=time.perf_counter()-start,peak_rss_kib=b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss,promotion=False,test_acquired=0,translation_measured=False)
if __name__=="__main__":main()
