"""T108: weakly supervised native-rate local motion encoder. No test or corpus publication."""
import t105_pair_grounding as b
import t106_motif_grounding as old
import t107_stable_motif as stable
import numpy as np
import hashlib,json,time,collections,concurrent.futures,itertools,math
SEED=108
MODES=("original","static","shuffle","reverse","blank","mask_only","wrong_video")
def emit(stage,**kw):
    print("T108 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)

def acquire(r):
    try:
        req=b.urllib.request.Request(r["pose_url"],headers={"User-Agent":"SLT-LSA-research/T108"})
        with b.urllib.request.urlopen(req,timeout=18) as f: data=f.read(12_000_001)
        if not 0<len(data)<=12_000_000: raise ValueError("bytes")
        pose=b.Pose.read(data); raw=np.ma.asarray(pose.body.data); conf=np.asarray(pose.body.confidence)
        fps=float(pose.body.fps)
        if not 1<=fps<=120 or raw.ndim!=4 or raw.shape[1]!=1 or raw.shape[-1]<2 or conf.shape!=raw.shape[:3]:raise ValueError("shape/fps")
        if not 4<=len(raw)<=1800:raise ValueError("frames")
        components={}; offset=0
        for c in pose.header.components:
            components[c.name.upper()]=(offset,len(c.points));offset+=len(c.points)
        if offset!=raw.shape[2]:raise ValueError("header")
        def comp(key,n):
            match=[v for k,v in components.items() if key in k and v[1]==n]
            if len(match)!=1:raise ValueError("component")
            return match[0][0]
        p,l,rh=comp("POSE",33),comp("LEFT",21),comp("RIGHT",21)
        ff=[v for k,v in components.items() if "FACE" in k and v[1]>=468]
        if len(ff)!=1:raise ValueError("face")
        f=ff[0][0]
        ids=[p+i for i in (0,11,12,13,14,15,16)]+[l+i for i in range(21)]+[rh+i for i in range(21)]+[f+i for i in (1,33,263,61,291,13,14,152)]
        xy=np.asarray(raw.filled(np.nan)[:,0][:,ids,:2],np.float32)
        m=(conf[:,0][:,ids]>.2)&np.isfinite(xy).all(-1)
        anchor=(xy[:,1]+xy[:,2])/2;scale=np.linalg.norm(xy[:,1]-xy[:,2],axis=-1)
        m &= (m[:,1]&m[:,2]&(scale>1e-5))[:,None]
        xy=np.where(m[...,None],(xy-anchor[:,None])/np.maximum(scale[:,None,None],1e-5),0.)
        xy=np.clip(xy,-8,8)
        return (xy,m,hashlib.sha256(data).hexdigest(),len(data),None,fps)
    except Exception as e:return (None,None,None,0,type(e).__name__,None)

def fixed(a):
    if a[0] is None:return a[:5]
    idx=np.rint(np.linspace(0,len(a[0])-1,b.T)).astype(int)
    return (a[0][idx],a[1][idx],*a[2:5])

def transformed(a,mode,identifier):
    x,m=a[:2]; n=len(x)
    if mode=="static": idx=np.full(n,int(np.argmax(m[:,7:49].sum(1))))
    elif mode=="reverse":idx=np.arange(n)[::-1]
    elif mode=="shuffle":idx=np.random.default_rng(int(b.H(str(SEED)+identifier)[:8],16)).permutation(n)
    else:idx=np.arange(n)
    x=x[idx].copy();m=m[idx].copy()
    if mode in ("blank","mask_only"):x[:]=0
    if mode=="blank":m[:]=False
    return x,m,a[5]

def local(x,m,fps):
    # Every source frame enters a causal trailing window; no clip-wide interpolation.
    # Fixed physical scales; adjacent valid endpoints only for derivatives.
    mm=m[:,b.ei]&m[:,b.ej]
    v=np.concatenate((x.reshape(len(x),-1),np.linalg.norm(x[:,b.ei]-x[:,b.ej],axis=-1)),1)
    mask=np.concatenate((np.repeat(m,2,axis=1),mm),1)
    d=np.clip((v[1:]-v[:-1])*fps/16.,-16,16);dm=mask[1:]&mask[:-1]
    d=np.concatenate((np.zeros_like(v[:1]),d));dm=np.concatenate((np.zeros_like(mask[:1]),dm))
    stride=max(1,round(.16*fps));width=max(2,round(.48*fps))
    ends=list(range(stride,len(x)+1,stride))
    if not ends or ends[-1]!=len(x):ends.append(len(x))
    z=[]
    for end in ends:
        i=max(0,end-width)
        z.append(np.concatenate((b.summary(v[i:end],mask[i:end],1),b.summary(d[i:end],dm[i:end],1))))
    return np.asarray(z,np.float32)

def init_projection(z):
    a=np.concatenate(z).astype(np.float64)
    scale=np.maximum(np.sqrt(np.mean(a*a,axis=0)),.05)
    rng=np.random.default_rng(SEED)
    proj=rng.normal(0,1/np.sqrt(a.shape[1]),(a.shape[1],96))
    return scale,proj

def encode_local(z,sp):
    return np.clip(z/sp[0],-12,12)@sp[1]

def pad(z):
    n=max(map(len,z)); a=np.zeros((len(z),n,z[0].shape[1]),np.float32)
    w=np.zeros((len(z),n,2),np.float32)
    for i,q in enumerate(z):
        k=len(q); a[i,:k]=q;w[i,:k,0]=1/k
        w[i,:k,1]=np.linspace(-1,1,k)/k if k>1 else 0
    return a,w

def forward(a,w,P,C):
    h=np.tanh(a@P)
    pool=np.einsum("bth,btk->bkh",h,w).reshape(len(a),-1)
    return pool@C,h,pool

def train(z,y):
    # Two clips per pair. Trainable local latent units and order-sensitive pooling.
    a,w=pad(z); rng=np.random.default_rng(SEED)
    P=rng.normal(0,.12,(a.shape[-1],32)).astype(np.float32)
    C=rng.normal(0,.03,(64,y.shape[1])).astype(np.float32)
    params=[P,C]; moments=[np.zeros_like(p) for p in params]; variances=[np.zeros_like(p) for p in params]
    step=0;last=0.
    for epoch in range(30):
        for ids in np.array_split(rng.permutation(len(y)),math.ceil(len(y)/16)):
            j=np.column_stack((2*ids,2*ids+1)).ravel(); aa,ww=a[j],w[j]
            o,h,pool=forward(aa,ww,P,C)
            dif=o[::2]-o[1::2]; err=dif-y[ids];last=float(np.mean(err*err))
            grad=np.empty_like(o);grad[::2]=2*err/err.size;grad[1::2]=-grad[::2]
            gC=pool.T@grad+1e-4*C
            gp=(grad@C.T).reshape(len(j),2,32)
            gh=np.einsum("bkh,btk->bth",gp,ww)*(1-h*h)
            gP=aa.reshape(-1,aa.shape[-1]).T@gh.reshape(-1,32)+1e-4*P
            step+=1
            for p,g,m,v in zip(params,[gP,gC],moments,variances):
                m[:]=.9*m+.1*g;v[:]=.999*v+.001*g*g
                p-=.003*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    assert all(np.isfinite(p).all() for p in params)
    return P,C,last

def pairs_flat(groups):return [(g,a,c) for g,pp in groups for a,c in pp]
def text_targets(pairs):return np.asarray([b.textvec(a["text"])-b.textvec(c["text"]) for g,a,c in pairs],np.float32)
def bank_features(groups,bank,mode,sp):
    zz=[]
    for g,pp in groups:
        for i,(a,c) in enumerate(pp):
            a2,c2=pp[(i+1)%len(pp)] if mode=="wrong_video" else (a,c)
            for r,s in ((a,a2),(c,c2)):
                zz.append(encode_local(local(*transformed(bank[s["id"]],mode,r["id"])),sp))
    return zz

def selftest():
    rng=np.random.default_rng(SEED);x=rng.normal(0,.3,(37,57,2)).astype(np.float32);m=np.ones((37,57),bool)
    a=local(x,m,25);rev=local(x[::-1],m[::-1],25)
    assert len(a)==10 and not np.allclose(a,rev)
    # Append unseen future: completed trailing windows must not change.
    xx=np.concatenate((x,x[:12]));mm=np.concatenate((m,m[:12]))
    assert np.array_equal(a[:-1],local(xx,mm,25)[:len(a)-1])
    blank=local(np.zeros_like(x),np.zeros_like(m),25);assert np.count_nonzero(blank)==0
    sp=init_projection([a,rev]);z=[encode_local(q,sp) for q in [a,rev]*4]
    y=np.ones((4,256),np.float32)*.01
    P,C,loss=train(z,y)
    zz,w=pad(z);out,_,_=forward(zz,w,P,C)
    assert out.shape==(8,256) and np.isfinite(out).all()
    emit("selftest",native_frames=37,windows=len(a),causal_prefix=True,blank_zero=True,reverse_sensitive=True,finite_fit=True,synthetic=True)

def main():
    st=time.perf_counter();selftest();rows=b.cat.read_t()
    b.SEED=105;d1=b.pair_rows(rows,"dev",8)
    ex1={r["id"] for _,pp in d1 for p in pp for r in p}
    b.SEED=106;d2=b.pair_rows([r for r in rows if r["id"] not in ex1],"dev",8)
    ex=ex1|{r["id"] for _,pp in d2 for p in pp for r in p}
    tr=b.pair_rows(rows,"train",40)
    b.SEED=108;dv=b.pair_rows([r for r in rows if r["id"] not in ex],"dev",8)
    selected=[r for _,pp in tr+dv for p in pp for r in p]
    assert len(selected)==len({r["id"] for r in selected}) and not {g for g,_ in tr}&{g for g,_ in dv}
    assert not {r["id"] for _,pp in dv for p in pp for r in p}&ex
    emit("selection",train_pairs=len(pairs_flat(tr)),dev_pairs=len(pairs_flat(dv)),excluded_dev=len(ex),selection_sha256=b.H("\n".join(r["id"] for r in selected)),revision=b.cat.SOURCE["lsat"]["revision"],test_acquired=0,signer_certified=False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        bank=dict(zip([r["id"] for r in selected],pool.map(acquire,selected)))
    fx={k:fixed(a) for k,a in bank.items()}
    def admit(groups):
        out=[]
        for g,pp in groups:
            p=[(a,c) for a,c in pp if old.valid(fx[a["id"]]) and old.valid(fx[c["id"]])]
            if len(p)>=2:out.append((g,p))
        return out
    tr,dv=admit(tr),admit(dv)
    emit("acquisition",downloaded=sum(a[0] is not None for a in bank.values()),selected=len(bank),bytes=sum(a[3] for a in bank.values()),native_frames=sum(len(a[0]) for a in bank.values() if a[0] is not None),fps_counts=dict(collections.Counter(str(a[5]) for a in bank.values() if a[5])),errors=dict(collections.Counter(a[4] for a in bank.values() if a[4])),train_pairs=len(pairs_flat(tr)),dev_pairs=len(pairs_flat(dv)),train_groups=len(tr),dev_groups=len(dv),receipt_sha256=b.H("\n".join(k+":"+str(v[2]) for k,v in sorted(bank.items()))))
    assert len(pairs_flat(tr))>=60 and len(dv)>=4
    cb=stable.fit_codebook([old.windows(*fx[r["id"]][:2]) for _,pp in tr for p in pp for r in p])
    old.motif=stable.motif
    allres={}
    def report(kind,ss,lat,params,dig):
        h=np.asarray([b.H(g)[:16] for g,a,c in pairs_flat(dv)])
        strict=ss["original"]>1e-8
        for mode in MODES[1:]:strict &= ss["original"]>ss[mode]+1e-8
        emit("model",kind=kind,parameters=params,weights_sha256=dig,strict=int(strict.sum()),dev={k:dict(old.summarize(v,h),feature_and_score_ms=lat[k]) for k,v in ss.items()})
        allres[kind]=ss
    for kind in ("bag","temporal","nuisance","motif"):
        x,y,g=old.build(tr,fx,kind,"original",cb);sc,w=b.fit(x,y);ss={};lat={}
        for mode in MODES:
            t=time.perf_counter();v,y,h=old.build(dv,fx,kind,mode,cb);ss[mode]=old.scores(v,y,sc,w);lat[mode]=1000*(time.perf_counter()-t)
        report(kind,ss,lat,int(w.size),old.digest(w))
    z=[local(*transformed(bank[r["id"]],"original",r["id"])) for _,a,c in pairs_flat(tr) for r in (a,c)]
    sp=init_projection(z);P,C,loss=train([encode_local(q,sp) for q in z],text_targets(pairs_flat(tr)))
    emit("native_fit",loss_last_batch=loss,scale_sha256=old.digest(sp[0]),projection_sha256=old.digest(sp[1]),epochs=30)
    ss={};lat={};y=text_targets(pairs_flat(dv))
    for mode in MODES:
        t=time.perf_counter();a,w=pad(bank_features(dv,bank,mode,sp));o,_,_=forward(a,w,P,C)
        ss[mode]=np.sum((o[::2]-o[1::2])*y,1);lat[mode]=1000*(time.perf_counter()-t)
    report("native_event",ss,lat,int(P.size+C.size),hashlib.sha256(P.tobytes()+C.tobytes()).hexdigest())
    h=np.asarray([b.H(g)[:16] for g,a,c in pairs_flat(dv)])
    diff=(ss["original"]>1e-8).astype(int)-(allres["temporal"]["original"]>1e-8).astype(int)
    ds=np.asarray([diff[h==k].sum() for k in sorted(set(h))]);p=float(np.mean([np.dot(ds,s)>=ds.sum() for s in itertools.product((-1,1),repeat=len(ds))]))
    emit("done",paired_delta=int(ds.sum()),group_deltas=ds.tolist(),cluster_signflip_one_sided=p,seconds=time.perf_counter()-st,peak_rss_kib=b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss,promotion=False,test_acquired=0,translation_measured=False)
if __name__=="__main__":main()
