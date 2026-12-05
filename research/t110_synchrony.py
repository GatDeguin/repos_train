"""T110: separate manual and nonmanual streams, matched interaction test.
No official test, no source media/text/weights published. Development only."""
import t108_native_event as n
import t106_motif_grounding as old
import t105_pair_grounding as b
import numpy as np
import time, json, hashlib, collections, concurrent.futures, itertools
SEED=110
MODES=n.MODES+("face_shift","face_static","manual_static")
def emit(stage,**kw):print("T110 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)

def acquire(r):
    try:
        req=b.urllib.request.Request(r["pose_url"],headers={"User-Agent":"SLT-LSA-research/T110"})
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
        ids=[p+i for i in (0,11,12,13,14,15,16)]+[l+i for i in range(21)]+[rh+i for i in range(21)]+[f+i for i in (1,33,263,61,291,13,14,152,70,63,105,66,107,336,296,334,293,300,159,145,386,374,78,308,0,17)]
        xy=np.asarray(raw.filled(np.nan)[:,0][:,ids,:2],np.float32)
        m=(conf[:,0][:,ids]>.2)&np.isfinite(xy).all(-1)
        anchor=(xy[:,1]+xy[:,2])/2;scale=np.linalg.norm(xy[:,1]-xy[:,2],axis=-1)
        m &= (m[:,1]&m[:,2]&(scale>1e-5))[:,None]
        xy=np.where(m[...,None],(xy-anchor[:,None])/np.maximum(scale[:,None,None],1e-5),0.)
        xy=np.clip(xy,-8,8)
        return (xy,m,hashlib.sha256(data).hexdigest(),len(data),None,fps)
    except Exception as e:return (None,None,None,0,type(e).__name__,None)


def base(a):
    if a[0] is None:return a
    return (a[0][:,:57],a[1][:,:57],*a[2:])

# Per-frame face expression relative to eye midpoint and interocular scale.
# Preserve head location separately in torso-normalized coordinates.
def streams(x,m,fps):
    h=x[:,:49]; hm=m[:,:49]
    es=b.ei<49; es &= b.ej<49
    ei,ej=b.ei[es],b.ej[es]
    v=np.concatenate((h.reshape(len(h),-1),np.linalg.norm(h[:,ei]-h[:,ej],axis=-1)),1)
    vm=np.concatenate((np.repeat(hm,2,axis=1),hm[:,ei]&hm[:,ej]),1)
    f=x[:,49:];fm=m[:,49:].copy()
    mid=(f[:,1]+f[:,2])/2
    eye=np.linalg.norm(f[:,1]-f[:,2],axis=1)
    ok=fm[:,1]&fm[:,2]&(eye>1e-4)
    fm &= ok[:,None]
    q=np.where(fm[...,None],(f-mid[:,None])/np.maximum(eye[:,None,None],1e-4),0)
    q=np.clip(q,-8,8)
    fv=np.concatenate((q.reshape(len(q),-1),mid,eye[:,None],f[:,0]-mid),1)
    fmask=np.concatenate((np.repeat(fm,2,axis=1),np.repeat(ok[:,None],3,axis=1),np.repeat((ok&fm[:,0])[:,None],2,axis=1)),1)
    fv=np.where(fmask,fv,0)
    return windows(v,vm,fps),windows(fv,fmask,fps)

def windows(v,m,fps):
    v=np.where(m,v,0.)
    dm=m[1:]&m[:-1]
    d=np.where(dm,np.clip((v[1:]-v[:-1])*fps/16,-16,16),0)
    d=np.concatenate((np.zeros_like(v[:1]),d));dm=np.concatenate((np.zeros_like(m[:1]),dm))
    stride=max(1,round(.16*fps));width=max(2,round(.48*fps))
    ends=list(range(stride,len(v)+1,stride))
    if not ends or ends[-1]!=len(v):ends.append(len(v))
    return np.asarray([np.concatenate((b.summary(v[max(0,e-width):e],m[max(0,e-width):e],1),b.summary(d[max(0,e-width):e],dm[max(0,e-width):e],1))) for e in ends])

def raw(a,mode,id):
    x,m,fps=n.transformed(a,mode,id)
    if mode=="face_shift":
        shift=max(1,len(x)//2);x[:,49:]=np.roll(x[:,49:],shift,axis=0);m[:,49:]=np.roll(m[:,49:],shift,axis=0)
    elif mode in ("face_static","manual_static"):
        sl=slice(49,None) if mode=="face_static" else slice(0,49)
        j=int(np.argmax(m[:,sl].sum(1)));x[:,sl]=x[j,sl];m[:,sl]=m[j,sl]
    return streams(x,m,fps)

def fit_projection(z,dim=16):
    a=np.concatenate(z).astype(np.float64)
    scale=np.maximum(np.sqrt(np.mean(a*a,axis=0)),.05)
    rng=np.random.default_rng(SEED)
    return scale,rng.normal(0,1/np.sqrt(a.shape[1]),(a.shape[1],dim))
def project(q,sp):
    return np.tanh(np.clip(q/sp[0],-12,12)@sp[1])
def pool(q):
    clock=np.linspace(-1,1,len(q)) if len(q)>1 else np.zeros(1)
    return np.r_[q.mean(0),(q*clock[:,None]).mean(0),q.std(0)]
def cross(h,f):
    # Local synchronous and one-window lead/lag covariance; learned readout.
    def cv(a,c):
        a=a-a.mean(0);c=c-c.mean(0)
        return (a.T@c/max(1,len(a))).ravel()
    zeros=np.zeros(h.shape[1]*f.shape[1])
    return np.r_[cv(h,f),cv(h[:-1],f[1:]) if len(h)>1 else zeros,cv(h[1:],f[:-1]) if len(h)>1 else zeros]
def representation(z,sp,kind):
    h,f=(project(q,p) for q,p in zip(z,sp))
    if kind=="manual":return pool(h)
    if kind=="face":return pool(f)
    if kind=="additive":return np.r_[pool(h),pool(f)]
    if kind=="interaction":return np.r_[pool(h),pool(f),cross(h,f)]
    raise ValueError(kind)

def clips(groups,bank,mode):
    zz=[]
    for g,pp in groups:
        for i,(a,c) in enumerate(pp):
            aa,cc=pp[(i+1)%len(pp)] if mode=="wrong_video" else (a,c)
            for r in (aa,cc):zz.append(raw(bank[r["id"]],"original" if mode=="wrong_video" else mode,r["id"]))
    return zz
def pairs(z,sp,kind):
    a=np.asarray([representation(q,sp,kind) for q in z]);return a[::2]-a[1::2]
def selftest():
    rng=np.random.default_rng(SEED);x=rng.normal(0,.2,(40,75,2));m=np.ones((40,75),bool)
    z=streams(x,m,25);sp=tuple(fit_projection([q]) for q in z)
    for kind in ("manual","face","additive","interaction"):
        a=representation(z,sp,kind);assert np.isfinite(a).all()
        empty=streams(np.zeros_like(x),np.zeros_like(m),25)
        assert np.count_nonzero(representation(empty,sp,kind))==0
    h=rng.normal(size=(32,16));f=h.copy();f2=np.roll(f,8,axis=0)
    assert not np.allclose(pool(f),pool(f2)) # temporal first moment differs
    assert not np.allclose(cross(h,f),cross(h,f2))
    assert np.allclose(cross(h,f)[:256].reshape(16,16),cross(f,h)[:256].reshape(16,16).T)
    emit("selftest",synthetic=True,finite=True,blank_zero=True,cross_sensitive=True)

def main():
    start=time.perf_counter();selftest();rows=b.cat.read_t();ex=set()
    for seed in (105,106,108,109):
        b.SEED=seed
        prev=b.pair_rows([r for r in rows if r["id"] not in ex],"dev",8)
        ex.update(r["id"] for _,pp in prev for p in pp for r in p)
    b.SEED=106;tr=b.pair_rows(rows,"train",40)
    b.SEED=SEED;dv=b.pair_rows([r for r in rows if r["id"] not in ex],"dev",8)
    chosen=[r for _,pp in tr+dv for p in pp for r in p]
    assert len(chosen)==len({r["id"] for r in chosen}) and not {g for g,_ in tr}&{g for g,_ in dv}
    assert not {r["id"] for _,pp in dv for p in pp for r in p}&ex
    emit("selection",train_pairs=len(n.pairs_flat(tr)),dev_pairs=len(n.pairs_flat(dv)),excluded_dev=len(ex),selection_sha256=b.H("\n".join(r["id"] for r in chosen)),revision=b.cat.SOURCE["lsat"]["revision"],test_acquired=0,signer_certified=False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        bank=dict(zip([r["id"] for r in chosen],pool.map(acquire,chosen)))
    bb={k:base(a) for k,a in bank.items()};fixed={k:n.fixed(a) for k,a in bb.items()}
    def admit(groups):
        return [(g,p) for g,pp in groups if len(p:=[(a,c) for a,c in pp if old.valid(fixed[a["id"]]) and old.valid(fixed[c["id"]])])>=2]
    tr,dv=admit(tr),admit(dv)
    emit("acquisition",selected=len(bank),downloaded=sum(a[0] is not None for a in bank.values()),bytes=sum(a[3] for a in bank.values()),native_frames=sum(len(a[0]) for a in bank.values() if a[0] is not None),errors=dict(collections.Counter(a[4] for a in bank.values() if a[4])),train_pairs=len(n.pairs_flat(tr)),dev_pairs=len(n.pairs_flat(dv)),dev_groups=len(dv),face_coverage=float(np.mean([a[1][:,49:].mean() for a in bank.values() if a[0] is not None])),receipt_sha256=b.H("\n".join(k+":"+str(v[2]) for k,v in sorted(bank.items()))))
    assert len(n.pairs_flat(tr))>=60 and len(dv)>=4
    y=n.text_targets(n.pairs_flat(tr));yd=n.text_targets(n.pairs_flat(dv))
    gg=np.asarray([b.H(g)[:16] for g,a,c in n.pairs_flat(dv)]);allres={}
    def report(name,ss,lat,params,dig):
        strict=ss["original"]>1e-8
        for k in n.MODES[1:]:strict &= ss["original"]>ss[k]+1e-8
        allres[name]=ss
        emit("model",kind=name,parameters=params,weights_sha256=dig,strict=int(strict.sum()),dev={k:dict(old.summarize(v,gg),score_ms=lat[k]) for k,v in ss.items()})
    for kind in ("temporal","nuisance"):
        x,t,g=old.build(tr,fixed,kind,"original",None);sc,w=b.fit(x,t);ss={};lat={}
        for mode in n.MODES:
            st=time.perf_counter();v,t,h=old.build(dv,fixed,kind,mode,None);ss[mode]=old.scores(v,t,sc,w);lat[mode]=1000*(time.perf_counter()-st)
        report(kind,ss,lat,int(w.size),old.digest(w))
    z=[n.local(*n.transformed(bb[r["id"]],"original",r["id"])) for _,a,c in n.pairs_flat(tr) for r in (a,c)]
    proj=n.init_projection(z);P,C,_=n.train([n.encode_local(q,proj) for q in z],y)
    ss={};lat={}
    for mode in n.MODES:
        st=time.perf_counter();a,w=n.pad(n.bank_features(dv,bb,mode,proj));o,_,_=n.forward(a,w,P,C);ss[mode]=np.sum((o[::2]-o[1::2])*yd,1);lat[mode]=1000*(time.perf_counter()-st)
    report("T108_native",ss,lat,int(P.size+C.size),old.digest(np.r_[P.ravel(),C.ravel()]))
    # Strongest T109 original-score reference, same new bank, no source pretraining.
    import t109_transfer as transfer
    z=transfer.bankz(tr,bb,"original",True);sp0=n.init_projection(z)
    P,C=transfer.finetune([n.encode_local(q,sp0) for q in z],y,transfer.initP())
    ss={};lat={}
    for mode in n.MODES:
        st=time.perf_counter();a,w=n.pad([n.encode_local(q,sp0) for q in transfer.bankz(dv,bb,mode,True)]);o,_,_=n.forward(a,w,P,C);ss[mode]=np.sum((o[::2]-o[1::2])*yd,1);lat[mode]=1000*(time.perf_counter()-st)
    report("T109_shared_scratch",ss,lat,int(P.size+C.size),old.digest(np.r_[P.ravel(),C.ravel()]))
    zz=clips(tr,bank,"original");sp=tuple(fit_projection([q[i] for q in zz]) for i in range(2))
    banks={};featms={}
    for mode in MODES:
        st=time.perf_counter();banks[mode]=clips(dv,bank,mode);featms[mode]=1000*(time.perf_counter()-st)
    emit("projection",manual_scale_sha256=old.digest(sp[0][0]),manual_projection_sha256=old.digest(sp[0][1]),face_scale_sha256=old.digest(sp[1][0]),face_projection_sha256=old.digest(sp[1][1]),local_feature_ms=featms)
    for kind in ("manual","face","additive","interaction"):
        x=pairs(zz,sp,kind);sc,w=b.fit(x,y);ss={};lat={}
        for mode in MODES:
            st=time.perf_counter();v=pairs(banks[mode],sp,kind);ss[mode]=old.scores(v,yd,sc,w);lat[mode]=1000*(time.perf_counter()-st)
        report(kind,ss,lat,int(w.size),old.digest(w))
    for ref in ("additive","manual","face","T108_native","T109_shared_scratch","temporal","nuisance"):
        d=(allres["interaction"]["original"]>1e-8).astype(int)-(allres[ref]["original"]>1e-8).astype(int)
        ds=np.array([d[gg==g].sum() for g in sorted(set(gg))])
        emit("contrast",reference=ref,delta=int(ds.sum()),group_deltas=ds.tolist(),one_sided_signflip=float(np.mean([np.dot(ds,s)>=ds.sum() for s in itertools.product((-1,1),repeat=len(ds))])))
    emit("done",promotion=False,test_acquired=0,translation_measured=False,seconds=time.perf_counter()-start,peak_rss_kib=b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss)
if __name__=="__main__":main()
