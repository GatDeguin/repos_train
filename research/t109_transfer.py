"""T109: source-to-target transfer, research only. No official test or corpus/weights upload."""
import t108_native_event as n
import t106_motif_grounding as old
import t105_pair_grounding as b
import numpy as np
import io, hashlib, collections, concurrent.futures, time, json, math, itertools
SEED=109
def emit(stage,**kw): print("T109 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)

def map64(raw):
    # Upstream: pose 0:33, reported Right 33:54, Left 54:75.
    # Resolve assignment from pose wrists, not from a mirror assumption.
    raw=np.asarray(raw,np.float64).reshape(-1,75,3)
    xy=raw[:,:,:2]; valid=np.isfinite(raw).all(2)
    for lo,hi in ((0,33),(33,54),(54,75)):
        valid[:,lo:hi] &= np.any(raw[:,lo:hi]!=0,axis=(1,2))[:,None]
    anchor=(xy[:,11]+xy[:,12])/2; scale=np.linalg.norm(xy[:,11]-xy[:,12],axis=1)
    ok=valid[:,11]&valid[:,12]&(scale>1e-5)
    # Cost across observed hand wrists versus both observed pose wrists.
    dd=[]; ss=[]
    for hand,wp in ((33,16),(54,15)):
        mask=ok&valid[:,hand]&valid[:,15]&valid[:,16]
        if mask.any():
            dd.extend((np.linalg.norm(xy[mask,hand]-xy[mask,wp],axis=1)/scale[mask]).tolist())
            ss.extend((np.linalg.norm(xy[mask,hand]-xy[mask,31-wp],axis=1)/scale[mask]).tolist())
    if len(dd)<8:return None,"few_wrist_observations"
    d,s=np.median(dd),np.median(ss)
    if min(d,s)>.7 or max(d,s)<1.2*max(min(d,s),.02):return None,"ambiguous_wrist_assignment"
    if d<s: left,right=54,33; mode="reported"
    else:left,right=33,54;mode="swapped"
    ids=[0,11,12,13,14,15,16]+list(range(left,left+21))+list(range(right,right+21))
    m=valid[:,ids]&ok[:,None]
    x=np.where(m[:,:,None],(xy[:,ids]-anchor[:,None])/np.maximum(scale[:,None,None],1e-5),0.)
    x=np.clip(x,-8,8)
    if m[:,7:49].sum()<len(x)*6:return None,"few_hands"
    return (np.pad(x,((0,0),(0,8),(0,0))).astype(np.float32),np.pad(m,((0,0),(0,8))),mode),None

def read64(r):
    try:
        data=b.cat.get(r["pose_url"],4*1024*1024);b.cat.check_data(r,"pose",data)
        a=np.load(io.BytesIO(data),allow_pickle=False)
        if a.ndim!=2 or a.shape[1]!=225 or len(a)!=r["n_frames"] or not 4<=len(a)<=1800:raise ValueError("shape")
        q,error=map64(a)
        return (r,q,error,hashlib.sha256(data).hexdigest(),len(data))
    except Exception as e:return (r,None,type(e).__name__,None,0)

def shared(a):
    x,m=a[:2];x=x.copy();m=m.copy();x[:,49:]=0;m[:,49:]=False
    return (x,m,*a[2:])

def clip_features(bank,r,mode="original",common=True):
    a=bank[r["id"]]
    if common:a=shared(a)
    x,m,fps=n.transformed(a,mode,r["id"])
    # No verified LSA64 FPS in metadata: use same frame-index scale in both domains.
    return n.local(x,m,30. if common else fps)

def bankz(groups,bank,mode,common):
    zz=[]
    for g,pp in groups:
        for i,(a,c) in enumerate(pp):
            aa,cc=pp[(i+1)%len(pp)] if mode=="wrong_video" else (a,c)
            for r in (aa,cc):zz.append(clip_features(bank,r,"original" if mode=="wrong_video" else mode,common))
    return zz

def adam(params,grads,state,step):
    for p,g,(m,v) in zip(params,grads,state):
        m[:]=.9*m+.1*g;v[:]=.999*v+.001*g*g
        p-=.003*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)

def state(params):return [(np.zeros_like(p),np.zeros_like(p)) for p in params]
def initP(seed=SEED):return np.random.default_rng(seed).normal(0,.12,(96,32)).astype(np.float32)
def pretrain(z,y,P0):
    a,w=n.pad(z);P=P0.copy();rng=np.random.default_rng(SEED)
    C=rng.normal(0,.03,(64,64)).astype(np.float32);params=[P,C];st=state(params);step=0
    for ep in range(20):
        for ix in np.array_split(rng.permutation(len(y)),math.ceil(len(y)/32)):
            aa,ww=a[ix],w[ix];o,h,p=n.forward(aa,ww,P,C)
            s=np.exp(o-o.max(1,keepdims=True));s/=s.sum(1,keepdims=True)
            s[np.arange(len(ix)),y[ix]]-=1;s/=len(ix)
            gC=p.T@s+1e-4*C
            gh=np.einsum("bkh,btk->bth",(s@C.T).reshape(len(ix),2,32),ww)*(1-h*h)
            gP=aa.reshape(-1,96).T@gh.reshape(-1,32)+1e-4*P
            step+=1;adam(params,[gP,gC],st,step)
    out,_,_=n.forward(a,w,P,C)
    assert np.isfinite(out).all()
    return P,int((out.argmax(1)==y).sum())

def finetune(z,y,P0):
    a,w=n.pad(z);P=P0.copy();rng=np.random.default_rng(SEED)
    C=rng.normal(0,.03,(64,y.shape[1])).astype(np.float32);params=[P,C];st=state(params);step=0
    for ep in range(30):
        for ids in np.array_split(rng.permutation(len(y)),math.ceil(len(y)/16)):
            j=np.column_stack((2*ids,2*ids+1)).ravel();aa,ww=a[j],w[j]
            o,h,p=n.forward(aa,ww,P,C);err=o[::2]-o[1::2]-y[ids]
            grad=np.empty_like(o);grad[::2]=2*err/err.size;grad[1::2]=-grad[::2]
            gC=p.T@grad+1e-4*C
            gh=np.einsum("bkh,btk->bth",(grad@C.T).reshape(len(j),2,32),ww)*(1-h*h)
            gP=aa.reshape(-1,96).T@gh.reshape(-1,32)+1e-4*P
            step+=1;adam(params,[gP,gC],st,step)
    assert np.isfinite(P).all() and np.isfinite(C).all()
    return P,C

def selftest():
    a=np.ones((20,75,3))*.2
    a[:,11,:2]=[.3,.3];a[:,12,:2]=[.7,.3]
    a[:,15,:2]=[.2,.5];a[:,16,:2]=[.8,.5]
    a[:,33,:2]=a[:,16,:2];a[:,54,:2]=a[:,15,:2]
    q,e=map64(a);assert e is None and q[2]=="reported"
    aa=a.copy();aa[:,33:54]=a[:,54:75];aa[:,54:75]=a[:,33:54]
    z,e=map64(aa);assert e is None and z[2]=="swapped" and np.array_equal(q[0],z[0])
    a[:,33,:2]=a[:,54,:2]=[.5,.5];assert map64(a)[0] is None
    rng=np.random.default_rng(SEED);z=[rng.normal(size=(4,96)).astype(np.float32) for _ in range(8)]
    p,k=pretrain(z,np.arange(8),initP())
    x,c=finetune(z,np.ones((4,256),np.float32)*.01,p)
    assert x.shape==(96,32) and c.shape==(64,256)
    emit("selftest",synthetic=True,swap_invariant=True,ambiguous_abstention=True,finite_gradient=True)

def main():
    start=time.perf_counter();selftest();rows=b.cat.read_t()
    ex=set()
    for seed in (105,106,108):
        b.SEED=seed
        prev=b.pair_rows([r for r in rows if r["id"] not in ex],"dev",8)
        ex.update(r["id"] for _,pp in prev for p in pp for r in p)
    b.SEED=106;tr=b.pair_rows(rows,"train",40)
    b.SEED=109;dv=b.pair_rows([r for r in rows if r["id"] not in ex],"dev",8)
    chosen=[r for _,pp in tr+dv for p in pp for r in p]
    assert len(chosen)==len({r["id"] for r in chosen}) and not {g for g,_ in tr}&{g for g,_ in dv}
    assert not {r["id"] for _,pp in dv for p in pp for r in p}&ex
    sr=[r for r in b.cat.read64() if r["split"]=="train" and r["repetition"] in (1,2)]
    assert len(sr)==768 and {r["signer"] for r in sr}==set(range(1,7))
    emit("selection",target_train=len(n.pairs_flat(tr)),target_dev=len(n.pairs_flat(dv)),excluded_dev=len(ex),target_hash=b.H("\n".join(r["id"] for r in chosen)),source_hash=b.H("\n".join(r["id"] for r in sr)),source_n=len(sr),source_signers=list(range(1,7)),test_acquired=0,signer_certified_target=False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        bank=dict(zip([r["id"] for r in chosen],pool.map(n.acquire,chosen)))
        src=list(pool.map(read64,sr))
    fixed={k:n.fixed(a) for k,a in bank.items()}
    def admit(groups):
        return [(g,p) for g,pp in groups if len(p:=[(a,c) for a,c in pp if old.valid(fixed[a["id"]]) and old.valid(fixed[c["id"]])])>=2]
    tr,dv=admit(tr),admit(dv)
    src_ok=[(r,q) for r,q,e,h,nb in src if q is not None]
    emit("acquisition",target_ok=sum(a[0] is not None for a in bank.values()),target_n=len(bank),target_bytes=sum(a[3] for a in bank.values()),target_receipt=b.H("\n".join(k+":"+str(v[2]) for k,v in sorted(bank.items()))),train_pairs=len(n.pairs_flat(tr)),dev_pairs=len(n.pairs_flat(dv)),dev_groups=len(dv),source_ok=len(src_ok),source_n=len(sr),source_bytes=sum(nb for r,q,e,h,nb in src),source_errors=dict(collections.Counter(e for r,q,e,h,nb in src if e)),source_assignment=dict(collections.Counter(q[2] for r,q in src_ok)),source_classes=len({r["class_id"] for r,q in src_ok}),source_receipt=b.H("\n".join(r["id"]+":"+str(h) for r,q,e,h,nb in src)))
    assert len(n.pairs_flat(tr))>=60 and len(dv)>=4 and len(src_ok)>=384 and len({r["class_id"] for r,q in src_ok})==64
    y=n.text_targets(n.pairs_flat(tr)); yd=n.text_targets(n.pairs_flat(dv))
    gg=np.array([b.H(g)[:16] for g,a,c in n.pairs_flat(dv)])
    allres={}
    def report(name,ss,lat,params,weights):
        strict=ss["original"]>1e-8
        for k in n.MODES[1:]:strict &= ss["original"]>ss[k]+1e-8
        allres[name]=ss
        emit("model",kind=name,parameters=params,weights_sha256=weights,strict=int(strict.sum()),dev={k:dict(old.summarize(v,gg),feature_and_score_ms=lat[k]) for k,v in ss.items()})
    # Reference exactly as T108, with its full face features and native clock.
    z=bankz(tr,bank,"original",False); sp=n.init_projection(z)
    P,C,_=n.train([n.encode_local(q,sp) for q in z],y)
    ss={};lat={}
    for mode in n.MODES:
        st=time.perf_counter();a,w=n.pad([n.encode_local(q,sp) for q in bankz(dv,bank,mode,False)]);o,_,_=n.forward(a,w,P,C)
        ss[mode]=np.sum((o[::2]-o[1::2])*yd,1);lat[mode]=1000*(time.perf_counter()-st)
    report("T108_native_full",ss,lat,int(P.size+C.size),old.digest(np.r_[P.ravel(),C.ravel()]))
    # Train a nuisance predictor, not simply feed zeros to a geometry model.
    for kind in ("temporal","nuisance"):
        x,t,g=old.build(tr,fixed,kind,"original",None);sc,w=b.fit(x,t);ss={};lat={}
        for mode in n.MODES:
            st=time.perf_counter();v,t,h=old.build(dv,fixed,kind,mode,None);ss[mode]=old.scores(v,t,sc,w);lat[mode]=1000*(time.perf_counter()-st)
        report(kind,ss,lat,int(w.size),old.digest(w))
    z=bankz(tr,bank,"original",True);sp=n.init_projection(z)
    zs=[n.encode_local(n.local(q[0],q[1],30.),sp) for r,q in src_ok]
    zt=[n.encode_local(q,sp) for q in z]
    cls=np.array([r["class_id"]-1 for r,q in src_ok]);fake=cls.copy();rng=np.random.default_rng(SEED)
    signers=np.array([r["signer"] for r,q in src_ok])
    for s in sorted(set(signers)):
        ix=np.flatnonzero(signers==s);fake[ix]=rng.permutation(cls[ix])
    base=initP();real,k=pretrain(zs,cls,base);placebo,kp=pretrain(zs,fake,base)
    emit("pretrain",train_n=len(cls),real_label_train_top1=k,permuted_label_train_top1=kp,scale_sha256=old.digest(sp[0]),projection_sha256=old.digest(sp[1]),label_sha256=old.digest(cls),permuted_label_sha256=old.digest(fake),no_source_dev=True)
    banks={mode:[n.encode_local(q,sp) for q in bankz(dv,bank,mode,True)] for mode in n.MODES}
    for name,p0 in (("shared_scratch",base),("shared_transfer",real),("shared_permuted",placebo)):
        P,C=finetune(zt,y,p0);ss={};lat={}
        for mode,z in banks.items():
            st=time.perf_counter();a,w=n.pad(z);o,_,_=n.forward(a,w,P,C);ss[mode]=np.sum((o[::2]-o[1::2])*yd,1);lat[mode]=1000*(time.perf_counter()-st)
        report(name,ss,lat,int(P.size+C.size),old.digest(np.r_[P.ravel(),C.ravel()]))
    # All comparisons descriptive, development only. No test.
    for name in ("shared_scratch","shared_permuted","T108_native_full","nuisance"):
        d=(allres["shared_transfer"]["original"]>1e-8).astype(int)-(allres[name]["original"]>1e-8).astype(int)
        ds=np.array([d[gg==g].sum() for g in sorted(set(gg))])
        emit("contrast",reference=name,delta=int(ds.sum()),group_deltas=ds.tolist(),one_sided_signflip=float(np.mean([np.dot(ds,s)>=ds.sum() for s in itertools.product((-1,1),repeat=len(ds))])))
    emit("done",promotion=False,test_acquired=0,translation_measured=False,seconds=time.perf_counter()-start,peak_rss_kib=b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss)
if __name__=="__main__":main()
