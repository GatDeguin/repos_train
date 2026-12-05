"""T115: trainable frame geometry and causal motion; only TRAIN, exploratory grouped holdout.
No corpus or weights published. No test or official DEV acquired.
"""
import collections, concurrent.futures, itertools, json, math, time
import numpy as np
import t113_factor_learning as prev
import t114_predictive_motion as prior
import t108_native_event as n
import t105_pair_grounding as b
import t106_motif_grounding as old
import t111_local_rank as rank
SEED=115
def emit(stage,**kw):
    print("T115 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)
def select(rows):
    train0,tr0,dv0,hold0,hold1=prev.select(rows)
    _,_,_,hold2=prior.select(rows)
    # New intervals in previously used TRAIN groups; never claim a new signer
    # or an untouched historical recording. Previous T112/T113 holdouts excluded.
    used=collections.defaultdict(list)
    for r in train0: used[r["video_ref"]].append(r)
    _,tt,dd,_,_=prev.prev.select(rows)
    for g,pp in tt+dd:
        for p in pp: used[g].extend(p)
    for seed in (105,106,107,108,109,110,111):
        b.SEED=seed
        for g,pp in b.pair_rows(rows,"train",40):
            for p in pp:used[g].extend(p)
    groups=collections.defaultdict(list)
    for r in rows:
        g=r["video_ref"]
        if g not in used or g in hold0|hold1|hold2 or not r["text"].strip():continue
        try:
            if 1.5<=b.duration(r)<=15:groups[g].append(r)
        except (ValueError,TypeError):continue
    dv=[]
    for g in sorted(groups,key=lambda x:b.H("T115-reserve:"+x)):
        rr=[r for r in groups[g] if all(rank.disjoint(r,a,0.) for a in used[g])]
        rr.sort(key=lambda r:(b.duration(r),b.H(r["id"])))
        pp=[]; taken=set()
        for i,a in enumerate(rr):
            if a["id"] in taken:continue
            for c in rr[i+1:]:
                if b.duration(c)>1.22*b.duration(a):break
                if c["id"] in taken or not rank.match(a,c):continue
                if any(not rank.disjoint(q,s,0.) for q in (a,c) for p in pp for s in p):continue
                pp.append((a,c));taken.update((a["id"],c["id"]));break
            if len(pp)==8:break
        if len(pp)>=4:dv.append((g,pp))
        if len(dv)==8:break
    hold={g for g,_ in dv}
    train=[r for r in train0 if r["video_ref"] not in hold]
    tr=[(g,pp) for g,pp in tr0 if g not in hold]
    va=[r for _,pp in dv for p in pp for r in p]
    assert not {r["video_ref"] for r in train}&hold
    assert len({r["id"] for r in train+va})==len(train+va)
    return train,tr,dv,hold
def motion(z,placebo=False):
    # Each pair uses four separated trailing windows; no shared endpoint
    # between input and target motion. With stride 160ms, lag 4 > width 480ms.
    # Differences remove static clip offsets; randomized target preserves clip identity.
    xx=[]; yy=[]; rng=np.random.default_rng(SEED)
    for a in z:
        if len(a)<13:continue
        i=np.arange(0,len(a)-12,2)
        x=a[i+4]-a[i];y=a[i+12]-a[i+8]
        if len(x)<2:continue
        if placebo:y=y[np.roll(np.arange(len(y)),int(rng.integers(1,len(y))))]
        xx.append(x);yy.append(y)
    if not xx:raise ValueError("no motion pairs")
    return np.concatenate(xx).astype(np.float64),np.concatenate(yy).astype(np.float64)
def pretrain(z,placebo=False):
    x,y=motion(z,placebo)
    scale=np.maximum(np.sqrt(np.mean(x*x,axis=0)),.05)
    xx=x/scale; yy=y/scale
    cov=xx.T@xx/len(xx)+.1*np.eye(xx.shape[1])
    w=np.linalg.solve(cov,xx.T@yy/len(xx))
    # Input directions of a reduced-rank future-motion predictor.
    u,s,v=np.linalg.svd(w,full_matrices=False)
    w32=(u[:,:32]*s[:32])@v[:32]
    p=u[:,:32]/scale[:,None]
    p=p/np.maximum(np.linalg.norm(p,axis=0,keepdims=True),1e-9)*np.sqrt(p.shape[0])*.1
    return p.astype(np.float32),w32,scale,len(xx)
def prediction_error(z,w,scale):
    x,y=motion(z)
    target=y/scale
    return dict(n=len(x),mse=float(np.mean((x/scale@w-target)**2)),zero_mse=float(np.mean(target**2)))
def selftest():
    # deterministic synthetic alternating blocks; only checks implementation.
    rng=np.random.default_rng(5)
    z=[rng.normal(size=(50,96)) for _ in range(3)]
    p,w,s,k=pretrain(z);p2,w2,s2,k2=pretrain(z)
    assert p.shape==(96,32) and np.isfinite(p).all() and np.array_equal(p,p2)
    assert np.array_equal(s,s2) and k==k2
    _,_,ss,kk=pretrain(z,True)
    assert np.array_equal(s,ss) and k==kk
    e=prediction_error(z,w,s);assert e["n"]==k and np.isfinite(e["mse"])
    emit("selftest",synthetic=True,shape=list(p.shape),pairs=k,deterministic=True,placebo_scale_equal=True)
sigmoid=prev.sigmoid
def fit(A,W,Y,seed=115,initial=None):
    rng=np.random.default_rng(seed)
    P=rng.normal(0,.1,((A[0].shape[-1] if isinstance(A,list) else A.shape[-1]),32)).astype(np.float32)
    if initial is not None: P[:]=initial
    C=rng.normal(0,.03,(64,Y.shape[1])).astype(np.float32)
    bias=np.zeros(Y.shape[1],np.float32)
    params=[P,C,bias];ms=[np.zeros_like(p) for p in params];vs=[np.zeros_like(p) for p in params]
    pos=np.minimum(8.,np.sqrt((len(Y)-Y.sum(0))/np.maximum(1,Y.sum(0)))).astype(np.float32)
    step=0
    for epoch in range(25):
        for ids in np.array_split(rng.permutation(len(Y)),math.ceil(len(Y)/32)):
            aa,ww=n.pad([A[i] for i in ids]) if isinstance(A,list) else (A[ids],W[ids])
            y=Y[ids]
            o,h,pool=n.forward(aa,ww,P,C);o+=bias
            grad=(sigmoid(o)-y)*np.where(y>0,pos,1.)/y.size
            gC=pool.T@grad+1e-4*C;gb=grad.sum(0)
            gh=np.einsum("bkh,btk->bth",(grad@C.T).reshape(len(ids),2,32),ww)*(1-h*h)
            gP=aa.reshape(-1,aa.shape[-1]).T@gh.reshape(-1,32)+1e-4*P
            step+=1
            for p,g,m,v in zip(params,(gP,gC,gb),ms,vs):
                m[:]=.9*m+.1*g;v[:]=.999*v+.001*g*g
                p-=.003*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    assert all(np.isfinite(p).all() for p in params)
    return P,C,bias


def frame_features(x,m,fps,kind):
    # Native-order causal sampling at <=16 Hz, no fixed clip length.
    # All point coordinates and 99 distances are input to the trainable layer.
    step=max(1,int(round(fps/16)))
    x=x[::step];m=m[::step]
    mm=m[:,b.ei]&m[:,b.ej]
    v=np.concatenate((x.reshape(len(x),-1),np.linalg.norm(x[:,b.ei]-x[:,b.ej],axis=-1)),1)
    mask=np.concatenate((np.repeat(m,2,axis=1),mm),1)
    v=np.where(mask,v,0).astype(np.float32)
    feats=[v,mask.astype(np.float32)]
    for lag in (1,4):
        d=np.zeros_like(v); valid=np.zeros_like(mask)
        if len(v)>lag:
            valid[lag:]=mask[lag:]&mask[:-lag]
            d[lag:]=np.where(valid[lag:],np.clip((v[lag:]-v[:-lag])*fps/(16*step*lag),-8,8),0)
        if kind=="spatial":d[:]=0;valid[:]=False
        feats.extend((d,valid.astype(np.float32)))
    if kind=="frame_mask":
        for i in (0,2,4):feats[i][:]=0
    return np.concatenate(feats,1).astype(np.float32)
def frame_bank(groups,bank,mode,kind):
    out=[]
    for g,pp in groups:
        for i,(a,c) in enumerate(pp):
            a2,c2=pp[(i+1)%len(pp)] if mode=="wrong_video" else (a,c)
            for r,s in ((a,a2),(c,c2)):
                out.append(frame_features(*n.transformed(bank[s["id"]],mode,r["id"]),kind))
    return out
def frame_test():
    rng=np.random.default_rng(115)
    x=rng.normal(size=(30,57,2)).astype(np.float32)
    m=rng.random((30,57))>.15
    a=frame_features(x,m,30,"frame_motion")
    q=x.copy();q[~m]=999
    # Mask coordinates before pair distances are consumed.
    assert np.array_equal(a,frame_features(q,m,30,"frame_motion"))
    assert np.array_equal(a[:5],frame_features(x[:10],m[:10],30,"frame_motion"))
    f=frame_features(x,m,30,"frame_mask")
    assert np.array_equal(f,frame_features(q*2,m,30,"frame_mask"))
    assert np.isfinite(a).all()
    d=2*57+len(b.ei)
    assert np.all(frame_features(x,m,30,"spatial")[:,2*d:]==0)
    assert np.all(frame_features(x,np.zeros_like(m),30,"frame_motion")==0)
    emit("frame_test",synthetic=True,dimension=a.shape[1],masked_value_invariance=True,causal_prefix=True,mask_only_invariance=True,static_ablation=True,blank_zero=True)

def main():
    st=time.perf_counter();selftest();frame_test()
    rows=[r for r in b.cat.read_t() if r["split"]=="train"]
    train,tr,dv,hold=select(rows);va=[r for _,pp in dv for p in pp for r in p]
    emit("selection",train_clips=len(train),train_groups=len({r["video_ref"] for r in train}),validation_groups=len(dv),validation_pairs=len(va)//2,selection_sha256=b.H("\n".join(r["id"] for r in train+va)),reserved_groups_sha256=b.H("\n".join(sorted(hold))),revision=b.cat.SOURCE["lsat"]["revision"],historical_recordings_reused=True,signer_certified=False,official_dev_poses=0,test_poses=0)
    if len(dv)<5 or len(va)<40:return emit("blocked",reason="not enough disjoint grouped intervals")
    chosen=train+va
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        bank=dict(zip([r["id"] for r in chosen],pool.map(n.acquire,chosen)))
    fx={k:n.fixed(a) for k,a in bank.items()}
    ok=lambda r:old.valid(fx[r["id"]])
    train=[r for r in train if ok(r)]
    tr=[(g,p) for g,pp in tr if len(p:=[(a,c) for a,c in pp if ok(a) and ok(c)])>=2]
    dv=[(g,p) for g,pp in dv if len(p:=[(a,c) for a,c in pp if ok(a) and ok(c)])>=2]
    va=[r for _,pp in dv for p in pp for r in p]
    emit("acquisition",downloaded=sum(a[0] is not None for a in bank.values()),selected=len(bank),bytes=sum(a[3] for a in bank.values()),native_frames=sum(len(a[0]) for a in bank.values() if a[0] is not None),train_clips=len(train),train_pairs=len(n.pairs_flat(tr)),validation_pairs=len(va)//2,validation_groups=len(dv),receipt_sha256=b.H("\n".join(k+":"+str(v[2]) for k,v in sorted(bank.items()))),errors=dict(collections.Counter(a[4] for a in bank.values() if a[4])))
    if len(train)<300 or len(dv)<5 or len(va)<30 or len(n.pairs_flat(tr))<50:return emit("blocked",reason="insufficient admitted data")
    v=prev.vocab(train);Y=prev.targets(train,v);yd=prev.targets(va,v)
    gg=np.asarray([b.H(g)[:16] for g,_,_ in n.pairs_flat(dv)])
    z=[n.local(*n.transformed(bank[r["id"]],"original",r["id"])) for r in train]
    sp=n.init_projection(z);zz=[n.encode_local(a,sp) for a in z]
    A,W=n.pad(zz)
    real,wr,sr,nr=pretrain(zz);fake,wf,sf,nf=pretrain(zz,True)
    assert np.array_equal(sr,sf) and nr==nf
    dz=n.bank_features(dv,bank,"original",sp)
    emit("predictive",train_motion_pairs=nr,real=prediction_error(dz,wr,sr),placebo=prediction_error(dz,wf,sf),projection_sha256=old.digest(sp[1]),normalization_sha256=old.digest(sp[0]),real_init_sha256=old.digest(real),placebo_init_sha256=old.digest(fake),vocab_sha256=b.H(json.dumps(v,ensure_ascii=False)))
    # Same factor objective, same minibatches/initial readout, only projection initialization differs.
    weights={k:fit(A,W,Y,initial=p) for k,p in (("scratch",None),("predictive",real),("placebo",fake))}
    # Same factors, minibatches and epochs for the three new frame arms.
    # Scale fixed a priori, independent of validation or historical metrics.
    for kind in ("frame_motion","spatial","frame_mask"):
        seq=[frame_features(*n.transformed(bank[r["id"]],"original",r["id"]),kind) for r in train]
        weights[kind]=fit(seq,None,Y)
        emit("frame_fit",kind=kind,frames=sum(map(len,seq)),dimension=seq[0].shape[1],weights_sha256=old.digest(np.concatenate([p.ravel() for p in weights[kind]])))
        del seq
    u=np.asarray([prev.nuisance(r,bank[r["id"]],"original") for r in train]);mu=u.mean(0);sd=np.maximum(u.std(0),.05)
    U,UW=n.pad([q[None,:] for q in np.clip((u-mu)/sd,-8,8)])
    weights["nuisance"]=fit(U,UW,Y)
    # Refit same-pair historical baselines; their objective differs.
    ix={r["id"]:i for i,r in enumerate(train)}
    rz=[zz[ix[r["id"]]] for _,a,c in n.pairs_flat(tr) for r in (a,c)]
    M,Pm,_=n.train(rz,n.text_targets(n.pairs_flat(tr)))
    td=n.text_targets(n.pairs_flat(dv))
    x,y,g=old.build(tr,fx,"temporal","original",None);sc,tw=b.fit(x,y)
    ss=collections.defaultdict(dict);met=collections.defaultdict(dict);lat=collections.defaultdict(dict)
    for mode in n.MODES:
        t=time.perf_counter();V,VW=n.pad(n.bank_features(dv,bank,mode,sp));feat=1000*(time.perf_counter()-t)
        for k in ("scratch","predictive","placebo"):
            t=time.perf_counter();P,C,bias=weights[k];o=n.forward(V,VW,P,C)[0]+bias
            ss[k][mode]=np.sum((o[::2]-o[1::2])*(yd[::2]-yd[1::2]),1)
            met[k][mode]=prev.factor_metrics(o,yd);lat[k][mode]=feat+1000*(time.perf_counter()-t)
        for kind in ("frame_motion","spatial","frame_mask"):
            t=time.perf_counter(); seq=frame_bank(dv,bank,mode,kind)
            P,C,bias=weights[kind]
            o=np.concatenate([n.forward(*n.pad(seq[i:i+16]),P,C)[0]+bias for i in range(0,len(seq),16)])
            ss[kind][mode]=np.sum((o[::2]-o[1::2])*(yd[::2]-yd[1::2]),1)
            met[kind][mode]=prev.factor_metrics(o,yd);lat[kind][mode]=1000*(time.perf_counter()-t)
        t=time.perf_counter();uu=[]
        for g,pp in dv:
            for i,(a,c) in enumerate(pp):
                a2,c2=pp[(i+1)%len(pp)] if mode=="wrong_video" else (a,c)
                for r,s in ((a,a2),(c,c2)):uu.append(prev.nuisance(r,bank[s["id"]],mode))
        B,BW=n.pad([q[None,:] for q in np.clip((np.asarray(uu)-mu)/sd,-8,8)])
        P,C,bias=weights["nuisance"];o=n.forward(B,BW,P,C)[0]+bias
        ss["nuisance"][mode]=np.sum((o[::2]-o[1::2])*(yd[::2]-yd[1::2]),1)
        met["nuisance"][mode]=prev.factor_metrics(o,yd);lat["nuisance"][mode]=1000*(time.perf_counter()-t)
        t=time.perf_counter();o=n.forward(V,VW,M,Pm)[0];ss["T108"][mode]=np.sum((o[::2]-o[1::2])*td,1);lat["T108"][mode]=feat+1000*(time.perf_counter()-t)
        t=time.perf_counter();x,y,h=old.build(dv,fx,"temporal",mode,None);ss["temporal"][mode]=old.scores(x,y,sc,tw);lat["temporal"][mode]=1000*(time.perf_counter()-t)
    weights.update(T108=(M,Pm),temporal=(tw,))
    for k,s in ss.items():
        strict=s["original"]>1e-8
        for mode in n.MODES[1:]:strict &= s["original"]>s[mode]+1e-8
        emit("model",kind=k,strict=int(strict.sum()),parameters=sum(p.size for p in weights[k]),weights_sha256=old.digest(np.concatenate([p.ravel() for p in weights[k]])),inner={mode:dict(old.summarize(a,gg),feature_and_score_ms=lat[k][mode]) for mode,a in s.items()},factor_metrics=met[k])
    for k in ("scratch","spatial","frame_mask","nuisance","T108","temporal","predictive","placebo"):
        d=(ss["frame_motion"]["original"]>1e-8).astype(int)-(ss[k]["original"]>1e-8).astype(int)
        ds=np.asarray([d[gg==g].sum() for g in sorted(set(gg))])
        emit("contrast",reference=k,delta=int(ds.sum()),group_deltas=ds.tolist(),one_sided_signflip=float(np.mean([np.dot(ds,s)>=ds.sum() for s in itertools.product((-1,1),repeat=len(ds))])))
    emit("done",seconds=time.perf_counter()-st,peak_rss_kib=b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss,promotion=False,translation_measured=False,official_dev_poses=0,test_poses=0)
if __name__=="__main__":main()
