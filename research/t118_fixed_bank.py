"""T118: counterfactual mask-conditioned geometry residual, equal-parameter ablations.
Fixed T117 unscored holdout; expanded TRAIN from non-reserved recording groups only. No corpus, subtitles or weights published.
"""
import collections, concurrent.futures, itertools, json, math, time
import numpy as np
import t115_frame_geometry as p
import t116_causal_relational as prior116
b,n,old,prev,rank=p.b,p.n,p.old,p.prev,p.rank
SEED=117
def emit(stage,**kw):
    print("T118 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)

def select(rows):
    train0,tr0,dv0,hold0=p.select(rows)
    tr1,_,dv1,h1,h2=prev.select(rows)
    _,_,dv2,h3=p.prior.select(rows)
    _,tt,dd,_,_=prev.prev.select(rows)
    train116,tr116,dv116,h116=prior116.select(rows)
    _,_,dv114,h114=p.prior.select(rows)
    past=hold0|h1|h2|h3|h114|h116
    used=collections.defaultdict(list)
    for r in train0+tr1+train116:used[r["video_ref"]].append(r)
    for g,pp in tt+dd+dv0+dv1+dv2+dv114+dv116:
        for pair in pp:used[g].extend(pair)
    for seed in (105,106,107,108,109,110,111):
        b.SEED=seed
        for g,pp in b.pair_rows(rows,"train",40):
            for pair in pp:used[g].extend(pair)
    groups=collections.defaultdict(list)
    for r in rows:
        g=r["video_ref"]
        if not g or g in past or not r["text"].strip():continue
        try:
            if 1.5<=b.duration(r)<=15:groups[g].append(r)
        except (ValueError,TypeError):continue
    dv=[]
    for g in sorted(groups,key=lambda x:b.H("T117-reserve:"+x)):
        rr=[r for r in groups[g] if all(rank.disjoint(r,a,0.) for a in used[g])]
        rr.sort(key=lambda r:(b.duration(r),b.H(r["id"])))
        pp=[];taken=set()
        for i,a in enumerate(rr):
            if a["id"] in taken:continue
            for c in rr[i+1:]:
                if b.duration(c)>1.22*b.duration(a):break
                if c["id"] in taken or not rank.match(a,c):continue
                if any(not rank.disjoint(q,s,0.) for q in (a,c) for pair in pp for s in pair):continue
                pp.append((a,c));taken.update((a["id"],c["id"]));break
            if len(pp)==8:break
        if len(pp)>=4:dv.append((g,pp))
        if len(dv)==5:break
    hold={g for g,_ in dv}
    train=[r for r in train116 if r["video_ref"] not in hold|past]
    tr=[(g,pp) for g,pp in tr116 if g not in hold|past]
    va=[r for _,pp in dv for pair in pp for r in pair]
    assert not {r["video_ref"] for r in train}&(hold|past)
    assert not hold&past
    assert len({r["id"] for r in train+va})==len(train+va)
    # T117 did not fit or score a model. Freeze its exact selection before expansion.
    legacy_hash=b.H("\n".join(r["id"] for r in train+va))
    assert legacy_hash=="382d242964e1c5c2432c892c82519f37e747f299a94be6a314ef449d28e30826",legacy_hash
    assert b.H("\n".join(sorted(hold)))=="dc904b1a5dfe3c22c5285420a3b5ab7165f3ac24bb02e59db445ef7d96e65b8e"
    buckets=collections.defaultdict(list)
    for r in rows:
        g=r["video_ref"]
        if not g or g in hold|past or not r["text"].strip():continue
        try:
            if 1.5<=b.duration(r)<=15:buckets[g].append(r)
        except (ValueError,TypeError):continue
    expanded=[]
    for g,rr in sorted(buckets.items()):
        # Allow overlapping training intervals (never across train/validation).
        # Remove identical start/end intervals; no validation-label-driven selection.
        seen=set()
        for r in sorted(rr,key=lambda r:b.H("T118-fit:"+r["id"])):
            key=(float(r["start"]),float(r["end"]))
            if key in seen:continue
            seen.add(key);expanded.append(r)
            if len(seen)>=160:break
    assert not {r["video_ref"] for r in expanded}&(hold|past)
    assert len({r["id"] for r in expanded+va})==len(expanded+va)
    emit("capacity",legacy_train=len(train),expanded_train=len(expanded),excluded_recordings=len(hold|past),
         available_per_group=sorted(map(len,buckets.values())),selected_per_group=sorted(collections.Counter(r["video_ref"] for r in expanded).values()),
         original_selection_sha256=legacy_hash,validation_sha256=b.H("\n".join(r["id"] for r in va)),
         overlap_within_training_allowed=True)
    return expanded,[],dv,hold

def rebuild_pairs(rows):
    groups=collections.defaultdict(list)
    for r in rows:groups[r["video_ref"]].append(r)
    out=[]
    for g,rr in sorted(groups.items()):
        rr=sorted(rr,key=lambda r:(b.duration(r),b.H(r["id"])))
        pp=[]; used=set()
        for i,a in enumerate(rr):
            if a["id"] in used:continue
            for c in rr[i+1:]:
                if b.duration(c)>1.22*b.duration(a):break
                if c["id"] in used or not rank.match(a,c):continue
                pp.append((a,c));used.update((a["id"],c["id"]));break
            if len(pp)>=24:break
        if len(pp)>=2:out.append((g,pp))
    return out

def template(seq,mean):
    d=len(mean);out=seq.copy()
    out[:,:d]=mean[None,:]*out[:,d:]
    return out

def frames(a,mode,identifier):
    x,m,fps=n.transformed(a,mode,identifier)
    d=2*57+len(b.ei)
    return p.frame_features(x,m,fps,"spatial")[:,:2*d]
def scale_fit(seq):
    x=np.concatenate(seq)
    return np.maximum(np.sqrt(np.mean(x.astype(np.float64)**2,0)),.1).astype(np.float32)
def lagged(a,scale,kind):
    a=np.clip(a/scale,-8,8)
    if kind=="mask":
        a=a.copy();a[:,:a.shape[1]//2]=0
    if len(a)<5:a=np.pad(a,((5-len(a),0),(0,0)))
    z=a[4:]
    return np.stack((z,a[3:-1],a[:-4]),1) if kind!="spatial" else np.stack((z,z,z),1)
def pad(seq):
    t=max(map(len,seq)); a=np.zeros((len(seq),t,*seq[0].shape[1:]),np.float32)
    w=np.zeros((len(seq),t,2),np.float32)
    for i,q in enumerate(seq):
        k=len(q);a[i,:k]=q;w[i,:k,0]=1/k
        if k>1:w[i,:k,1]=np.linspace(-1,1,k)/k
    return a,w
def forward(a,w,P,C,B):
    h=np.tanh(a@P)
    z=np.concatenate((h[:,:,0],h[:,:,0]*h[:,:,1],h[:,:,0]*h[:,:,2]),-1)
    pooled=np.einsum("bth,btk->bkh",z,w).reshape(len(a),-1)
    return pooled@C+B,h,pooled
def grads(a,w,P,C,B,g,h,pooled):
    gC=pooled.T@g;gb=g.sum(0)
    gz=np.einsum("bkh,btk->bth",(g@C.T).reshape(len(a),2,3*P.shape[1]),w)
    u,v,q=np.split(gz,3,-1)
    gh=np.stack((u+v*h[:,:,1]+q*h[:,:,2],v*h[:,:,0],q*h[:,:,0]),2)*(1-h*h)
    return a.reshape(-1,a.shape[-1]).T@gh.reshape(-1,P.shape[1]),gC,gb
def masked(a):
    q=a.copy()
    q[...,:q.shape[-1]//2]=0
    return q
def conditioned(a,w,P,C,B,residual):
    o,h,pool=forward(a,w,P,C,np.zeros_like(B) if residual else B)
    if not residual:return o,(h,pool,None,None)
    m=masked(a)
    om,hm,pm=forward(m,w,P,C,np.zeros_like(B))
    return (o-om)+B,(h,pool,hm,pm)
def conditioned_grads(a,w,P,C,B,g,cache,residual):
    h,pool,hm,pm=cache
    gp,gc,gb=grads(a,w,P,C,B,g,h,pool)
    if residual:
        mp,mc,_=grads(masked(a),w,P,C,B,g,hm,pm)
        gp-=mp;gc-=mc
    return gp,gc,gb
def fit(seq,Y,seed=SEED,residual=False):
    rng=np.random.default_rng(seed)
    P=rng.normal(0,.07,(seq[0].shape[-1],32)).astype(np.float32)
    C=rng.normal(0,.03,(192,Y.shape[1])).astype(np.float32);B=np.zeros(Y.shape[1],np.float32)
    params=[P,C,B];ms=[np.zeros_like(q) for q in params];vs=[np.zeros_like(q) for q in params]
    pos=np.minimum(8.,np.sqrt((len(Y)-Y.sum(0))/np.maximum(1,Y.sum(0)))).astype(np.float32)
    step=0
    for epoch in range(25):
        for ids in np.array_split(rng.permutation(len(Y)),math.ceil(len(Y)/24)):
            a,w=pad([seq[i] for i in ids]);y=Y[ids]
            o,cache=conditioned(a,w,P,C,B,residual)
            g=(prev.sigmoid(o)-y)*np.where(y>0,pos,1.)/y.size
            gg=conditioned_grads(a,w,P,C,B,g,cache,residual)
            step+=1
            for q,d,m,v in zip(params,gg,ms,vs):
                d=d+1e-4*q;m[:]=.9*m+.1*d;v[:]=.999*v+.001*d*d
                q-=.003*m/(1-.9**step)/(np.sqrt(v/(1-.999**step))+1e-8)
    assert all(np.isfinite(q).all() for q in params)
    return P,C,B
def selftest():
    rng=np.random.default_rng(SEED)
    x=rng.normal(size=(9,6))
    a,w=pad([lagged(x,np.ones(6),"motion")])
    P=rng.normal(size=(6,3))*.1;C=rng.normal(size=(18,2))*.1;B=np.zeros(2)
    g=rng.normal(size=(1,2))
    o,h,pool=forward(a,w,P,C,B);ds=grads(a,w,P,C,B,g,h,pool)
    err=[]
    for q,d in zip((P,C,B),ds):
        for i in np.ndindex(q.shape):
            v=q[i];q[i]=v+1e-5;hi=(forward(a,w,P,C,B)[0]*g).sum()
            q[i]=v-1e-5;lo=(forward(a,w,P,C,B)[0]*g).sum();q[i]=v
            err.append(abs((hi-lo)/2e-5-d[i]))
    assert max(err)<1e-7
    z=lagged(x,np.ones(6),"motion")
    assert np.array_equal(z[:3],lagged(x[:7],np.ones(6),"motion"))
    z0=lagged(x,np.ones(6),"mask");x[:,:3]+=100
    assert np.array_equal(z0,lagged(x,np.ones(6),"mask"))
    zz,ww=pad([np.zeros((5,3,6)),np.zeros((8,3,6))])
    assert np.array_equal(forward(zz,ww,P,C,B)[0],np.zeros((2,2)))
    # Validate the new residual backward pass including bias and both shared branches.
    a,w=pad([lagged(x,np.ones(6),"motion")])
    B[:]=[.13,-.22]
    o,cache=conditioned(a,w,P,C,B,True)
    ds=conditioned_grads(a,w,P,C,B,g,cache,True)
    err2=[]
    for q,d in zip((P,C,B),ds):
        for i in np.ndindex(q.shape):
            v=q[i];q[i]=v+1e-5;hi=(conditioned(a,w,P,C,B,True)[0]*g).sum()
            q[i]=v-1e-5;lo=(conditioned(a,w,P,C,B,True)[0]*g).sum();q[i]=v
            err2.append(abs((hi-lo)/2e-5-d[i]))
    assert max(err2)<1e-7
    m=masked(a)
    assert np.array_equal(conditioned(m,w,P,C,B,True)[0][0],B)
    assert np.array_equal(conditioned(np.zeros_like(a),w,P,C,B,True)[0][0],B)
    assert np.linalg.norm(conditioned(a,w,P,C,B,True)[0]-B)>1e-8
    emit("selftest",synthetic=True,gradient_max_error=float(max(err)),residual_gradient_max_error=float(max(err2)),causal_prefix=True,mask_invariance=True,blank_tie=True,residual_mask_only_bias=True)
def predict(seq,weights,residual=False):
    return np.concatenate([conditioned(*pad(seq[i:i+16]),*weights,residual)[0] for i in range(0,len(seq),16)])
def main():
    st=time.perf_counter();selftest()
    rows=[r for r in b.cat.read_t() if r["split"]=="train"]
    train,tr,dv,hold=select(rows);va=[r for _,pp in dv for pair in pp for r in pair]
    emit("selection",train_clips=len(train),train_groups=len({r["video_ref"] for r in train}),validation_pairs=len(va)//2,validation_groups=len(dv),selection_sha256=b.H("\n".join(r["id"] for r in train+va)),reserved_groups_sha256=b.H("\n".join(sorted(hold))),revision=b.cat.SOURCE["lsat"]["revision"],historical_recordings_reused=True,signer_certified=False,official_dev_poses=0,test_poses=0)
    if len(dv)<4 or len(va)<32:return emit("blocked",reason="insufficient new grouped intervals")
    chosen=train+va
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        bank=dict(zip([r["id"] for r in chosen],pool.map(n.acquire,chosen)))
    fx={k:n.fixed(a) for k,a in bank.items()}
    ok=lambda r:old.valid(fx[r["id"]])
    train=[r for r in train if ok(r)]
    tr=rebuild_pairs(train)
    emit("admitted_training_pairs",groups=len(tr),pairs=len(n.pairs_flat(tr)))
    dv=[(g,q) for g,pp in dv if len(q:=[(a,c) for a,c in pp if ok(a) and ok(c)])>=2]
    va=[r for _,pp in dv for pair in pp for r in pair]
    emit("acquisition",selected=len(bank),downloaded=sum(a[0] is not None for a in bank.values()),bytes=sum(a[3] for a in bank.values()),native_frames=sum(len(a[0]) for a in bank.values() if a[0] is not None),train_clips=len(train),validation_pairs=len(va)//2,validation_groups=len(dv),receipt_sha256=b.H("\n".join(k+":"+str(v[2]) for k,v in sorted(bank.items()))),errors=dict(collections.Counter(a[4] for a in bank.values() if a[4])))
    if len(train)<250 or len(dv)<4 or len(va)<30 or len(n.pairs_flat(tr))<35:return emit("blocked",reason="insufficient admitted data")
    v=prev.vocab(train);Y=prev.targets(train,v);yd=prev.targets(va,v)
    gg=np.asarray([b.H(g)[:16] for g,_,_ in n.pairs_flat(dv)])
    emit("targets",factors=len(v),vocab_sha256=b.H(json.dumps(v,ensure_ascii=False)),distinct_pairs=int(np.any(yd[::2]!=yd[1::2],1).sum()))
    seq=[frames(bank[r["id"]],"original",r["id"]) for r in train];scale=scale_fit(seq)
    d=seq[0].shape[-1]//2
    total=np.zeros(d,np.float64);count=np.zeros(d,np.float64)
    for q in seq:
        total+=q[:,:d].sum(0,dtype=np.float64);count+=q[:,d:].sum(0,dtype=np.float64)
    mean=(total/np.maximum(count,1)).astype(np.float32)
    weights={}
    for kind in ("motion","geometry_residual","mask"):
        weights[kind]=fit([lagged(q,scale,"motion" if kind=="geometry_residual" else kind) for q in seq],Y,residual=kind=="geometry_residual")
        emit("fit",kind=kind,params=sum(q.size for q in weights[kind]),weights_sha256=old.digest(np.concatenate([q.ravel() for q in weights[kind]])))
    del seq
    z=[n.local(*n.transformed(bank[r["id"]],"original",r["id"])) for r in train]
    sp=n.init_projection(z);zz=[n.encode_local(q,sp) for q in z]
    A,W=n.pad(zz);weights["scratch"]=p.fit(A,W,Y)
    U=np.asarray([prev.nuisance(r,bank[r["id"]],"original") for r in train]);mu=U.mean(0);sd=np.maximum(U.std(0),.05)
    weights["nuisance"]=p.fit(*n.pad([q[None,:] for q in np.clip((U-mu)/sd,-8,8)]),Y)
    ix={r["id"]:i for i,r in enumerate(train)}
    rz=[zz[ix[r["id"]]] for _,a,c in n.pairs_flat(tr) for r in (a,c)]
    M,Pm,_=n.train(rz,n.text_targets(n.pairs_flat(tr)));td=n.text_targets(n.pairs_flat(dv))
    x,y,g=old.build(tr,fx,"temporal","original",None);sc,tw=b.fit(x,y)
    scores=collections.defaultdict(dict);met=collections.defaultdict(dict);lat=collections.defaultdict(dict)
    def record(k,mode,o,t):
        scores[k][mode]=np.sum((o[::2]-o[1::2])*(yd[::2]-yd[1::2]),1)
        met[k][mode]=prev.factor_metrics(o,yd);lat[k][mode]=1000*(time.perf_counter()-t)
    for mode in n.MODES:
        t=time.perf_counter();seq=[];uu=[]
        for g,pp in dv:
            for i,(a,c) in enumerate(pp):
                a2,c2=pp[(i+1)%len(pp)] if mode=="wrong_video" else (a,c)
                for r,s in ((a,a2),(c,c2)):
                    seq.append(frames(bank[s["id"]],mode,r["id"]))
                    uu.append(prev.nuisance(r,bank[s["id"]],mode))
        feat=1000*(time.perf_counter()-t)
        for k in ("motion","geometry_residual","mask"):
            t=time.perf_counter()
            ss=[lagged(q,scale,"motion" if k=="geometry_residual" else k) for q in seq]
            o=predict(ss,weights[k],residual=k=="geometry_residual")
            record(k,mode,o,t);lat[k][mode]+=feat
            if mode=="original":
                t2=time.perf_counter()
                ts=[lagged(template(q,mean),scale,"motion" if k=="geometry_residual" else k) for q in seq]
                record(k,"training_mean_geometry",predict(ts,weights[k],residual=k=="geometry_residual"),t2)
            # Gate only absence of observed nonzero geometry, never by label or mode.
            if k=="geometry_residual":
                active=np.asarray([np.any(q!=masked(q)) for q in ss])
                mm=met[k][mode]
                mm["no_geometry_abstentions"]=int((~active).sum())
                mm["gated_emitted_factors"]=int(((o>=0)&active[:,None]).sum())
                mm["gated_hits_at_1_3_5"]=[int(((np.take_along_axis(yd,np.argsort(-o,axis=1,kind="stable")[:,:kk],1).sum(1)>0)&active).sum()) for kk in (1,3,5)]
        t=time.perf_counter();V,VW=n.pad(n.bank_features(dv,bank,mode,sp));native=1000*(time.perf_counter()-t)
        t=time.perf_counter();P,C,B=weights["scratch"];record("scratch",mode,n.forward(V,VW,P,C)[0]+B,t);lat["scratch"][mode]+=native
        t=time.perf_counter();P,C,B=weights["nuisance"];record("nuisance",mode,n.forward(*n.pad([q[None,:] for q in np.clip((np.asarray(uu)-mu)/sd,-8,8)]),P,C)[0]+B,t);lat["nuisance"][mode]+=feat
        t=time.perf_counter();o=n.forward(V,VW,M,Pm)[0];scores["T108"][mode]=np.sum((o[::2]-o[1::2])*td,1);lat["T108"][mode]=native+1000*(time.perf_counter()-t)
        t=time.perf_counter();x,y,h=old.build(dv,fx,"temporal",mode,None);scores["temporal"][mode]=old.scores(x,y,sc,tw);lat["temporal"][mode]=1000*(time.perf_counter()-t)
    weights.update(T108=(M,Pm),temporal=(tw,))
    for k,s in scores.items():
        strict=s["original"]>1e-8
        for mode in n.MODES[1:]:strict &= s["original"]>s[mode]+1e-8
        extended=int((strict & (s["original"]>s["training_mean_geometry"]+1e-8)).sum()) if "training_mean_geometry" in s else None
        emit("model",kind=k,strict=int(strict.sum()),strict_with_template=extended,params=sum(q.size for q in weights[k]),weights_sha256=old.digest(np.concatenate([q.ravel() for q in weights[k]])),inner={mode:dict(old.summarize(a,gg),feature_and_score_ms=lat[k][mode]) for mode,a in s.items()},factor_metrics=met[k])
    for k in scores:
        if k=="geometry_residual":continue
        d=(scores["geometry_residual"]["original"]>1e-8).astype(int)-(scores[k]["original"]>1e-8).astype(int)
        ds=np.asarray([d[gg==g].sum() for g in sorted(set(gg))])
        emit("contrast",reference=k,delta=int(ds.sum()),group_deltas=ds.tolist(),one_sided_signflip=float(np.mean([np.dot(ds,s)>=ds.sum() for s in itertools.product((-1,1),repeat=len(ds))])))
    emit("done",seconds=time.perf_counter()-st,peak_rss_kib=b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss,promotion=False,translation_measured=False,official_dev_poses=0,test_poses=0)
if __name__=="__main__":main()
