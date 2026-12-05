"""T113: direct reusable text-factor prediction, no corpus or weights published.
Training expanded beyond paired clips. Targets are text proxies, not glosses/facts.
"""
import collections, concurrent.futures, itertools, json, math, time
import numpy as np
import t105_pair_grounding as b
import t106_motif_grounding as old
import t108_native_event as n
import t111_local_rank as rank
import t112_text_structure as prev
SEED=113
def emit(stage,**kw):
    print("T113 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)
def select(rows):
    _,oldtr,olddv,oldhold,_=prev.select(rows)
    used=collections.defaultdict(list)
    for seed in (105,106,107,108,109,110,111):
        b.SEED=seed
        for g,pp in b.pair_rows(rows,"train",40):
            for p in pp:used[g].extend(p)
    for g,pp in oldtr+olddv:
        for p in pp:used[g].extend(p)
    groups=collections.defaultdict(list)
    for r in rows:
        if not r["video_ref"] or not r["text"].strip():continue
        try:
            if 1.5<=b.duration(r)<=15:groups[r["video_ref"]].append(r)
        except (ValueError,TypeError):continue
    candidates=[]
    for g in sorted(set(groups)-oldhold,key=lambda x:b.H("T113-reserve:"+x)):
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
        if len(pp)>=5:candidates.append((g,pp))
    dv=candidates[:8];hold={g for g,_ in dv}
    fitrows=[r for r in rows if r["video_ref"] not in oldhold|hold]
    b.SEED=SEED; tr=b.pair_rows(fitrows,"train",40)
    required={g:[r for p in pp for r in p] for g,pp in tr}
    train=[]
    for g in sorted(set(groups)-hold-oldhold):
        rr=list(required.get(g,[])); seen={r["id"] for r in rr}
        for a in sorted(groups[g],key=lambda r:b.H("T113-fit:"+r["id"])):
            if a["id"] in seen or any(not rank.disjoint(a,c,0.) for c in rr):continue
            rr.append(a);seen.add(a["id"])
            if len(rr)>=32:break
        train.extend(rr)
    va=[r for _,pp in dv for p in pp for r in p]
    assert not {r["video_ref"] for r in train}&hold
    assert len({r["id"] for r in train+va})==len(train+va)
    return train,tr,dv,hold,oldhold
def vocab(rows):
    df=collections.Counter(); sources=collections.defaultdict(set)
    for r in rows:
        for t in set(prev.terms(r["text"])):
            df[t]+=1;sources[t].add(r["video_ref"])
    v=[]
    for k in (0,1):
        v.extend(sorted([t for t in df if t[0]==k and df[t]>=8 and len(sources[t])>=3],key=lambda t:(-len(sources[t]),-df[t],t))[:64])
    return v
def targets(rows,v):
    i={t:j for j,t in enumerate(v)};a=np.zeros((len(rows),len(v)),np.float32)
    for j,r in enumerate(rows):
        for t in set(prev.terms(r["text"])):
            if t in i:a[j,i[t]]=1
    return a
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-40,40)))
def fit(A,W,Y,seed=SEED):
    rng=np.random.default_rng(seed)
    P=rng.normal(0,.1,(A.shape[-1],32)).astype(np.float32)
    C=rng.normal(0,.03,(64,Y.shape[1])).astype(np.float32)
    bias=np.zeros(Y.shape[1],np.float32)
    params=[P,C,bias];ms=[np.zeros_like(p) for p in params];vs=[np.zeros_like(p) for p in params]
    pos=np.minimum(8.,np.sqrt((len(Y)-Y.sum(0))/np.maximum(1,Y.sum(0)))).astype(np.float32)
    step=0
    for epoch in range(25):
        for ids in np.array_split(rng.permutation(len(Y)),math.ceil(len(Y)/32)):
            aa,ww,y=A[ids],W[ids],Y[ids]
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
def nuisance(r,a,mode):
    _,m,fps=n.transformed(a,mode,r["id"])
    h=m.astype(np.float32)
    # Explicit clock, source position, presence and visibility, no coordinates.
    return np.r_[np.log1p(len(h)/fps),np.log1p(max(0,float(r["start"]))),np.log1p(b.duration(r)),h.mean(0),h.std(0),np.abs(np.diff(h,axis=0)).mean(0) if len(h)>1 else np.zeros(h.shape[1])].astype(np.float32)
def factor_metrics(o,y):
    pred=o>=0;tp=(pred& (y>0)).sum(0);fp=(pred&(y==0)).sum(0);fn=(~pred&(y>0)).sum(0)
    present=y.sum(0)>0; den=2*tp+fp+fn
    rr=np.argsort(-o,axis=1,kind="stable")
    result={"clips":len(y),"nonempty_targets":int((y.sum(1)>0).sum()),"factor_macro_f1":float(np.mean(2*tp[present]/np.maximum(1,den[present]))) if present.any() else 0.,"predicted_factors":int(pred.sum()),"factors_with_support":int(present.sum())}
    for k in (1,3,5):
        hits=np.take_along_axis(y,rr[:,:k],1).sum(1)
        result["hit_at_"+str(k)]=int((hits>0).sum())
        result["precision_at_"+str(k)]=float(hits.mean()/k)
    return result
def main():
    st=time.perf_counter()
    rows=[r for r in b.cat.read_t() if r["split"]=="train"]
    train,tr,dv,hold,oldhold=select(rows); va=[r for _,pp in dv for p in pp for r in p]
    emit("selection",train_clips=len(train),train_groups=len({r["video_ref"] for r in train}),validation_pairs=len(va)//2,validation_groups=len(dv),old_hold_excluded=len(oldhold),selection_sha256=b.H("\n".join(r["id"] for r in train+va)),reserved_groups_sha256=b.H("\n".join(sorted(hold))),revision=b.cat.SOURCE["lsat"]["revision"],signer_certified=False,official_dev_poses=0,test_poses=0)
    if len(dv)<6 or len(va)<60:return emit("blocked",reason="not enough new grouped pairs")
    chosen=train+va
    # Limit transient acquisition memory: only selected coordinates are retained.
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        bank=dict(zip([r["id"] for r in chosen],pool.map(n.acquire,chosen)))
    fx={k:n.fixed(a) for k,a in bank.items()}
    ok=lambda r:old.valid(fx[r["id"]])
    train=[r for r in train if ok(r)]
    tr=[(g,p) for g,pp in tr if len(p:=[(a,c) for a,c in pp if ok(a) and ok(c)])>=2]
    dv=[(g,p) for g,pp in dv if len(p:=[(a,c) for a,c in pp if ok(a) and ok(c)])>=2]
    va=[r for _,pp in dv for p in pp for r in p]
    emit("acquisition",selected=len(bank),downloaded=sum(a[0] is not None for a in bank.values()),bytes=sum(a[3] for a in bank.values()),native_frames=sum(len(a[0]) for a in bank.values() if a[0] is not None),train_clips=len(train),train_pairs=len(n.pairs_flat(tr)),validation_pairs=len(va)//2,validation_groups=len(dv),receipt_sha256=b.H("\n".join(k+":"+str(v[2]) for k,v in sorted(bank.items()))),errors=dict(collections.Counter(a[4] for a in bank.values() if a[4])))
    if len(train)<500 or len(dv)<6 or len(va)<50 or len(n.pairs_flat(tr))<60:return emit("blocked",reason="insufficient admitted data")
    v=vocab(train);Y=targets(train,v);yd=targets(va,v)
    if len(v)<16:return emit("blocked",reason="insufficient recurring factors")
    gg=np.asarray([b.H(g)[:16] for g,_,_ in n.pairs_flat(dv)])
    emit("targets",factors=len(v),unigrams=sum(k==0 for k,_ in v),bigrams=sum(k==1 for k,_ in v),vocab_sha256=b.H(json.dumps(v,ensure_ascii=False)),train_nonempty=int((Y.sum(1)>0).sum()),validation_nonempty=int((yd.sum(1)>0).sum()),validation_distinct_pairs=int(np.any(yd[::2]!=yd[1::2],1).sum()))
    z=[n.local(*n.transformed(bank[r["id"]],"original",r["id"])) for r in train]
    sp=n.init_projection(z);zz=[n.encode_local(a,sp) for a in z]
    A,W=n.pad(zz);P,C,bias=fit(A,W,Y)
    # Independently trained nuisance model, same targets and optimizer.
    u=np.asarray([nuisance(r,bank[r["id"]],"original") for r in train]);mu=u.mean(0);sd=np.maximum(u.std(0),.05)
    U,UW=n.pad([q[None,:] for q in np.clip((u-mu)/sd,-8,8)])
    NP,NC,NB=fit(U,UW,Y)
    # Rank and MSE references trained on original matching pairs only.
    rr,edges,_=rank.matched_edges(tr); ix={r["id"]:i for i,r in enumerate(train)}
    rz=[zz[ix[r["id"]]] for r in rr]; rt=np.asarray([b.textvec(r["text"]) for r in rr],float)
    RP,RC,_=rank.fit_rank(rz,rt,edges,0.)
    M,Pm,_=n.train(rz,n.text_targets(n.pairs_flat(tr)))
    td=np.asarray([b.textvec(r["text"]) for r in va],float); ed=np.arange(len(va)).reshape(-1,2)
    x,y,g=old.build(tr,fx,"temporal","original",None);sc,tw=b.fit(x,y)
    ss=collections.defaultdict(dict);met=collections.defaultdict(dict); lat=collections.defaultdict(dict)
    for mode in n.MODES:
        t=time.perf_counter(); V,VW=n.pad(n.bank_features(dv,bank,mode,sp));feat=1000*(time.perf_counter()-t)
        t=time.perf_counter();o=n.forward(V,VW,P,C)[0]+bias
        ss["direct_factors"][mode]=np.sum((o[::2]-o[1::2])*(yd[::2]-yd[1::2]),1)
        met["direct_factors"][mode]=factor_metrics(o,yd);lat["direct_factors"][mode]=feat+1000*(time.perf_counter()-t)
        t=time.perf_counter(); uu=[]
        for g,pp in dv:
            for i,(a,c) in enumerate(pp):
                a2,c2=pp[(i+1)%len(pp)] if mode=="wrong_video" else (a,c)
                for r,s in ((a,a2),(c,c2)):uu.append(nuisance(r,bank[s["id"]],mode))
        B,BW=n.pad([q[None,:] for q in np.clip((np.asarray(uu)-mu)/sd,-8,8)])
        o=n.forward(B,BW,NP,NC)[0]+NB
        ss["nuisance_factors"][mode]=np.sum((o[::2]-o[1::2])*(yd[::2]-yd[1::2]),1)
        met["nuisance_factors"][mode]=factor_metrics(o,yd);lat["nuisance_factors"][mode]=1000*(time.perf_counter()-t)
        t=time.perf_counter();ss["rank_char"][mode]=rank.margin(V,VW,td,ed,RP,RC,0.);lat["rank_char"][mode]=feat+1000*(time.perf_counter()-t)
        t=time.perf_counter();o=n.forward(V,VW,M,Pm)[0];ss["T108_mse"][mode]=np.sum((o[::2]-o[1::2])*(td[::2]-td[1::2]),1);lat["T108_mse"][mode]=feat+1000*(time.perf_counter()-t)
        t=time.perf_counter();x,y,h=old.build(dv,fx,"temporal",mode,None);ss["temporal"][mode]=old.scores(x,y,sc,tw);lat["temporal"][mode]=1000*(time.perf_counter()-t)
    weights={"direct_factors":(P,C,bias),"nuisance_factors":(NP,NC,NB),"rank_char":(RP,RC),"T108_mse":(M,Pm),"temporal":(tw,)}
    for k,s in ss.items():
        strict=s["original"]>1e-8
        for mode in n.MODES[1:]:strict &= s["original"]>s[mode]+1e-8
        emit("model",kind=k,strict=int(strict.sum()),parameters=sum(p.size for p in weights[k]),weights_sha256=old.digest(np.concatenate([p.ravel() for p in weights[k]])),inner={mode:dict(old.summarize(a,gg),feature_and_score_ms=lat[k][mode]) for mode,a in s.items()},factor_metrics=met[k])
    for k in ("rank_char","T108_mse","temporal","nuisance_factors"):
        d=(ss["direct_factors"]["original"]>1e-8).astype(int)-(ss[k]["original"]>1e-8).astype(int)
        ds=np.asarray([d[gg==g].sum() for g in sorted(set(gg))])
        emit("contrast",reference=k,delta=int(ds.sum()),group_deltas=ds.tolist(),one_sided_signflip=float(np.mean([np.dot(ds,s)>=ds.sum() for s in itertools.product((-1,1),repeat=len(ds))])))
    emit("done",seconds=time.perf_counter()-st,peak_rss_kib=b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss,promotion=False,translation_measured=False,official_dev_poses=0,test_poses=0)
if __name__=="__main__":main()
