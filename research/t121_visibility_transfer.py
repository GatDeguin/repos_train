"""T121: test transfer of T120 perception to weak LSA-T factors. Research only."""
import collections, concurrent.futures, json, math, time
import numpy as np
import t120_lsa64_visibility as s
import t111_local_rank as rank
c,t,src=s.c,s.t,s.src
b,n,old,prev=t.b,t.n,t.old,t.prev
SEED=121
def emit(stage,**kw):
    print("T121 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)
def choose(rows):
    train0,_=c.choose([r for r in rows if r["split"]=="train"])
    gs={r["video_ref"] for r in train0}
    groups=collections.defaultdict(list)
    for r in rows:
        if r["split"]=="train" and r["video_ref"] in gs and r["text"].strip() and 1.5<=b.duration(r)<=15:
            groups[r["video_ref"]].append(r)
    train=[]
    for g,rr in sorted(groups.items()):
        seen=set()
        for r in sorted(rr,key=lambda r:b.H("T121:"+r["id"])):
            k=(float(r["start"]),float(r["end"]))
            if k not in seen:seen.add(k);train.append(r)
    # Reconstruct earlier official DEV selections; no TEST.
    ex=set(); hist=collections.defaultdict(list)
    for seed in (105,106,108,109,110):
        b.SEED=seed
        for g,pp in b.pair_rows([r for r in rows if r["id"] not in ex],"dev",8):
            for a,z in pp:
                ex.update((a["id"],z["id"]));hist[g].extend((a,z))
    _,dv,_=rank.select(rows)
    for g,pp in dv:
        for a,z in pp:hist[g].extend((a,z))
    buckets=collections.defaultdict(list)
    for r in rows:
        if r["split"]=="dev" and r["text"].strip() and 1.5<=b.duration(r)<=15 and all(rank.disjoint(r,a,0.) for a in hist[r["video_ref"]]):
            buckets[r["video_ref"]].append(r)
    val=[]
    for g,rr in sorted(buckets.items()):
        keep=[]
        for r in sorted(rr,key=lambda r:b.H("T121-dev:"+r["id"])):
            if all(rank.disjoint(r,a,0.) for a in keep):keep.append(r)
        val.extend(keep[:40])
    assert not gs&{r["video_ref"] for r in val}
    assert len({r["id"] for r in train+val})==len(train)+len(val)
    return train,val
def common(a):
    x,m=a[:2];x=x.copy();m=m.copy();x[:,49:]=0;m[:,49:]=False
    return s.sampled((x,m))
def target_fit(seq,Y,P0):
    rng=np.random.default_rng(SEED)
    P=P0.copy();C=rng.normal(0,.03,(192,Y.shape[1])).astype(np.float32);B=np.zeros(Y.shape[1],np.float32)
    params=[P,C,B];ms=[np.zeros_like(q) for q in params];vs=[np.zeros_like(q) for q in params]
    pos=np.minimum(8.,np.sqrt((len(Y)-Y.sum(0))/np.maximum(1,Y.sum(0)))).astype(np.float32)
    step=0
    for ep in range(25):
        for ids in np.array_split(rng.permutation(len(Y)),math.ceil(len(Y)/24)):
            a,w=t.pad([seq[i] for i in ids]);y=Y[ids]
            o,h,p=t.forward(a,w,*params)
            g=(prev.sigmoid(o)-y)*np.where(y>0,pos,1.)/y.size
            step+=1
            for q,d,m,v in zip(params,t.grads(a,w,*params,g,h,p),ms,vs):
                d=d+1e-4*q;m[:]=.9*m+.1*d;v[:]=.999*v+.001*d*d
                q-=.003*m/(1-.9**step)/(np.sqrt(v/(1-.999**step))+1e-8)
    assert all(np.isfinite(q).all() for q in params)
    return params
def main():
    start=time.perf_counter();s.selftest();t.selftest()
    rows=[r for r in b.cat.read_t() if r["split"]!="test"]
    tr,va=choose(rows)
    sr=sorted([r for r in b.cat.read64() if r["split"]=="train" and r["signer"] in (1,2,3,4)],key=lambda r:r["id"])
    assert len(sr)==1280
    emit("selection",target_train=len(tr),target_dev=len(va),target_train_groups=len({r["video_ref"] for r in tr}),target_dev_groups=len({r["video_ref"] for r in va}),train_hash=b.H("\n".join(r["id"] for r in tr)),dev_hash=b.H("\n".join(r["id"] for r in va)),source_hash=b.H("\n".join(r["id"] for r in sr)),source_n=len(sr),signer_certified_target=False,prior_dev_exposure_not_fully_certified=True,official_test=0)
    if len(tr)<200 or len(va)<32 or len({r["video_ref"] for r in va})<4:
        return emit("blocked",reason="insufficient selected target data")
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        bank=dict(zip([r["id"] for r in tr+va],pool.map(n.acquire,tr+va)))
        source=list(pool.map(src.read64,sr))
    fx={k:n.fixed(a) for k,a in bank.items()}
    tr=[r for r in tr if old.valid(fx[r["id"]])]
    va=[r for r in va if old.valid(fx[r["id"]])]
    pairs=t.rebuild_pairs(va);flat=n.pairs_flat(pairs)
    ok=[(r,q) for r,q,e,h,nb in source if q is not None]
    emit("acquisition",target_downloaded=sum(a[0] is not None for a in bank.values()),target_selected=len(bank),target_bytes=sum(a[3] for a in bank.values()),target_receipt=b.H("\n".join(k+":"+str(a[2]) for k,a in sorted(bank.items()))),source_ok=len(ok),source_downloaded=sum(h is not None for r,q,e,h,nb in source),source_bytes=sum(nb for r,q,e,h,nb in source),source_receipt=b.H("\n".join(r["id"]+":"+str(h) for r,q,e,h,nb in source)),train=len(tr),dev=len(va),pairs=len(flat),pair_groups=len(pairs))
    if len(ok)<900 or len(tr)<200 or len(flat)<16 or len(pairs)<4:
        return emit("blocked",reason="insufficient admitted target pairs or source clips")
    V=prev.vocab(tr);Y=prev.targets(tr,V);D=prev.targets(va,V)
    if len(V)<5:return emit("blocked",reason="too few target factors")
    srcxy=[s.sampled(q) for r,q in ok];raw=[s.features(x,m) for x,m in srcxy]
    mean=c.train_mean(raw);scale=t.scale_fit([s.center(q,mean) for q in raw]);ms=t.scale_fit(raw)
    sourceclean=[s.prepare(q,mean,scale,"centered_clean") for q in raw]
    rng=np.random.default_rng(121)
    aug=[[s.prepare(s.features(x,s.occlude(m,rng)),mean,scale,"centered_clean") for x,m in srcxy] for _ in range(4)]
    yy=np.array([r["class_id"]-1 for r,q in ok]);signer=np.array([r["signer"] for r,q in ok])
    assert len(set(yy))==64
    fake=yy.copy()
    for k in sorted(set(signer)):
        ii=np.flatnonzero(signer==k);fake[ii]=rng.permutation(yy[ii])
    init=np.random.default_rng(s.SEED).normal(0,.07,(sourceclean[0].shape[-1],32)).astype(np.float32)
    real=s.fit(sourceclean,aug,yy,"centered_visibility_aug")[0]
    placebo=s.fit(sourceclean,aug,fake,"centered_visibility_aug")[0]
    emit("pretrain",source_n=len(yy),real_sha256=s.digest(real),placebo_sha256=s.digest(placebo),permuted_sha256=s.digest(fake),mean_sha256=s.digest(mean),scale_sha256=s.digest(scale),target_factors=len(V),vocab_sha256=b.H(json.dumps(V,ensure_ascii=False)))
    del aug,sourceclean,raw,srcxy,source
    rawtr=[s.features(*common(bank[r["id"]])) for r in tr]
    rawva=[s.features(*common(bank[r["id"]])) for r in va]
    zz=[s.prepare(q,mean,scale,"centered_clean") for q in rawtr]
    zm=[s.prepare(q,mean,ms,"mask_only") for q in rawtr]
    weights={k:target_fit(seq,Y,P) for k,seq,P in (("scratch",zz,init),("visibility_transfer",zz,real),("permuted_transfer",zz,placebo),("mask_only",zm,init))}
    # Historical strongest scratch family and native events, same target split.
    native=[n.local(*n.transformed(bank[r["id"]],"original",r["id"])) for r in tr]
    proj=n.init_projection(native)
    weights["native_scratch"]=t.p.fit(*n.pad([n.encode_local(z,proj) for z in native]),Y)
    U=np.asarray([prev.nuisance(r,bank[r["id"]],"original") for r in tr]);mu=U.mean(0);sd=np.maximum(U.std(0),.05)
    weights["nuisance"]=t.p.fit(*n.pad([q[None,:] for q in np.clip((U-mu)/sd,-8,8)]),Y)
    for k,par in weights.items():emit("fit",kind=k,params=sum(q.size for q in par),sha256=s.digest(np.concatenate([q.ravel() for q in par])))
    ix={r["id"]:i for i,r in enumerate(va)};pi=np.asarray([ix[r["id"]] for _,a,z in flat for r in (a,z)])
    gg=np.asarray([b.H(g)[:16] for g,_,_ in flat])
    by=collections.defaultdict(list)
    for i,r in enumerate(va):by[r["video_ref"]].append(i)
    swap={i:ids[(j+1)%len(ids)] for ids in by.values() for j,i in enumerate(ids)}
    scores=collections.defaultdict(dict)
    for mode in list(n.MODES)+["training_mean_geometry","unrelated_train_geometry"]:
        st=time.perf_counter();seq=[];chosen=[]
        for i,r in enumerate(va):
            j=swap[i] if mode=="wrong_video" else i;chosen.append(j)
            q=rawva[j].copy();rr=np.random.default_rng(int(b.H("T121:"+r["id"])[:8],16))
            if mode=="static":q=np.repeat(q[s.N//2:s.N//2+1],s.N,0)
            elif mode=="shuffle":q=q[rr.permutation(s.N)]
            elif mode=="reverse":q=q[::-1].copy()
            elif mode=="blank":q=np.zeros_like(q)
            elif mode in ("mask_only","training_mean_geometry"):q=t.template(q,mean)
            elif mode=="unrelated_train_geometry":q=c.donor(q,rawtr[int(rr.integers(len(rawtr)))],mean)
            seq.append(q)
        for k,par in weights.items():
            st2=time.perf_counter()
            if k in ("native_scratch","nuisance"):
                if mode in ("training_mean_geometry","unrelated_train_geometry"):continue
                if k=="native_scratch":
                    z=[n.encode_local(n.local(*n.transformed(bank[va[j]["id"]],mode,va[i]["id"])),proj) for i,j in enumerate(chosen)]
                else:
                    u=np.asarray([prev.nuisance(va[i],bank[va[j]["id"]],mode) for i,j in enumerate(chosen)])
                    z=[q[None,:] for q in np.clip((u-mu)/sd,-8,8)]
                P,C,B=par;o=n.forward(*n.pad(z),P,C)[0]+B;active=np.ones(len(va),bool)
            else:
                z=[s.prepare(q,mean,ms if k=="mask_only" else scale,"mask_only" if k=="mask_only" else "centered_clean") for q in seq]
                o=t.predict(z,par);active=np.asarray([np.any(q!=0) for q in z])
            margin=np.sum((o[pi[::2]]-o[pi[1::2]])*(D[pi[::2]]-D[pi[1::2]]),1)
            margin=np.where(active[pi[::2]]&active[pi[1::2]],margin,0)
            scores[k][mode]=margin
            order=np.argsort(-o,axis=1,kind="stable")
            pred=(o>=0)&active[:,None];truth=D>0
            tp=(pred&truth).sum(0);fp=(pred&~truth).sum(0);fn=(~pred&truth).sum(0)
            f1=float(np.mean(2*tp[truth.any(0)]/np.maximum(1,(2*tp+fp+fn)[truth.any(0)]))) if truth.any() else 0.
            emit("evaluation",kind=k,mode=mode,n=len(va),pairs=old.summarize(margin,gg),hits=[int(((np.take_along_axis(D,order[:,:min(j,D.shape[1])],1).sum(1)>0)&active).sum()) for j in (1,3,5)],coverage=float(active.mean()),macro_f1=f1,precision=float(tp.sum()/max(1,(tp+fp).sum())),recall=float(tp.sum()/max(1,(tp+fn).sum())),per_factor_counts=[[int(a),int(z),int(e)] for a,z,e in zip(tp,fp,fn)] if mode=="original" else None,score_ms=1000*(time.perf_counter()-st2))
    for k,ss in scores.items():
        strict=ss["original"]>1e-8
        for m,v in ss.items():
            if m!="original":strict &= ss["original"]>v+1e-8
        emit("strict",kind=k,n=len(strict),count=int(strict.sum()),controls=sorted(set(ss)-{"original"}))
    emit("done",seconds=time.perf_counter()-start,peak_rss_kib=b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss,promotion=False,translation_measured=False,official_test=0)
if __name__=="__main__":main()
