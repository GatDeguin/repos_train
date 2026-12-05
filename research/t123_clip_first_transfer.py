"""T123: independent clip ranking, frozen unscored T122 pairs as diagnostic. No TEST; exploratory only."""
import collections, concurrent.futures, json, math, time, itertools
from pathlib import Path
import t121_visibility_transfer as p
import t122_pair_first_transfer as pairsel
RESERVED=pairsel.RESERVED
select_pairs=pairsel.select_pairs
import numpy as np
import t120_lsa64_visibility as s
import t111_local_rank as rank
c,t,src=s.c,s.t,s.src
b,n,old,prev=t.b,t.n,t.old,t.prev
SEED=121  # retained to isolate protocol change
def emit(stage,**kw):
    print("T123 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)
def choose(rows):
    # Retain the exact T121 training set. T121 stopped before fitting or scoring.
    protocol_file = Path(__file__).with_name("T123_T122_BLOCKED_PREREG.json")
    frozen = json.loads(protocol_file.read_text(encoding="utf-8"))["protocol"]
    tr,old_val=p.choose(rows)
    assert b.H("\n".join(r["id"] for r in tr)) == frozen["train_hash"]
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
        if r["split"]!="dev" or not r["video_ref"] or not r["text"].strip():continue
        if 1.5<=b.duration(r)<=15 and all(rank.disjoint(r,a,0.) for a in hist[r["video_ref"]]):
            buckets[r["video_ref"]].append(r)
    counts=[]
    RESERVED.clear()
    for g,rr in sorted(buckets.items()):
        # Cache text vectors: rank.match has the same duration/gap/distance checks.
        vectors={r["id"]:b.textvec(r["text"]) for r in rr}
        def match(a,c):
            da,dc=b.duration(a),b.duration(c)
            return max(da,dc)<=1.22*min(da,dc) and rank.disjoint(a,c) and np.linalg.norm(vectors[a["id"]]-vectors[c["id"]])>=.45
        pp,ne=select_pairs(rr,match,rank.disjoint,b.H)
        counts.append(dict(group=b.H(g)[:16],eligible=len(rr),edges=ne,pairs=len(pp)))
        if len(pp)>=2: RESERVED.append((g,pp))
    val=[q for g,pp in RESERVED for e in pp for q in e]
    assert not {r["video_ref"] for r in tr}&{r["video_ref"] for r in val}
    assert len({r["id"] for r in tr+val})==len(tr)+len(val)
    emit('metadata_reservation',groups=counts,old_selected=len(old_val),selected=len(val),
         pair_groups=len(RESERVED),pairs=len(val)//2,
         pair_hash=b.H("\n".join(a["id"]+"|"+c["id"] for _,pp in RESERVED for a,c in pp)),
         train_hash=b.H("\n".join(q["id"] for q in tr)),test_used=False)
    # Pair diagnostic is fixed, but it no longer gates independent clip training.
    assert b.H("\n".join(a["id"]+"|"+c["id"] for _,pp in RESERVED for a,c in pp)) == frozen["pair_hash"]
    for g,rr in sorted(buckets.items()):
        keep=[r for r in val if r["video_ref"]==g]
        for r in sorted(rr,key=lambda r:(float(r["end"]),float(r["start"]),b.H(r["id"]))):
            if len(keep)>=40:break
            if all(rank.disjoint(r,z,0.) for z in keep):keep.append(r);val.append(r)
    assert len({r["id"] for r in tr+val})==len(tr+val)
    assert all(rank.disjoint(r,z,0.) for g in buckets for r,z in itertools.combinations([v for v in val if v["video_ref"]==g],2))
    emit("clip_bank",groups={b.H(g)[:16]:sum(r["video_ref"]==g for r in val) for g in buckets},clips=len(val),sha256=b.H("\n".join(r["id"] for r in val)),pair_bank_fixed=True,confirmatory=False)
    return tr,val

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
    start=time.perf_counter();s.selftest();t.selftest();pairsel.selftest()
    rows=[r for r in b.cat.read_t() if r["split"]!="test"]
    tr,va=choose(rows)
    sr=sorted([r for r in b.cat.read64() if r["split"]=="train" and r["signer"] in (1,2,3,4)],key=lambda r:r["id"])
    assert len(sr)==1280
    emit("selection",target_train=len(tr),target_dev=len(va),target_train_groups=len({r["video_ref"] for r in tr}),target_dev_groups=len({r["video_ref"] for r in va}),train_hash=b.H("\n".join(r["id"] for r in tr)),dev_hash=b.H("\n".join(r["id"] for r in va)),source_hash=b.H("\n".join(r["id"] for r in sr)),source_n=len(sr),signer_certified_target=False,prior_dev_exposure_not_fully_certified=True,official_test=0)
    if len(tr)<200 or len(va)<32 or len({r["video_ref"] for r in va})<3:
        return emit("blocked",reason="insufficient selected target data")
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        bank=dict(zip([r["id"] for r in tr+va],pool.map(n.acquire,tr+va)))
        source=list(pool.map(src.read64,sr))
    fx={k:n.fixed(a) for k,a in bank.items()}
    tr=[r for r in tr if old.valid(fx[r["id"]])]
    va=[r for r in va if old.valid(fx[r["id"]])]
    pairs=pairsel.frozen_pairs(va);flat=n.pairs_flat(pairs)
    ok=[(r,q) for r,q,e,h,nb in source if q is not None]
    emit("acquisition",target_downloaded=sum(a[0] is not None for a in bank.values()),target_selected=len(bank),target_bytes=sum(a[3] for a in bank.values()),target_receipt=b.H("\n".join(k+":"+str(a[2]) for k,a in sorted(bank.items()))),source_ok=len(ok),source_downloaded=sum(h is not None for r,q,e,h,nb in source),source_bytes=sum(nb for r,q,e,h,nb in source),source_receipt=b.H("\n".join(r["id"]+":"+str(h) for r,q,e,h,nb in source)),train=len(tr),dev=len(va),pairs=len(flat),pair_groups=len(pairs))
    if len(ok)<900 or len(tr)<200 or len(va)<32 or len({r["video_ref"] for r in va})<3:
        return emit("blocked",reason="insufficient admitted independent clips or source clips")
    emit("pair_gate",passed=len(flat)>=16 and len(pairs)>=4,confirmatory=False,pairs=len(flat),groups=len(pairs),training_independent_of_pair_count=True)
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
    ix={r["id"]:i for i,r in enumerate(va)};pi=np.asarray([ix[r["id"]] for _,a,z in flat for r in (a,z)],dtype=int)
    gg=np.asarray([b.H(g)[:16] for g,_,_ in flat])
    by=collections.defaultdict(list)
    for i,r in enumerate(va):by[r["video_ref"]].append(i)
    swap={i:ids[(j+1)%len(ids)] for ids in by.values() for j,i in enumerate(ids)}
    scores=collections.defaultdict(dict)
    prior=np.log((Y.sum(0)+1)/(len(Y)-Y.sum(0)+1))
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
        for k,par in list(weights.items())+[("text_prior",None)]:
            st2=time.perf_counter()
            if k=="text_prior":
                o=np.broadcast_to(prior,(len(va),len(prior)));active=np.ones(len(va),bool)
            elif k in ("native_scratch","nuisance"):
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
            if mode=="wrong_video":active &= np.asarray([i!=j for i,j in enumerate(chosen)])
            margin=np.sum((o[pi[::2]]-o[pi[1::2]])*(D[pi[::2]]-D[pi[1::2]]),1)
            margin=np.where(active[pi[::2]]&active[pi[1::2]],margin,0)
            scores[k][mode]=margin
            order=np.argsort(-o,axis=1,kind="stable")
            pred=(o>=0)&active[:,None];truth=D>0
            tp=(pred&truth).sum(0);fp=(pred&~truth).sum(0);fn=(~pred&truth).sum(0)
            ranked=np.take_along_axis(truth,order,1)
            ap=(ranked*np.cumsum(ranked,axis=1)/np.arange(1,D.shape[1]+1)).sum(1)/np.maximum(1,truth.sum(1))
            ap=np.where(active,ap,0.)
            groups={}
            for g,ids in by.items():
                ii=np.asarray(ids);valid=truth[ii].any(1)
                groups[b.H(g)[:16]]=dict(n=len(ii),target_covered=int(valid.sum()),active=int(active[ii].sum()),ap=float(ap[ii][valid].mean()) if valid.any() else None,hits=[int((ranked[ii,:j].any(1)&active[ii]).sum()) for j in (1,3,5)])
            valid=truth.any(1)
            vals=[q["ap"] for q in groups.values() if q["ap"] is not None]
            emit("clip_ranking",kind=k,mode=mode,target_covered=int(valid.sum()),n=len(va),map=float(ap[valid].mean()) if valid.any() else None,macro_group_ap=float(np.mean(vals)) if vals else None,groups=groups,
                 sample_ap=[dict(id=b.H(r["id"])[:24],group=b.H(r["video_ref"])[:16],ap=float(ap[i]),target=bool(valid[i]),active=bool(active[i])) for i,r in enumerate(va)] if mode=="original" else None)
            f1=float(np.mean(2*tp[truth.any(0)]/np.maximum(1,(2*tp+fp+fn)[truth.any(0)]))) if truth.any() else 0.
            emit("evaluation",kind=k,mode=mode,n=len(va),pairs=old.summarize(margin,gg) if len(margin) else None,hits=[int(((np.take_along_axis(D,order[:,:min(j,D.shape[1])],1).sum(1)>0)&active).sum()) for j in (1,3,5)],coverage=float(active.mean()),macro_f1=f1,precision=float(tp.sum()/max(1,(tp+fp).sum())),recall=float(tp.sum()/max(1,(tp+fn).sum())),per_factor_counts=[[int(a),int(z),int(e)] for a,z,e in zip(tp,fp,fn)] if mode=="original" else None,score_ms=1000*(time.perf_counter()-st2))
    for k,ss in scores.items():
        strict=ss["original"]>1e-8
        for m,v in ss.items():
            if m!="original":strict &= ss["original"]>v+1e-8
        emit("strict",kind=k,n=len(strict),count=int(strict.sum()),controls=sorted(set(ss)-{"original"}))
    emit("done",seconds=time.perf_counter()-start,peak_rss_kib=b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss,promotion=False,translation_measured=False,official_test=0)
if __name__=="__main__":main()
