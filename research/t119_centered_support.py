"""T119: internal TRAIN-only diagnostic, centered observed geometry and independent template control.
Never opens T118 holdout, official DEV or TEST. No new signer or confirmatory claim.
"""
import collections, concurrent.futures, json, time
import numpy as np
import t118_fixed_bank as t
b,n,old,prev,p=t.b,t.n,t.old,t.prev,t.p
SEED=117

def emit(stage,**kw):
    print("T119 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)

def choose(rows):
    pool,_,prior,hold=t.select(rows)
    gs={r["video_ref"] for r in pool}
    assert not gs&hold
    groups=collections.defaultdict(list)
    for r in rows:
        if r["video_ref"] not in gs or not r["text"].strip():continue
        try:
            if 1.5<=b.duration(r)<=15:groups[r["video_ref"]].append(r)
        except (TypeError,ValueError):continue
    for g,rr in groups.items():
        seen=set(); out=[]
        for q in sorted(rr,key=lambda q:b.H("T119:"+q["id"])):
            key=(float(q["start"]),float(q["end"]))
            if key not in seen:seen.add(key);out.append(q)
        groups[g]=out
    order=sorted(groups,key=lambda g:(-len(groups[g]),b.H("T119:"+g)))
    assert len(order)==6
    train=[q for j in (0,2,3) for q in groups[order[j]]]
    dev=[q for j in (1,4,5) for q in groups[order[j]]]
    assert not {r["video_ref"] for r in train}&{r["video_ref"] for r in dev}
    assert not {r["video_ref"] for r in train+dev}&hold
    assert len({q["id"] for q in train+dev})==len(train+dev)
    emit("selection",train=len(train),dev=len(dev),train_counts=[len(groups[order[j]]) for j in (0,2,3)],
         dev_counts=[len(groups[order[j]]) for j in (1,4,5)],train_sha256=b.H("\n".join(r["id"] for r in train)),
         dev_sha256=b.H("\n".join(r["id"] for r in dev)),previous_holdout_opened=False,signer_certified=False,
         previously_used_training_recordings=True,official_dev_poses=0,test_poses=0)
    return train,dev

def train_mean(seq):
    d=seq[0].shape[-1]//2
    s=np.zeros(d,np.float64);c=np.zeros(d,np.float64)
    for q in seq:
        s+=q[:,:d].sum(0,dtype=np.float64);c+=q[:,d:].sum(0,dtype=np.float64)
    return (s/np.maximum(c,1)).astype(np.float32)

def center(q,mean):
    # No direct mask features. Mask remains a gate, and can still leak through support.
    d=len(mean);v=q[:,:d];m=q[:,d:]
    x=np.zeros_like(q)
    x[:,:d]=np.where((m>0)&np.any(v!=0,axis=1,keepdims=True),v-mean[None,:]*m,0)
    return x

def donor(q,source,mean):
    # Preserve receiver's exact mask and length; unrelated training geometry only.
    d=len(mean)
    idx=np.minimum(len(source)-1,np.arange(len(q))*len(source)//len(q))
    s=source[idx]
    geom=np.where(s[:,d:]>0,s[:,:d],mean[None,:])
    out=q.copy();out[:,:d]=geom*q[:,d:]
    return out

def selftest():
    rng=np.random.default_rng(119)
    mu=rng.normal(size=8).astype(np.float32)
    mask=(rng.random((13,8))>.3).astype(np.float32)
    v=rng.normal(size=(13,8)).astype(np.float32)*mask
    q=np.concatenate((v,mask),1)
    assert np.array_equal(center(t.template(q,mu),mu),np.zeros_like(q))
    assert np.array_equal(center(t.masked(q),mu),np.zeros_like(q))
    assert np.array_equal(center(np.zeros_like(q),mu),np.zeros_like(q))
    assert np.array_equal(center(q,mu)[:,8:],np.zeros_like(mask))
    assert np.array_equal(center(q,mu)[:,:8][mask==0],np.zeros(int((mask==0).sum())))
    d=donor(q,q[::-1],mu);assert np.array_equal(d[:,8:],mask)
    assert np.array_equal(d[:,:8][mask==0],np.zeros(int((mask==0).sum())))
    assert np.array_equal(center(q[:7],mu),center(q,mu)[:7])
    lead=q.copy();lead[:5,:8]=0
    assert np.array_equal(center(lead[:5],mu),center(lead,mu)[:5])
    emit("selftest",synthetic=True,template_zero=True,mask_only_zero=True,blank_zero=True,causal_prefix=True,donor_preserves_receiver_mask=True)

def main():
    st=time.perf_counter();selftest();t.selftest()
    rows=[r for r in b.cat.read_t() if r["split"]=="train"]
    train,dev=choose(rows);chosen=train+dev
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        bank=dict(zip([r["id"] for r in chosen],pool.map(n.acquire,chosen)))
    fx={k:n.fixed(a) for k,a in bank.items()}
    train=[r for r in train if old.valid(fx[r["id"]])]
    dev=[r for r in dev if old.valid(fx[r["id"]])]
    pairs=t.rebuild_pairs(dev)
    flat=n.pairs_flat(pairs)
    pairids=[r["id"] for _,a,c in flat for r in (a,c)]
    pairgroups=np.asarray([b.H(g)[:16] for g,_,_ in flat])
    emit("acquisition",selected=len(bank),downloaded=sum(a[0] is not None for a in bank.values()),
         bytes=sum(a[3] for a in bank.values()),native_frames=sum(len(a[0]) for a in bank.values() if a[0] is not None),
         train_clips=len(train),dev_clips=len(dev),train_groups=len({r["video_ref"] for r in train}),
         dev_groups=len({r["video_ref"] for r in dev}),pairs=len(flat),pair_groups=len(pairs),
         receipt_sha256=b.H("\n".join(k+":"+str(v[2]) for k,v in sorted(bank.items()))))
    if len(train)<200 or len(dev)<30 or len({r["video_ref"] for r in dev})<3:
        return emit("blocked",reason="insufficient admitted internal TRAIN data")
    vocab=prev.vocab(train);Y=prev.targets(train,vocab);yd=prev.targets(dev,vocab)
    if len(vocab)<5:return emit("blocked",reason="fewer than five recurrent factors",factors=len(vocab))
    emit("targets",factors=len(vocab),vocab_sha256=b.H(json.dumps(vocab,ensure_ascii=False)),
         train_nonempty=int((Y.sum(1)>0).sum()),dev_nonempty=int((yd.sum(1)>0).sum()))
    seq=[t.frames(bank[r["id"]],"original",r["id"]) for r in train]
    mean=train_mean(seq);scale=t.scale_fit(seq)
    center_scale=t.scale_fit([center(q,mean) for q in seq])
    kinds=("direct","residual","centered","template_trained","mask_trained")
    def prep(q,k):
        if k=="centered":return t.lagged(center(q,mean),center_scale,"motion")
        if k=="mask_trained":return t.lagged(q,scale,"mask")
        return t.lagged(q,scale,"motion")
    weights={}
    for k in kinds:
        samples=[prep(t.template(q,mean) if k=="template_trained" else q,k) for q in seq]
        weights[k]=t.fit(samples,Y,seed=SEED,residual=k=="residual")
        emit("fit",kind=k,params=sum(q.size for q in weights[k]),
             weights_sha256=old.digest(np.concatenate([q.ravel() for q in weights[k]])))
    # Historical scratch architecture, refit on the same training partition.
    z=[n.local(*n.transformed(bank[r["id"]],"original",r["id"])) for r in train]
    sp=n.init_projection(z);zz=[n.encode_local(q,sp) for q in z]
    weights["scratch"]=p.fit(*n.pad(zz),Y)
    U=np.asarray([prev.nuisance(r,bank[r["id"]],"original") for r in train])
    mu=U.mean(0);sd=np.maximum(U.std(0),.05)
    weights["nuisance"]=p.fit(*n.pad([q[None,:] for q in np.clip((U-mu)/sd,-8,8)]),Y)
    idx={r["id"]:i for i,r in enumerate(dev)}
    pi=np.asarray([idx[q] for q in pairids],dtype=int)
    scores=collections.defaultdict(dict)
    raw=[t.frames(bank[r["id"]],"original",r["id"]) for r in dev]
    modes=list(n.MODES)+["training_mean_geometry","unrelated_train_geometry"]
    for mode in modes:
        start=time.perf_counter()
        # wrong_video is a cyclic permutation within each recording, independently of labels.
        by=collections.defaultdict(list)
        for i,r in enumerate(dev):by[r["video_ref"]].append(i)
        swap={i:ids[(j+1)%len(ids)] for ids in by.values() for j,i in enumerate(ids)}
        chosen_i=[swap[i] if mode=="wrong_video" else i for i in range(len(dev))]
        if mode=="training_mean_geometry":ss=[t.template(q,mean) for q in raw]
        elif mode=="unrelated_train_geometry":
            ss=[donor(q,seq[int(b.H("T119-donor:"+r["id"])[:8],16)%len(seq)],mean) for q,r in zip(raw,dev)]
        else:ss=[t.frames(bank[dev[j]["id"]],mode,r["id"]) for j,r in zip(chosen_i,dev)]
        feat_ms=(time.perf_counter()-start)*1000
        for k in kinds+("scratch","nuisance"):
            st2=time.perf_counter()
            if k in kinds:
                # The independent template baseline receives only the template even for original.
                a=[prep(t.template(q,mean) if k=="template_trained" else q,k) for q in ss]
                o=t.predict(a,weights[k],residual=k=="residual")
                if k=="centered":active=np.asarray([np.any(q!=0) for q in a])
                elif k=="residual":active=np.asarray([np.any(q!=t.masked(q)) for q in a])
                else:active=np.ones(len(dev),bool)
            elif mode in ("training_mean_geometry","unrelated_train_geometry"):
                continue # native scratch/nuisance do not accept handcrafted feature tensors
            elif k=="scratch":
                v=[n.encode_local(n.local(*n.transformed(bank[dev[j]["id"]],mode,r["id"])),sp) for j,r in zip(chosen_i,dev)]
                P,C,B=weights[k];o=n.forward(*n.pad(v),P,C)[0]+B;active=np.ones(len(dev),bool)
            else:
                uu=np.asarray([prev.nuisance(r,bank[dev[j]["id"]],mode) for j,r in zip(chosen_i,dev)])
                P,C,B=weights[k];o=n.forward(*n.pad([q[None,:] for q in np.clip((uu-mu)/sd,-8,8)]),P,C)[0]+B
                active=np.ones(len(dev),bool)
            if k in ("centered","residual"):
                # Abstain explicitly rather than exposing constant bias on empty geometry.
                pair_active=active[pi[::2]]&active[pi[1::2]]
            else:pair_active=np.ones(len(flat),bool)
            pair_o=o[pi];pair_y=yd[pi]
            margin=np.sum((pair_o[::2]-pair_o[1::2])*(pair_y[::2]-pair_y[1::2]),1)
            margin=np.where(pair_active,margin,0.)
            scores[k][mode]=margin
            met=prev.factor_metrics(o,yd)
            order=np.argsort(-o,axis=1,kind="stable")
            met["gated_hits_at_1_3_5"]=[int(((np.take_along_axis(yd,order[:,:kk],1).sum(1)>0)&active).sum()) for kk in (1,3,5)]
            met["gated_emitted_factors"]=int(((o>=0)&active[:,None]).sum())
            met["geometry_abstentions"]=int((~active).sum())
            pred=(o>=0)&active[:,None];actual=yd>0
            tp=(pred&actual).sum(0);fp=(pred&~actual).sum(0);fn=(~pred&actual).sum(0)
            met["gated_micro_precision"]=float(tp.sum()/max(1,(tp+fp).sum()))
            met["gated_micro_recall"]=float(tp.sum()/max(1,(tp+fn).sum()))
            met["gated_macro_f1"]=float(np.mean(2*tp[actual.any(0)]/np.maximum(1,(2*tp+fp+fn)[actual.any(0)]))) if actual.any() else 0.
            met["clip_coverage"]=float(active.mean())
            if mode=="original":
                met["per_factor_counts"]=[[int(a),int(c),int(e)] for a,c,e in zip(tp,fp,fn)]
                met["per_recording"]={b.H(g)[:16]:prev.factor_metrics(o[ids],yd[ids]) for g,ids in by.items()}
            result=old.summarize(margin,pairgroups) if len(flat) else None
            emit("evaluation",kind=k,mode=mode,factors=met,pairs=result,feature_and_score_ms=feat_ms+(time.perf_counter()-st2)*1000)
    for k,s in scores.items():
        strict=s["original"]>1e-8
        for mode,margins in s.items():
            if mode!="original":strict &= s["original"]>margins+1e-8
        emit("strict",kind=k,n=len(strict),count=int(strict.sum()),controls=sorted(set(s)-{"original"}))
    emit("done",seconds=time.perf_counter()-st,peak_rss_kib=b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss,
         promotion=False,translation_measured=False,official_dev_poses=0,test_poses=0)
if __name__=="__main__":main()
