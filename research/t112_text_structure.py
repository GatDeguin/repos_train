"""T112: train-only grouped inner validation of learned textual structure.
No official dev/test poses; no corpus, text, or weights published.
Compare global ranking with identical visual inputs, edges, and parameter counts.
"""
import collections, concurrent.futures, itertools, math, re, time, unicodedata, json
import numpy as np
import t105_pair_grounding as b
import t106_motif_grounding as old
import t108_native_event as n
import t111_local_rank as rank

SEED=112
def emit(stage,**kw): print("T112 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)
def terms(s):
    w=re.findall(r"\w+",unicodedata.normalize("NFC",s.casefold()))
    return [(0,x) for x in w]+[(1,a+" "+c) for a,c in zip(w,w[1:])]
def fit_text(rows):
    # No held-out recording contributes to feature selection or IDF.
    docs=[set(terms(r["text"])) for r in rows]
    df=collections.Counter(t for d in docs for t in d)
    groups=collections.defaultdict(set)
    for r,d in zip(rows,docs):
        for t in d: groups[t].add(r["video_ref"])
    vocab=[]
    for k in (0,1):
        cand=[t for t in df if t[0]==k and len(groups[t])>=3]
        # Recurrence across recordings, not one recording's topic alone.
        vocab.extend(sorted(cand,key=lambda t:(-len(groups[t]),-df[t],t))[:128])
    idx={t:i for i,t in enumerate(vocab)}
    weights=np.asarray([math.log((1+len(docs))/(1+df[t]))+1 for t in vocab])
    def transform(s):
        counts=collections.Counter(terms(s)); x=np.zeros(256,np.float32)
        for t,c in counts.items():
            if t in idx:x[idx[t]]=(1+math.log(c))*weights[idx[t]]
        return x/max(1e-12,np.linalg.norm(x))
    return transform, vocab
def select(rows):
    # Historical training clips reconstructed conservatively, excluding all
    # their overlapping intervals from inner-validation eligibility.
    used=collections.defaultdict(list)
    for seed in (105,106,107,108,109,110,111):
        b.SEED=seed
        for g,pp in b.pair_rows(rows,"train",40):
            for p in pp: used[g].extend(p)
    allg=sorted({r["video_ref"] for r in rows if r["video_ref"]},key=lambda g:b.H("T112-reserve:"+g))
    hold=set(allg[:10])
    fitrows=[r for r in rows if r["video_ref"] not in hold]
    eligible=[r for r in rows if r["video_ref"] in hold and not any(not rank.disjoint(r,p,0.) for p in used[r["video_ref"]])]
    b.SEED=SEED
    tr=b.pair_rows(fitrows,"train",40)
    dv=b.pair_rows(eligible,"train",10)
    assert not {g for g,_ in tr}&hold
    assert {g for g,_ in dv}<=hold
    return fitrows,tr,dv,hold,len(eligible)
def main():
    st=time.perf_counter();rank.selftest()
    rows=[r for r in b.cat.read_t() if r["split"]=="train"]
    fitrows,tr,dv,hold,eligible=select(rows)
    chosen=[r for _,pp in tr+dv for p in pp for r in p]
    assert len(chosen)==len({r["id"] for r in chosen})
    emit("selection",train_rows=len(rows),text_fit_rows=len(fitrows),reserved_groups=len(hold),eligible_inner_rows=eligible,train_groups=len(tr),inner_groups=len(dv),train_pairs=len(n.pairs_flat(tr)),inner_pairs=len(n.pairs_flat(dv)),selection_sha256=b.H("\n".join(r["id"] for r in chosen)),reserved_groups_sha256=b.H("\n".join(sorted(hold))),revision=b.cat.SOURCE["lsat"]["revision"],official_dev_poses=0,test_poses=0,signer_certified=False)
    if len(dv)<6 or len(n.pairs_flat(dv))<36:
        emit("blocked",reason="insufficient grouped inner validation before acquisition");return
    word,vocab=fit_text(fitrows)
    emit("text_fit",vocabulary_size=len(vocab),unigrams=sum(t[0]==0 for t in vocab),bigrams=sum(t[0]==1 for t in vocab),vocab_sha256=b.H(json.dumps(vocab,ensure_ascii=False)),heldout_fit_rows=0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        bank=dict(zip([r["id"] for r in chosen],pool.map(n.acquire,chosen)))
    fixed={k:n.fixed(a) for k,a in bank.items()}
    def admit(groups):
        out=[]
        for g,pp in groups:
            p=[(a,c) for a,c in pp if old.valid(fixed[a["id"]]) and old.valid(fixed[c["id"]])]
            if len(p)>=2:out.append((g,p))
        return out
    tr,dv=admit(tr),admit(dv)
    emit("acquisition",selected=len(bank),downloaded=sum(a[0] is not None for a in bank.values()),bytes=sum(a[3] for a in bank.values()),native_frames=sum(len(a[0]) for a in bank.values() if a[0] is not None),errors=dict(collections.Counter(a[4] for a in bank.values() if a[4])),train_pairs=len(n.pairs_flat(tr)),inner_pairs=len(n.pairs_flat(dv)),inner_groups=len(dv),receipt_sha256=b.H("\n".join(k+":"+str(v[2]) for k,v in sorted(bank.items()))))
    if len(dv)<6 or len(n.pairs_flat(dv))<30 or len(n.pairs_flat(tr))<60:
        emit("blocked",reason="insufficient admitted groups/pairs");return
    rr,edges,orig=rank.matched_edges(tr)
    z=[n.local(*n.transformed(bank[r["id"]],"original",r["id"])) for r in rr]
    proj=n.init_projection(z);zz=[n.encode_local(q,proj) for q in z]
    vd=[r for _,a,c in n.pairs_flat(dv) for r in (a,c)]
    gg=np.asarray([b.H(g)[:16] for g,a,c in n.pairs_flat(dv)])
    ed=np.arange(len(vd)).reshape(-1,2)
    emit("matched",train_edges=len(edges),train_clips=len(rr),projection_sha256=old.digest(proj[1]),scale_sha256=old.digest(proj[0]),epochs=30)
    allres={}
    def report(kind,ss,lat,params,dig):
        strict=ss["original"]>1e-8
        for mode in n.MODES[1:]:strict &= ss["original"]>ss[mode]+1e-8
        allres[kind]=ss
        emit("model",kind=kind,parameters=params,weights_sha256=dig,strict=int(strict.sum()),inner={k:dict(old.summarize(v,gg),feature_and_score_ms=lat[k]) for k,v in ss.items()})
    for kind in ("temporal","nuisance"):
        x,y,g=old.build(tr,fixed,kind,"original",None);sc,w=b.fit(x,y);ss={};lat={}
        for mode in n.MODES:
            t=time.perf_counter();v,y,h=old.build(dv,fixed,kind,mode,None);ss[mode]=old.scores(v,y,sc,w);lat[mode]=1000*(time.perf_counter()-t)
        report(kind,ss,lat,int(w.size),old.digest(w))
    banks={};feat={}
    for mode in n.MODES:
        t=time.perf_counter();banks[mode]=n.pad(n.bank_features(dv,bank,mode,proj));feat[mode]=1000*(time.perf_counter()-t)
    for kind,vec in (("T111_rank_char",b.textvec),("rank_word_order",word),("T108_mse",b.textvec)):
        T=np.asarray([vec(r["text"]) for r in rr],float)
        td=np.asarray([vec(r["text"]) for r in vd],float)
        informative=np.linalg.norm(td[::2]-td[1::2],axis=1)>1e-8
        emit("target",kind=kind,inner_distinct=int(informative.sum()),inner_nonempty=int(np.count_nonzero(np.linalg.norm(td,axis=1)>1e-8)),inner_clips=len(td),train_nonempty=int(np.count_nonzero(np.linalg.norm(T,axis=1)>1e-8)))
        if kind=="T108_mse": P,C,loss=n.train(zz,n.text_targets(n.pairs_flat(tr)))
        else:P,C,loss=rank.fit_rank(zz,T,edges,0.)
        ss={};lat={}
        for mode,(A,W) in banks.items():
            t=time.perf_counter()
            if kind=="T108_mse":
                o,_,_=n.forward(A,W,P,C);ss[mode]=np.sum((o[::2]-o[1::2])*(td[::2]-td[1::2]),1)
            else:ss[mode]=rank.margin(A,W,td,ed,P,C,0.)
            ss[mode][~informative]=0.
            lat[mode]=feat[mode]+1000*(time.perf_counter()-t)
        report(kind,ss,lat,int(P.size+C.size),old.digest(np.r_[P.ravel(),C.ravel()]))
    for ref in ("T111_rank_char","T108_mse","temporal","nuisance"):
        d=(allres["rank_word_order"]["original"]>1e-8).astype(int)-(allres[ref]["original"]>1e-8).astype(int)
        ds=np.array([d[gg==g].sum() for g in sorted(set(gg))])
        emit("contrast",reference=ref,delta=int(ds.sum()),group_deltas=ds.tolist(),one_sided_signflip=float(np.mean([np.dot(ds,s)>=ds.sum() for s in itertools.product((-1,1),repeat=len(ds))])))
    emit("done",promotion=False,official_dev_poses=0,test_poses=0,translation_measured=False,seconds=time.perf_counter()-st,peak_rss_kib=b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss)
if __name__=="__main__":main()
