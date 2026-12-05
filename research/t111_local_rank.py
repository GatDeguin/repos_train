"""T111: same-bank global vs localized contrastive ranking, no test evaluation."""
import numpy as np
import t105_pair_grounding as b
import t106_motif_grounding as old
import t108_native_event as n
import collections, concurrent.futures, itertools, time, math, json

SEED=111
TEMP=.15
LOCAL_TEMP=.20
def emit(stage,**kw):print("T111 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)
def disjoint(a,c,gap=1.):
    return float(a["end"])+gap<=float(c["start"]) or float(c["end"])+gap<=float(a["start"])
def match(a,c):
    da,dc=b.duration(a),b.duration(c)
    return max(da,dc)<=1.22*min(da,dc) and disjoint(a,c) and np.linalg.norm(b.textvec(a["text"])-b.textvec(c["text"]))>=.45

def select(rows):
    ex=set(); intervals=collections.defaultdict(list)
    for seed in (105,106,108,109,110):
        b.SEED=seed
        prev=b.pair_rows([r for r in rows if r["id"] not in ex],"dev",8)
        for g,pp in prev:
            for p in pp:
                for r in p:
                    ex.add(r["id"]);intervals[g].append(r)
    b.SEED=106;tr=b.pair_rows(rows,"train",40)
    buckets=collections.defaultdict(list)
    for r in rows:
        if r["split"]!="dev" or r["id"] in ex or not r["video_ref"] or not r["text"].strip():continue
        try:
            if not 1.5<=b.duration(r)<=15:continue
            if any(not disjoint(r,a,0.) for a in intervals[r["video_ref"]]):continue
        except (TypeError,ValueError):continue
        buckets[r["video_ref"]].append(r)
    dv=[]
    for g,rr in sorted(buckets.items(),key=lambda p:b.H(str(SEED)+p[0])):
        rr=sorted(rr,key=lambda r:(b.duration(r),b.H(r["id"])))
        used=set(); pp=[]
        for i,a in enumerate(rr):
            if a["id"] in used:continue
            for c in rr[i+1:]:
                if c["id"] in used or not match(a,c):continue
                # Prevent overlap also with previously selected clips within this new bank.
                if any(not disjoint(q,r,0.) for q in (a,c) for p in pp for r in p):continue
                used.update((a["id"],c["id"]));pp.append((a,c));break
            if len(pp)>=6:break
        if len(pp)>=2:dv.append((g,pp))
    assert not {g for g,_ in tr}&{g for g,_ in dv}
    assert not {r["id"] for _,pp in dv for p in pp for r in p}&ex
    return tr,dv,ex

def matched_edges(groups):
    rows=[]; edges=[]; orig=[]
    for _,pp in groups:
        lo=len(rows); rr=[r for p in pp for r in p];rows.extend(rr)
        orig.extend((lo+i,lo+i+1) for i in range(0,len(rr),2))
        for i,a in enumerate(rr):
            for j in range(i+1,len(rr)):
                if match(a,rr[j]):edges.append((lo+i,lo+j))
    assert set(orig)<=set(edges)
    return rows,np.asarray(edges),np.asarray(orig)

def scores_and_grad(A,W,T,P,C,alpha,ds=None):
    # Independent clips, no access to the counterpart inside the encoder.
    H=np.tanh(A@P); c0,c1=C[:32],C[32:]
    v0=T@c0.T;v1=T@c1.T
    s=np.einsum("bth,bh->bt",H,v0); w0=W[:,:,0];w1=W[:,:,1]
    # log mean exp: normalized by number of valid windows; no padding leakage.
    z=np.where(w0>0,s/LOCAL_TEMP,-np.inf)
    mx=z.max(1,keepdims=True)
    u=np.exp(z-mx)*w0; den=u.sum(1,keepdims=True)
    soft=u/den
    lse=LOCAL_TEMP*(mx[:,0]+np.log(den[:,0]))
    q=(1-alpha)*np.sum(s*w0,1)+alpha*lse+np.einsum("bth,bh,bt->b",H,v1,w1)
    if ds is None:return q
    coef=(1-alpha)*w0+alpha*soft
    g0=np.einsum("bt,bth->bh",coef,H).T@(T*ds[:,None])
    g1=np.einsum("bt,bth->bh",w1,H).T@(T*ds[:,None])
    gh=(coef[:,:,None]*v0[:,None,:]+w1[:,:,None]*v1[:,None,:])*ds[:,None,None]*(1-H*H)
    gp=A.reshape(-1,A.shape[-1]).T@gh.reshape(-1,32)
    return q,gp,np.concatenate((g0,g1),axis=0)

def margin(A,W,T,edges,P,C,alpha,gradient=False):
    i,j=edges.T
    ids=np.concatenate((i,j,i,j)); text=T[np.concatenate((i,j,j,i))]
    signs=np.repeat([1.,1.,-1.,-1.],len(i))
    q=scores_and_grad(A[ids],W[ids],text,P,C,alpha)
    m=(q*signs).reshape(4,-1).sum(0)
    if not gradient:return m
    loss=float(np.mean(np.logaddexp(0,-m/TEMP)))
    dm=-np.exp(-np.logaddexp(0,m/TEMP))/(TEMP*len(m))
    _,gp,gc=scores_and_grad(A[ids],W[ids],text,P,C,alpha,np.tile(dm,4)*signs)
    return loss,gp,gc

def fit_rank(z,T,edges,alpha):
    A,W=n.pad(z); A=A.astype(np.float64);W=W.astype(np.float64)
    rng=np.random.default_rng(n.SEED)
    P=rng.normal(0,.12,(A.shape[-1],32));C=rng.normal(0,.03,(64,T.shape[1]))
    params=[P,C];ms=[np.zeros_like(p) for p in params];vs=[np.zeros_like(p) for p in params]
    step=0
    for epoch in range(30):
        for ids in np.array_split(rng.permutation(len(edges)),math.ceil(len(edges)/16)):
            loss,gp,gc=margin(A,W,T,edges[ids],P,C,alpha,True)
            step+=1
            for p,g,m,v in zip(params,[gp,gc],ms,vs):
                g=g+1e-4*p
                m[:]=.9*m+.1*g;v[:]=.999*v+.001*g*g
                p-=.003*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    assert all(np.isfinite(p).all() for p in params)
    return P,C,loss

def selftest():
    rng=np.random.default_rng(SEED)
    z=[rng.normal(size=(k,4)) for k in (3,5,2,4)]
    A,W=n.pad(z); A=A.astype(float);W=W.astype(float)
    T=rng.normal(size=(4,7)); P=rng.normal(size=(4,32))*.1;C=rng.normal(size=(64,7))*.1
    e=np.array([[0,1],[2,3],[1,3]])
    errors=[]
    for alpha in (0.,.5):
        loss,gp,gc=margin(A,W,T,e,P,C,alpha,True)
        for p,g,idx in ((P,gp,(0,2)),(P,gp,(3,31)),(C,gc,(0,1)),(C,gc,(40,5))):
            orig=p[idx];eps=1e-5
            p[idx]=orig+eps;u=margin(A,W,T,e,P,C,alpha,True)[0]
            p[idx]=orig-eps;v=margin(A,W,T,e,P,C,alpha,True)[0]
            p[idx]=orig;errors.append(abs((u-v)/(2*eps)-g[idx]))
        s=margin(A,W,T,e,P,C,alpha)
        assert np.allclose(s,margin(A,W,T,e[:,::-1],P,C,alpha))
        assert np.allclose(margin(A*0,W,T,e,P,C,alpha),0,atol=1e-7)
        A2=np.pad(A,((0,0),(0,3),(0,0)),constant_values=100.)
        W2=np.pad(W,((0,0),(0,3),(0,0)))
        assert np.allclose(s,margin(A2,W2,T,e,P,C,alpha))
    assert max(errors)<1e-6
    emit("selftest",synthetic=True,gradient_max_abs_error=max(errors),pair_swap_invariant=True,padding_invariant=True,blank_tie=True)

def main():
    st=time.perf_counter();selftest()
    rows=[r for r in b.cat.read_t() if r["split"]!="test"]
    tr,dv,ex=select(rows)
    chosen=[r for _,pp in tr+dv for p in pp for r in p]
    assert len(chosen)==len({r["id"] for r in chosen})
    emit("selection",train_pairs=len(n.pairs_flat(tr)),dev_pairs=len(n.pairs_flat(dv)),dev_groups=len(dv),excluded_dev=len(ex),selection_sha256=b.H("\n".join(r["id"] for r in chosen)),revision=b.cat.SOURCE["lsat"]["revision"],test_poses=0,signer_certified=False)
    if len(dv)<4 or len(n.pairs_flat(dv))<16:
        emit("blocked",reason="insufficient fresh development groups/pairs before acquisition");return
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        bank=dict(zip([r["id"] for r in chosen],pool.map(n.acquire,chosen)))
    fixed={k:n.fixed(a) for k,a in bank.items()}
    def admit(groups):
        return [(g,p) for g,pp in groups if len(p:=[(a,c) for a,c in pp if old.valid(fixed[a["id"]]) and old.valid(fixed[c["id"]])])>=2]
    tr,dv=admit(tr),admit(dv)
    emit("acquisition",selected=len(bank),downloaded=sum(a[0] is not None for a in bank.values()),bytes=sum(a[3] for a in bank.values()),native_frames=sum(len(a[0]) for a in bank.values() if a[0] is not None),errors=dict(collections.Counter(a[4] for a in bank.values() if a[4])),train_pairs=len(n.pairs_flat(tr)),dev_pairs=len(n.pairs_flat(dv)),dev_groups=len(dv),receipt_sha256=b.H("\n".join(k+":"+str(v[2]) for k,v in sorted(bank.items()))))
    if len(n.pairs_flat(tr))<60 or len(dv)<4 or len(n.pairs_flat(dv))<16:
        emit("blocked",reason="insufficient admitted development groups/pairs");return
    rr,edges,orig=matched_edges(tr);T=np.asarray([b.textvec(r["text"]) for r in rr],float)
    yy=n.text_targets(n.pairs_flat(tr));yd=n.text_targets(n.pairs_flat(dv))
    z=[n.local(*n.transformed(bank[r["id"]],"original",r["id"])) for r in rr]
    proj=n.init_projection(z);zz=[n.encode_local(q,proj) for q in z]
    gg=np.asarray([b.H(g)[:16] for g,a,c in n.pairs_flat(dv)])
    vd=[r for _,a,c in n.pairs_flat(dv) for r in (a,c)]
    td=np.asarray([b.textvec(r["text"]) for r in vd],float)
    ed=np.arange(len(vd)).reshape(-1,2)
    emit("matched",train_edges=len(edges),train_original_pairs=len(orig),train_clips=len(rr),projection_sha256=old.digest(proj[1]),scale_sha256=old.digest(proj[0]),epochs=30)
    allres={}
    def report(kind,ss,lat,params,dig):
        strict=ss["original"]>1e-8
        for mode in n.MODES[1:]:strict &= ss["original"]>ss[mode]+1e-8
        allres[kind]=ss
        emit("model",kind=kind,parameters=params,weights_sha256=dig,strict=int(strict.sum()),dev={k:dict(old.summarize(v,gg),feature_and_score_ms=lat[k]) for k,v in ss.items()})
    for kind in ("temporal","nuisance"):
        x,y,g=old.build(tr,fixed,kind,"original",None);sc,w=b.fit(x,y);ss={};lat={}
        for mode in n.MODES:
            t=time.perf_counter();v,y,h=old.build(dv,fixed,kind,mode,None);ss[mode]=old.scores(v,y,sc,w);lat[mode]=1000*(time.perf_counter()-t)
        report(kind,ss,lat,int(w.size),old.digest(w))
    banks={}; feat={}
    for mode in n.MODES:
        t=time.perf_counter();banks[mode]=n.pad(n.bank_features(dv,bank,mode,proj));feat[mode]=1000*(time.perf_counter()-t)
    # Global and local ranking use exactly the same edges and optimization schedule.
    for kind,alpha in (("T108_mse",None),("rank_global",0.),("rank_local",.5)):
        if alpha is None:P,C,loss=n.train(zz,yy)
        else:P,C,loss=fit_rank(zz,T,edges,alpha)
        emit("fit",kind=kind,last_batch_loss=loss,train_edges=len(orig) if alpha is None else len(edges))
        ss={};lat={}
        for mode,(A,W) in banks.items():
            t=time.perf_counter()
            if alpha is None:
                o,_,_=n.forward(A,W,P,C);ss[mode]=np.sum((o[::2]-o[1::2])*yd,1)
            else:ss[mode]=margin(A,W,td,ed,P,C,alpha)
            lat[mode]=feat[mode]+1000*(time.perf_counter()-t)
        report(kind,ss,lat,int(P.size+C.size),old.digest(np.r_[P.ravel(),C.ravel()]))
    for kind in ("rank_global","rank_local"):
        for ref in ("T108_mse","temporal","nuisance")+(("rank_global",) if kind=="rank_local" else ()):
            d=(allres[kind]["original"]>1e-8).astype(int)-(allres[ref]["original"]>1e-8).astype(int)
            ds=np.array([d[gg==g].sum() for g in sorted(set(gg))])
            emit("contrast",kind=kind,reference=ref,delta=int(ds.sum()),group_deltas=ds.tolist(),one_sided_signflip=float(np.mean([np.dot(ds,s)>=ds.sum() for s in itertools.product((-1,1),repeat=len(ds))])))
    emit("done",promotion=False,test_poses=0,translation_measured=False,seconds=time.perf_counter()-st,peak_rss_kib=b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss)
if __name__=="__main__":main()
