"""T67: natural LSA-T matched-support signed path pilot. No corpus/weights export."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
import collections,random,json,sys,pathlib,hashlib,time
import numpy as np
import torch
from torch.nn import functional as F
import t60_causal_alignment as p
from t67_signed_path import *
SEEDS=(671203,671204)
ALPHAS=(.01,.1,1.,10.)
CONDS=("original","global_reverse","reverse","shuffle","track_shuffle","static","zero","independent_original")
# Intersection of actual FIT recording hashes reported by T63 residual and T64;
# no claim of blindness to earlier project stages.
CANDIDATES={"65f7b9eba79f5dad","77bb26d8103a5207","ce67537e3a6759ae","d241ad24b3fc6a73","ee95e46f7dc8bcb8","f5a1b41199f3dc14","f9e7021b07d1853a","fa47af0f446ad8ce"}
def emit(tag,x):p.emit("T67_"+tag,x)
def h(s):return p.sha(s.encode())
def plan(raw):
    assert p.sha(raw)==p.old.ANNOT_SHA
    rr=[q for r in p.data.read_t(raw) if r["split"]=="train" and (q:=p.old.eligible(r)) is not None]
    counts=collections.Counter(r["video_ref"] for r in rr)
    keys=sorted(k for k,n in counts.items() if n>=30);random.Random(p.old.SEED).shuffle(keys)
    retired=set()
    for k in keys:
        retired.add(k)
        if len(retired)>=6 and sum(counts[e] for e in retired)>=440:break
    g60=sorted(set(counts)-retired,key=lambda k:h("T60"+k))
    g62=sorted(set(g60[12:]),key=lambda k:h("T62"+k))
    pool=set(g62[12:]);excluded=retired|set(g60[:12])|set(g62[:12])
    cand=sorted((k for k in pool if h(k)[:16] in CANDIDATES),key=lambda k:h("T67"+k))
    assert len(cand)==8
    groups={"holdout":set(cand[:4]),"cal":set(cand[4:]),"fit":pool-set(cand)}
    assert all(not (v&excluded) for v in groups.values())
    seen=set();pp={}
    for stage,limit in (("holdout",24),("cal",24),("fit",180)):
        pp[stage]=p.old.pair_select([r for r in rr if r["video_ref"] in groups[stage]],limit,671200+len(seen),seen)
        assert len(pp[stage])>=({"holdout":18,"cal":18,"fit":100}[stage]),stage
        seen.update(r["text_hash"] for pair in pp[stage] for r in pair["members"])
    ids={s:[r["id"] for pair in v for r in pair["members"]] for s,v in pp.items()}
    assert len(set(sum(ids.values(),[])))==sum(map(len,ids.values()))
    emit("PROTOCOL",{"pairs":{s:len(v) for s,v in pp.items()},"recordings":{s:sorted({h(q["episode"])[:16] for q in v}) for s,v in pp.items()},"annotation_sha256":p.old.ANNOT_SHA,"source_revision":p.old.REV,"plan_sha256":p.sha(json.dumps(ids,sort_keys=True).encode()),"historical_train_only":True,"not_global_blind":True,"excluded_prior_groups":len(excluded),"seeds":SEEDS,"alphas":ALPHAS,"arms":list(ARMS),"lags_frames":LAGS,"sampling":"16Hz past-index sampling then matched equal-length full-clip normalized positions, common mask; not physical cadence after matching; pair-dependent diagnostic not deployable","selection":"maximum CAL strict, then minimum CAL MSE, then smallest alpha","script_sha256":p.sha(pathlib.Path(__file__).read_bytes()),"core_sha256":p.sha(pathlib.Path(__file__).with_name("t67_signed_path.py").read_bytes())})
    return pp
def bank(raw,pairs,mp,kind,seed):
    X=collections.defaultdict(list);obs=[];integrity=[];stats={"native_sampled_frames":0,"matched_frames":0,"observed_points_before":0,"observed_points_after":0,"changed_points":0,"admitted_before":0,"admitted_after":0}
    for pair in pairs:
        src=[sample(*raw[r["id"]]) for r in pair["members"]]
        stats["native_sampled_frames"]+=sum(len(x) for x,m in src);stats["observed_points_before"]+=sum(int(m.sum()) for x,m in src);stats["admitted_before"]+=sum(admitted(m) for x,m in src)
        ab=src if kind=="independent_original" else match(*src)
        stats["matched_frames"]+=sum(len(x) for x,m in ab);stats["observed_points_after"]+=sum(int(m.sum()) for x,m in ab);stats["admitted_after"]+=sum(admitted(m) for x,m in ab)
        for (x,m),r in zip(ab,pair["members"]):
            q,v=control(x,m,"original" if kind=="independent_original" else kind,np.random.default_rng(int(h(r["id"]+str(seed))[:8],16)))
            stats["changed_points"]+=int(((q!=x).any(-1)&m).sum())
            f=features(q,v,mp)
            for k,t in f.items():X[k].append(t)
            obs.append(admitted(v));integrity.append(geom_valid(q,v))
    X={k:np.stack(v) for k,v in X.items()}
    if kind!="independent_original":assert np.array_equal(X["nuisance"][::2],X["nuisance"][1::2])
    return X,np.array(obs),np.array(integrity),stats
def target(pp,words,idf,center):
    y,z,s=p.targets(pp,words,idf);z=F.normalize(z-center,dim=-1)
    return z.numpy().astype(np.float64), (s&((z[::2]-z[1::2]).norm(dim=-1)>1e-6)).numpy()
def report(model,B,arm,T,pairs,detail=False):
    X,obs,integ,stats=B;z,sup=T
    out,S=scores(model,X,arm,z);ok=sup&obs.reshape(-1,2).all(1)
    st,win,tie,wrong,margin=decisions(S,ok)
    safe=ok&integ.reshape(-1,2).all(1)
    # Geometry gate is separate from raw diagnostic and applies equally to all heads.
    res={"pairs":len(pairs),"supported":int(sup.sum()),"admitted_pairs":int(ok.sum()),"strict":int(st.sum()),"assigned":int(win.sum()),"ties":int(tie.sum()),"wrong":int(wrong.sum()),"geometry_safe_pairs":int(safe.sum()),"geometry_safe_strict":int((st&safe).sum()),"clips":len(obs),"observed_clips":int(obs.sum()),"geometry_safe_clips":int(integ.sum()),"mse":float(np.mean((out[np.repeat(ok,2)]-z[np.repeat(ok,2)])**2)) if ok.any() else None,"mean_margin":float(margin[ok].mean()) if ok.any() else None,"intervention":stats}
    if detail:
        res["pair_rows"]=[{"pair":i,"recording":h(q["episode"])[:16],"supported":bool(sup[i]),"admitted":bool(ok[i]),"geometry_safe":bool(safe[i]),"scores":S[i].tolist()} for i,q in enumerate(pairs)]
    return res
def digest(model):
    sc,w=model;hh=hashlib.sha256()
    for k,v in sorted(sc.items()):hh.update(k.encode());hh.update(np.ascontiguousarray(v).tobytes())
    hh.update(np.ascontiguousarray(w).tobytes());return hh.hexdigest()
def main():
    torch.set_num_threads(2);emit("SMOKE",smoke())
    pp=plan(p.DL.fetch(p.data.SOURCE["lsat"]["annotations"],24*1024*1024).body)
    words,idf=p.vocab(pp["fit"]);_,z0,_=p.targets(pp["fit"],words,idf);center=z0.mean(0)
    tar={s:target(v,words,idf,center) for s,v in pp.items()}
    emit("TEXT_SUPPORT",{"vocab":len(words),"supported":{s:int(t[1].sum()) for s,t in tar.items()}})
    fit=p.acquire(pp["fit"],"fit");cal=p.acquire(pp["cal"],"cal")
    models={};mps={}
    for seed in SEEDS:
        mp=maps(seed);mps[seed]=mp
        Fbank=bank(fit,pp["fit"],mp,"original",seed);Cbank=bank(cal,pp["cal"],mp,"original",seed)
        emit("BANK",{"seed":seed,"fit":Fbank[3],"cal":Cbank[3]})
        z,sup=tar["fit"];ok=sup&Fbank[1].reshape(-1,2).all(1)
        assert ok.sum()>=50 and (tar["cal"][1]&Cbank[1].reshape(-1,2).all(1)).sum()>=12
        sign=np.ones(len(z));sign[np.random.default_rng(seed).permutation(len(z))[:len(z)//2]]=-1
        for arm in ARMS:
            best=None
            for alpha in ALPHAS:
                model=fit_model(Fbank[0],z,ok,arm,sign,alpha)
                r=report(model,Cbank,arm,tar["cal"],pp["cal"])
                emit("CAL",{"seed":seed,"arm":arm,"alpha":alpha,**r})
                key=(r["strict"],-r["mse"],-alpha)
                if best is None or key>best[0]:best=(key,model,alpha)
            models[seed,arm]=best[1]
            emit("FROZEN",{"seed":seed,"arm":arm,"alpha":best[2],"model_sha256":digest(best[1]),"fit_admitted_pairs":int(ok.sum()),"random_sign_sha256":p.sha(sign.tobytes())})
    del fit,cal,Fbank,Cbank
    emit("ALL_FROZEN",{"models":len(models),"holdout_geometry_opened":False,"official_test_opened":False})
    hold=p.acquire(pp["holdout"],"holdout")
    for seed in SEEDS:
        for kind in CONDS:
            b=bank(hold,pp["holdout"],mps[seed],kind,seed)
            for arm in ARMS:
                r=report(models[seed,arm],b,arm,tar["holdout"],pp["holdout"],True)
                if arm=="nuisance" and kind!="independent_original":assert r["ties"]==r["admitted_pairs"] and not r["strict"]
                if arm!="nuisance" and kind=="zero":assert r["ties"]==r["admitted_pairs"] and not r["strict"] and not r["geometry_safe_pairs"]
                if arm=="odd_only" and kind=="static":assert r["ties"]==r["admitted_pairs"]
                emit("RESULT",{"seed":seed,"arm":arm,"condition":kind,**r})
        for arm in ARMS:emit("EMPTY",{"seed":seed,"arm":arm,"pairs":len(pp["holdout"]),"strict":0,"emitted":0,"abstained":2*len(pp["holdout"]),"no_forward":True})
    emit("COMPLETE",{"models":len(models),"official_test_opened":False,"promotion":False,"weights_or_corpus_export":False,"scope":"natural weak pair association, not translation"})
if __name__=="__main__":
    if "--smoke" in sys.argv:emit("SMOKE",smoke())
    else:main()
