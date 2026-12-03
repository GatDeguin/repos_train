"""T68: recurrence-constrained local caption cues on real LSA-T TRAIN.
No full corpus or raw captions/poses/weights exported. Not free translation."""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections,random,json,pathlib,sys,math,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import t60_causal_alignment as p
import t67_train_path as previous
from t67_signed_path import sample,match,control,geom_valid
from t68_local_cues import Model,ARMS,collate,obs_mask,loss_fn,matrices,margins,smoke
SEEDS=(681203,681204)
EPOCHS=6
CONDS=("original","static","reverse","shuffle","track_shuffle","zero","matched_original","matched_reverse")
EPS=1e-6
def emit(tag,value):p.emit("T68_"+tag,value)
def h(s):return p.sha(s.encode())
def prior_plans(rr):
    counts=collections.Counter(r["video_ref"] for r in rr)
    keys=sorted(k for k,n in counts.items() if n>=30);random.Random(p.old.SEED).shuffle(keys)
    retired=set()
    for k in keys:
        retired.add(k)
        if len(retired)>=6 and sum(counts[e] for e in retired)>=440:break
    g60=sorted(set(counts)-retired,key=lambda k:h("T60"+k))
    g62=sorted(set(g60[12:]),key=lambda k:h("T62"+k))
    pool=set(g62[12:]);out={}
    for name,n,lim,seed in (("T63",5,144,631200),("T64",4,180,641200)):
        groups=sorted(pool,key=lambda k:h(name+k))
        gs={"holdout":set(groups[:n]),"cal":set(groups[n:2*n]),"fit":set(groups[2*n:])}
        seen=set();pp={}
        for stage,N in (("holdout",6*n),("cal",6*n),("fit",lim)):
            pp[stage]=p.old.pair_select([r for r in rr if r["video_ref"] in gs[stage]],N,seed+len(seen),seen)
            seen.update(r["text_hash"] for q in pp[stage] for r in q["members"])
        out[name]=pp
    return out
def plan(raw):
    assert p.sha(raw)==p.old.ANNOT_SHA
    rr=[q for r in p.data.read_t(raw) if r["split"]=="train" and (q:=p.old.eligible(r)) is not None]
    t67=previous.plan(raw);prior=prior_plans(rr);prior["T67"]=t67
    excluded={r["id"] for plan in prior.values() for pairs in plan.values() for q in pairs for r in q["members"]}
    groups={s:{q["episode"] for q in v} for s,v in t67.items()}
    assert all(not(groups[a]&groups[b]) for a in groups for b in groups if a!=b)
    seen=set();pp={}
    for stage,N in (("holdout",30),("cal",30),("fit",240)):
        rows=[r for r in rr if r["video_ref"] in groups[stage] and r["id"] not in excluded]
        pp[stage]=p.old.pair_select(rows,N,681200+len(seen),seen)
        seen.update(r["text_hash"] for q in pp[stage] for r in q["members"])
    ids={s:[r["id"] for q in v for r in q["members"]] for s,v in pp.items()}
    assert len(set(sum(ids.values(),[])))==sum(map(len,ids.values())) and not(set(sum(ids.values(),[]))&excluded)
    emit("PLAN",{"pairs":{s:len(v) for s,v in pp.items()},"recordings":{s:sorted({h(q["episode"])[:16] for q in v}) for s,v in pp.items()},"excluded_recent_ids":len(excluded),"prior_pair_counts":{k:{s:len(v) for s,v in t.items()} for k,t in prior.items()},"prior_clip_overlap":0,"historical_train_only":True,"not_global_blind":True,"new_signer_claim":False,"source_revision":p.old.REV,"annotation_sha256":p.old.ANNOT_SHA,"plan_sha256":p.sha(json.dumps(ids,sort_keys=True).encode()),"selection":"CAL strict, then CAL BCE+contrast, earliest epoch; original independent clips","seeds":SEEDS,"epochs":EPOCHS,"arms":ARMS,"source_code_sha256":p.sha(pathlib.Path(__file__).read_bytes()),"local_code_sha256":p.sha(pathlib.Path(__file__).with_name("t68_local_cues.py").read_bytes())})
    assert all(len(pp[s])>=n for s,n in (("fit",120),("cal",18),("holdout",18))),"insufficient frozen panel"
    return pp
def text_fit(pairs):
    counts=collections.Counter();groups=collections.defaultdict(set)
    for q in pairs:
        for r in q["members"]:
            for w in r["words"]:counts[w]+=1;groups[w].add(q["episode"])
    words=sorted((w for w in counts if counts[w]>=5 and len(groups[w])>=3),key=lambda w:(-counts[w],w))[:256]
    assert len(words)>=24
    n=2*len(pairs)
    idf=torch.tensor([math.log((n+1)/(counts[w]+1))+1 for w in words])
    prob=torch.tensor([(counts[w]+.5)/(n+1) for w in words])
    prior=torch.logit(prob)
    weight=((1-prob)/prob).sqrt().clamp(1,6)
    return words,idf,prior,weight
def targets(pairs,words,idf,center=None):
    y,z,s=p.targets(pairs,words,idf)
    if center is not None:z=F.normalize(z-center,dim=-1);s=s&((z[::2]-z[1::2]).norm(dim=-1)>EPS)
    return y,z,s
def views(bank,pairs,condition,seed):
    ff=[];ge=[];changed=total=before=after=0
    for q in pairs:
        seq=[sample(*bank[r["id"]]) for r in q["members"]]
        before+=sum(int(m.sum()) for x,m in seq)
        if condition.startswith("matched_"):seq=match(*seq)
        kind=condition.removeprefix("matched_")
        for (x,m),r in zip(seq,q["members"]):
            z,v=control(x,m,kind,np.random.default_rng(int(h(r["id"]+str(seed))[:8],16)))
            changed+=int(((z!=x).any(-1)&m).any(-1).sum());total+=len(x);after+=int(v.sum())
            ff.append((z,v));ge.append(geom_valid(z,v))
    return ff,np.asarray(ge),{"modified_frames":changed,"frames":total,"point_observations_before":before,"point_observations_after":after}
def shuffle_targets(pairs,support,seed):
    groups=collections.defaultdict(list)
    for i,q in enumerate(pairs):
        if support[i]:groups[q["episode"]].append(i)
    rng=np.random.default_rng(seed);perm=np.arange(len(pairs))
    for v in groups.values():
        v=rng.permutation(v);perm[v]=np.roll(v,1)
    ix=np.stack((2*perm,2*perm+1),1).ravel()
    return torch.as_tensor(ix),int(np.sum(perm!=np.arange(len(pairs))))
@torch.inference_mode()
def evaluate(net,ff,T,prior,weight,detail=False,paired=None,geometry=None):
    net.eval();y,z,support=T;out=[];ad=[];started=time.perf_counter()
    for i in range(0,len(ff),16):
        q,a=net(*collate(ff[i:i+16]));out.append(q);ad.append(a)
    score=torch.cat(out);adm=torch.cat(ad);S=matrices(score,z);g=margins(S);ok=support&adm.reshape(-1,2).all(1)
    strict=(g>EPS).all(-1)&ok;mg=(g[:,0]+g[:,1])/2
    win=(mg>EPS)&ok;tie=(mg.abs()<=EPS)&ok;wrong=(mg< -EPS)&ok
    loss,_=loss_fn(score,adm,y,z,support,prior,weight)
    exclusive=(y[::2]!=y[1::2])&ok[:,None]
    delta=(score[::2]-score[1::2])*(y[::2]-y[1::2])
    cue_win=(delta>EPS)&exclusive;cue_tie=(delta.abs()<=EPS)&exclusive
    ix=(adm&(y.sum(-1)>0))
    ranks=(score+prior).topk(min(5,score.shape[-1]),-1).indices
    hits=y.gather(1,ranks)*ix[:,None]
    res={"pairs":len(ok),"supported":int(support.sum()),"admitted_pairs":int(ok.sum()),"strict":int(strict.sum()),"assigned":int(win.sum()),"ties":int(tie.sum()),"wrong":int(wrong.sum()),"admitted_clips":int(adm.sum()),"clips":len(adm),"loss":float(loss),"cue_total":int(exclusive.sum()),"cue_wins":int(cue_win.sum()),"cue_ties":int(cue_tie.sum()),"top1_hits":int(hits[:,0].sum()),"top5_hits":int(hits.sum()),"eligible_clips":int(ix.sum()),"seconds":time.perf_counter()-started}
    if geometry is not None:
        safe=ok&torch.tensor(geometry).reshape(-1,2).all(-1)
        res.update(geometry_safe_pairs=int(safe.sum()),geometry_safe_strict=int((strict&safe).sum()))
    if detail:
        res["pair_rows"]=[{"pair":i,"recording":h(q["episode"])[:16],"supported":bool(support[i]),"admitted":bool(ok[i]),"scores":S[i].tolist(),"cue_total":int(exclusive[i].sum()),"cue_wins":int(cue_win[i].sum()),"cue_ties":int(cue_tie[i].sum())} for i,q in enumerate(paired)]
    return res
def main():
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True);emit("SMOKE",smoke());torch.set_num_threads(3)
    pp=plan(p.DL.fetch(p.data.SOURCE["lsat"]["annotations"],24*1024*1024).body)
    words,idf,prior,weight=text_fit(pp["fit"]);_,z,_=targets(pp["fit"],words,idf);center=z.mean(0)
    T={s:targets(v,words,idf,center) for s,v in pp.items()}
    emit("TEXT_SUPPORT",{"vocab":len(words),"support":{s:int(v[2].sum()) for s,v in T.items()},"recurrent_in_at_least_fit_recordings":3,"minimum_fit_count":5})
    assert all(int(T[s][2].sum())>=n for s,n in (("fit",90),("cal",12),("holdout",12)))
    fit=p.acquire(pp["fit"],"fit");cal=p.acquire(pp["cal"],"cal")
    ff,fg,fs=views(fit,pp["fit"],"original",SEEDS[0]);cf,cg,cs=views(cal,pp["cal"],"original",SEEDS[0])
    del fit,cal
    # Same fixed original training pairs, require textual support and observed manual geometry.
    fy,fz,sup=T["fit"]
    admit=torch.tensor([bool(((m[:,33]&(m[:,33:54].sum(1)>=5))|(m[:,54]&(m[:,54:75].sum(1)>=5))).any()) for x,m in ff])
    ix=np.flatnonzero((sup&admit.reshape(-1,2).all(-1)).numpy());assert len(ix)>=60
    fit_support=torch.zeros_like(sup);fit_support[ix]=True
    emit("FIT_ADMISSION",{"pairs":len(pp["fit"]),"admitted_supported":len(ix),"support_only":int(sup.sum()),"fit_view":fs,"cal_view":cs,"parameters":sum(q.numel() for q in Model(len(words),"local").parameters())})
    models={}
    for seed in SEEDS:
        perm,changed=shuffle_targets(pp["fit"],fit_support.numpy(),seed)
        assert changed>=.8*len(ix)
        for arm in ARMS:
            torch.manual_seed(seed);net=Model(len(words),arm);init=p.digest_state(net)
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.004);rng=np.random.default_rng(seed);best=None
            ty,tz=(fy[perm],fz[perm]) if arm=="permuted" else (fy,fz)
            for epoch in range(1,EPOCHS+1):
                net.train();losses=[]
                for group in np.array_split(rng.permutation(ix),math.ceil(len(ix)/8)):
                    ids=np.stack((2*group,2*group+1),1).ravel()
                    score,ad=net(*collate([ff[i] for i in ids]))
                    loss,ok=loss_fn(score,ad,ty[ids],tz[ids],torch.ones(len(group),dtype=torch.bool),prior,weight)
                    assert ok.all() and torch.isfinite(loss)
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                    losses.append(float(loss.detach()))
                res=evaluate(net,cf,T["cal"],prior,weight)
                emit("CAL",{"seed":seed,"arm":arm,"epoch":epoch,"fit_loss":float(np.mean(losses)),**res})
                key=(res["strict"],-res["loss"],-epoch)
                if best is None or key>best[0]:best=(key,{k:v.detach().clone() for k,v in net.state_dict().items()},epoch)
            net.load_state_dict(best[1]);models[seed,arm]=net
            emit("FROZEN",{"seed":seed,"arm":arm,"epoch":best[2],"initial_sha256":init,"weight_sha256":p.digest_state(net),"permuted_fit_pairs":changed if arm=="permuted" else 0})
    del ff,cf
    emit("ALL_FROZEN",{"models":len(models),"holdout_geometry_opened":False,"official_test_opened":False})
    hold=p.acquire(pp["holdout"],"holdout")
    for seed in SEEDS:
        for condition in CONDS:
            ff,geo,stat=views(hold,pp["holdout"],condition,seed)
            for arm in ARMS:
                res=evaluate(models[seed,arm],ff,T["holdout"],prior,weight,True,pp["holdout"],geo)
                if condition=="zero" and arm!="nuisance":assert res["strict"]==0 and res["ties"]==res["admitted_pairs"]
                if condition.startswith("matched_") and arm=="nuisance":assert res["strict"]==0 and res["ties"]==res["admitted_pairs"]
                emit("RESULT",{"seed":seed,"arm":arm,"condition":condition,"intervention":stat,**res})
        for arm in ARMS:emit("EMPTY",{"seed":seed,"arm":arm,"pairs":len(pp["holdout"]),"emitted":0,"abstained":2*len(pp["holdout"]),"strict":0,"no_forward":True})
    emit("COMPLETE",{"models":len(models),"official_test_opened":False,"promotion":False,"weights_or_corpus_export":False,"scope":"weak recurrent caption cue association; not free translation"})
if __name__=="__main__":
    if "--smoke" in sys.argv:emit("SMOKE",smoke())
    else:main()
