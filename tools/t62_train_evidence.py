"""T62: prior-free weak caption association with an explicit unit bottleneck.
Uses TRAIN only, excludes T60 CAL and holdout recording groups.
No corpus, caption text or checkpoint export. Not free translation.
"""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections, hashlib, json, pathlib, random, time, sys
import numpy as np
import torch
from torch.nn import functional as F
import t60_causal_alignment as parent
from t60_causal_alignment import old,data,DL,collate,transform,acquire,vocab,targets,digest_state,emit,sha
from t62_unit_evidence import Evidence,ARMS,pair_objective,text_embedding

SEEDS=(621203,621204)
EPOCHS=5
CONDS=("original","static","reverse","shuffle","track_shuffle","zero","empty","uniform_units","hard_units")
MASK_CHANNELS=np.r_[208:312,520:624,788:873]
EPS=1e-6

def plan(raw):
    assert sha(raw)==old.ANNOT_SHA
    rr=[q for r in data.read_t(raw) if r["split"]=="train" and (q:=old.eligible(r)) is not None]
    counts=collections.Counter(r["video_ref"] for r in rr)
    keys=sorted(k for k,n in counts.items() if n>=30);random.Random(old.SEED).shuffle(keys)
    retired=set()
    for k in keys:
        retired.add(k)
        if len(retired)>=6 and sum(counts[e] for e in retired)>=440:break
    former=sorted(set(counts)-retired,key=lambda k:sha(("T60"+k).encode()))
    excluded=retired|set(former[:12])
    groups=sorted(set(former[12:]),key=lambda k:sha(("T62"+k).encode()))
    assert len(groups)>=20
    gs={"holdout":set(groups[:6]),"cal":set(groups[6:12]),"fit":set(groups[12:])}
    assert all(not (g&excluded) for g in gs.values())
    assert sum(map(len,gs.values()))==len(set.union(*gs.values()))
    pp={};seen=set()
    for s,lim in (("holdout",36),("cal",36),("fit",240)):
        pp[s]=old.pair_select([r for r in rr if r["video_ref"] in gs[s]],lim,621200+len(seen),seen)
        assert len(pp[s])>=({"holdout":24,"cal":24,"fit":120}[s]),s
        seen.update(r["text_hash"] for p in pp[s] for r in p["members"])
    ids={s:[r["id"] for p in v for r in p["members"]] for s,v in pp.items()}
    assert len(set(sum(ids.values(),[])))==sum(map(len,ids.values()))
    emit("T62_PROTOCOL",{"source_revision":old.REV,"annotation_sha256":old.ANNOT_SHA,
        "plan_sha256":sha(json.dumps(ids,sort_keys=True).encode()),"pairs":{s:len(v) for s,v in pp.items()},
        "recordings":{s:len({p["episode"] for p in v}) for s,v in pp.items()},
        "recording_hashes":{s:sorted(sha(p["episode"].encode())[:16] for p in v) for s,v in pp.items()},
        "excluded_T30_CAL_and_T60_CAL_holdout_groups":len(excluded),
        "historical_train_only":True,"not_global_blind":True,"seeds":SEEDS,"epochs":EPOCHS,
        "arms":ARMS,"selection":"max CAL strict then min CAL loss then earliest epoch; each arm and seed independent",
        "readout":"same nominal model layout, fixed 4096x48 projection; context/hist/unit paths differ in active capacity; no BCE or output bias; FIT-centered caption targets",
        "controls":"coherent reverse/shuffle within identical landmark-mask strata; separate track_shuffle destroys synchrony; static mean per point; zero fixed masks; empty abstain; uniform/hard units",
        "script_sha256":sha(pathlib.Path(__file__).read_bytes()),"torch":torch.__version__,"numpy":np.__version__})
    return pp

def control(x,m,kind,ident):
    q=x.copy();rng=np.random.default_rng(int(sha(("T62"+ident).encode())[:8],16))
    if kind in ("reverse","shuffle"):
        strata=collections.defaultdict(list)
        for i,key in enumerate(np.packbits(m,axis=1)):strata[key.tobytes()].append(i)
        for v in strata.values():
            ix=np.array(v,dtype=int)
            perm=ix[::-1] if kind=="reverse" else rng.permutation(ix)
            q[ix]=q[perm].copy()
    elif kind in ("static","track_shuffle","zero"):
        for j in range(m.shape[1]):
            ix=np.flatnonzero(m[:,j])
            if not len(ix):continue
            if kind=="static":q[ix,j]=q[ix,j].mean(0)
            elif kind=="track_shuffle":q[ix,j]=q[rng.permutation(ix),j]
            else:q[ix,j]=0
    elif kind!="original":raise ValueError(kind)
    assert np.array_equal(q[~m],x[~m])
    return q

def feature_bank(bank,pairs,mode,kind,original=None):
    ff=[];total=changed=frames=changed_frames=0;idx=0
    for p in pairs:
        for r in p["members"]:
            x,m,fps=bank[r["id"]];q=control(x,m,kind,r["id"])
            t=np.arange(len(x))/fps
            _,f=transform(t,q,m,hz=16,mode=mode)
            assert len(f)>0 and f.shape[1]==873
            if original is not None:
                assert np.array_equal(f[:,MASK_CHANNELS],original[idx][:,MASK_CHANNELS])
                if mode=="nuisance":assert np.array_equal(f,original[idx])
            change=((q!=x).any(-1)&m)
            total+=int(m.sum());changed+=int(change.sum());frames+=len(q);changed_frames+=int(change.any(-1).sum())
            ff.append(f);idx+=1
    return ff,{"native_observations":total,"changed_observations":changed,"native_frames":frames,"changed_frames":changed_frames,"feature_masks_clock_equal":original is not None}

@torch.inference_mode()
def evaluate(net,ff,pp,target,force="normal",detail=False):
    y,z,support=target
    net.eval();outputs=[];infos=collections.defaultdict(list)
    start=time.perf_counter()
    for i in range(0,len(ff),16):
        x,m=collate(ff[i:i+16]);out,inf=net(x,m,force)
        outputs.append(out)
        for k,v in inf.items():infos[k].append(v)
    elapsed=time.perf_counter()-start
    q=torch.cat(outputs);inf={k:torch.cat(v) for k,v in infos.items()}
    loss,s,g,ok=pair_objective(q,z,support,inf["obs"])
    strict=(g>EPS).all(-1)&ok
    margin=(g[:,0]+g[:,1])/2
    assigned=(margin>EPS)&ok
    tied=(margin.abs()<=EPS)&ok
    wrong=(margin< -EPS)&ok
    assert int((assigned|tied|wrong).sum())==int(ok.sum())
    top=q.topk(min(5,q.shape[1]),-1).indices;hits=y.gather(1,top)
    admission=inf["obs"]; n=int(admission.sum())
    eligible=admission & (y.sum(-1)>0)
    # Strict credit only on supported and observed pairs. Report total denominators too.
    by={}
    for i,p in enumerate(pp):
        k=sha(p["episode"].encode())[:16]
        row=by.setdefault(k,{"pairs":0,"supported":0,"admitted_pairs":0,"strict":0,"assigned":0,"ties":0})
        for j,v in (("pairs",1),("supported",support[i]),("admitted_pairs",ok[i]),("strict",strict[i]),("assigned",assigned[i]),("ties",tied[i])):
            row[j]+=int(v)
    metrics={}
    for k in (1,3,5):
        h=hits[:,:k]*eligible[:,None]
        metrics[str(k)]={"clips_with_hit":int(h.any(-1).sum()),"hit_slots":int(h.sum()),"all_clips":len(ff),"eligible_clips":int(eligible.sum())}
    u=inf["hist"][admission].mean(0) if n else torch.zeros(64)
    ent=-(u*u.clamp_min(1e-12).log()).sum()
    local=inf["local_entropy"][admission].mean() if n else torch.tensor(0.)
    r={"pairs":len(pp),"supported":int(support.sum()),"admitted_pairs":int(ok.sum()),"strict":int(strict.sum()),
        "assigned":int(assigned.sum()),"ties":int(tied.sum()),"wrong":int(wrong.sum()),
        "mean_joint_margin":float(margin[ok].mean()) if ok.any() else None,
        "loss":float(loss),"clips":len(ff),"admitted":n,"abstained":len(ff)-n,"coverage":n/len(ff),
        "with_contiguous_transition":int(inf["edge"].sum()),"top_k_caption_occurrence":metrics,
        "unit_effective_count":float(ent.exp()) if n else None,"unit_local_entropy":float(local) if n else None,
        "unit_entropy_difference":float(ent-local) if n else None,
        "mean_abs_evidence":float(q.abs().mean()),"forward_and_collate_seconds":elapsed,"by_recording":by}
    if detail:
        r["pair_rows"]=[{"pair":i,"recording":sha(p["episode"].encode())[:16],
          "supported":bool(support[i]),"admitted":bool(ok[i]),"scores":s[i].tolist()} for i,p in enumerate(pp)]
    return r

def smoke():
    torch.set_num_threads(3);torch.manual_seed(SEEDS[0])
    x=np.random.default_rng(7).normal(size=(32,104,2)).astype("float32")
    m=np.ones((32,104),bool);m[3:7,38]=False;x[~m]=0
    t=np.arange(32)/30
    f=transform(t,x,m,mode="relation")[1]
    for kind in CONDS[1:6]:
        z=transform(t,control(x,m,kind,"fixture"),m,mode="relation")[1]
        assert np.array_equal(f[:,MASK_CHANNELS],z[:,MASK_CHANNELS])
    a,b=collate([f,f[::-1].copy()])
    q=torch.eye(4)[:2];supported=torch.tensor([True])
    for arm in ARMS:
        net=Evidence(4,arm);log,inf=net(a,b)
        loss,s,g,ok=pair_objective(log,q,supported,inf["obs"])
        loss.backward();assert torch.isfinite(loss) and g.shape==(1,4)
        assert net.atlas.unit.weight.grad is not None and torch.isfinite(net.atlas.unit.weight.grad).all()
        with torch.no_grad():
            u,ui=net(a,b,"uniform")
            if arm!="context":assert not u.any()
            v=a.clone();v[:,:,208:312]=0;v[:,:,520:624]=0
            o,oi=net(v,b);assert not o.any() and not oi["obs"].any()
    emit("T62_SMOKE",{"passed":True,"synthetic_only":True,"arms":ARMS})

def parameter_count(vocab):
    # Select an admitted arm from the current trainer, not a historical literal.
    return sum(p.numel() for p in Evidence(vocab, ARMS[0]).parameters())

def main():
    smoke();torch.use_deterministic_algorithms(True)
    pp=plan(DL.fetch(data.SOURCE["lsat"]["annotations"],24*1024*1024).body)
    words,idf=vocab(pp["fit"])
    yfit,_,_=targets(pp["fit"],words,idf)
    center=F.normalize(yfit*idf,dim=-1).mean(0)
    target={}
    for s,v in pp.items():
        y,_,support=targets(v,words,idf)
        z=text_embedding(y,idf,center);support=support&((z[::2]-z[1::2]).norm(dim=-1)>EPS)
        target[s]=(y,z,support)
        assert int(support.sum())>=({"fit":100,"cal":20,"holdout":20}[s]),s
    emit("T62_SUPPORT",{"vocab_size":len(words),"supported_pairs":{s:int(v[2].sum()) for s,v in target.items()},"parameters":parameter_count(len(words))})
    fit=acquire(pp["fit"],"fit");cal=acquire(pp["cal"],"cal")
    models={};initial={}
    for arm in ARMS:
        mode="raw" if arm=="units_raw" else "nuisance" if arm=="nuisance" else "relation"
        ff,_=feature_bank(fit,pp["fit"],mode,"original");cc,_=feature_bank(cal,pp["cal"],mode,"original")
        y,z,sup=target["fit"]
        for seed in SEEDS:
            torch.manual_seed(seed);net=Evidence(len(words),arm)
            init=digest_state(net);assert seed not in initial or initial[seed]==init
            initial[seed]=init;opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.004)
            rng=np.random.default_rng(seed);best=None
            for epoch in range(1,EPOCHS+1):
                net.train();trained=0;losses=[]
                for pair_ids in np.array_split(rng.permutation(len(pp["fit"])),int(np.ceil(len(pp["fit"])/8))):
                    ids=np.stack([2*pair_ids,2*pair_ids+1],1).ravel()
                    a,b=collate([ff[i] for i in ids])
                    log,inf=net(a,b);loss,_,_,ok=pair_objective(log,z[ids],sup[pair_ids],inf["obs"])
                    assert torch.isfinite(loss)
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                    trained+=int(ok.sum());losses.append(float(loss.detach()))
                report=evaluate(net,cc,pp["cal"],target["cal"])
                emit("T62_CAL",{"arm":arm,"seed":seed,"epoch":epoch,"fit_admitted_pairs":trained,
                    "fit_loss":float(np.mean(losses)),**{k:v for k,v in report.items() if k!="by_recording"}})
                key=(report["strict"],-report["loss"],-epoch)
                if best is None or key>best[0]:best=(key,{k:v.detach().clone() for k,v in net.state_dict().items()},epoch)
            net.load_state_dict(best[1]);models[(arm,seed)]=net
            emit("T62_FROZEN",{"arm":arm,"seed":seed,"epoch":best[2],"initial_sha256":init,"weights_sha256":digest_state(net)})
        del ff,cc
    del fit,cal
    emit("T62_ALL_FROZEN",{"models":len(models),"official_test_opened":False,"holdout_geometry_opened":False})
    hold=acquire(pp["holdout"],"holdout")
    for arm in ARMS:
        mode="raw" if arm=="units_raw" else "nuisance" if arm=="nuisance" else "relation"
        base,_=feature_bank(hold,pp["holdout"],mode,"original")
        for kind in (CONDS if arm!="nuisance" else ("original","zero","empty","uniform_units","hard_units")):
            if kind=="empty":
                for seed in SEEDS:emit("T62_RESULT",{"arm":arm,"seed":seed,"condition":kind,"pairs":len(pp["holdout"]),"strict":0,"assigned":0,"coverage":0.,"abstained":2*len(pp["holdout"]),"no_forward":True})
                continue
            force={"uniform_units":"uniform","hard_units":"hard"}.get(kind,"normal")
            f,change=feature_bank(hold,pp["holdout"],mode,kind,base) if kind not in ("original","uniform_units","hard_units") else (base,None)
            for seed in SEEDS:
                report=evaluate(models[(arm,seed)],f,pp["holdout"],target["holdout"],force,True)
                emit("T62_RESULT",{"arm":arm,"seed":seed,"condition":kind,"intervention":change,**report})
            del f
    emit("T62_COMPLETE",{"models":len(models),"official_test_opened":False,"promotion":False,"scope":"weak caption association; not free translation","weights_or_corpus_export":False})

if __name__=="__main__":
    if "--smoke" in sys.argv:smoke()
    else:main()
