"""T64: test transfer from LSA64 classification to weak LSA-T caption pairing.
Native order and 75 shared 2D landmarks; no sign-word equivalence.
Historical TRAIN only, no public export of corpus, captions, or learned weights.
"""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections, concurrent.futures as cf, hashlib, json, math, pathlib, random, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import t62_train_evidence as prior
from t60_causal_alignment import old,data,DL,bridge,vocab,targets,digest_state,emit,sha
from t62_unit_evidence import pair_objective,text_embedding
from t64_shared import Shared,normalize,collate,OUT
sys.path.insert(0,str(pathlib.Path("isolated/tools").resolve()))
import t59_full_train as src

SEEDS=(641203,641204)
SOURCE_EPOCHS=7
TARGET_EPOCHS=6
ARMS=("transfer","shuffled_labels","scratch","nuisance")
CONTROLS=("original","static","reverse","shuffle","zero","empty")
EPS=1e-6

def target_plan(raw):
    assert sha(raw)==old.ANNOT_SHA
    rr=[q for r in data.read_t(raw) if r["split"]=="train" and (q:=old.eligible(r)) is not None]
    counts=collections.Counter(r["video_ref"] for r in rr)
    keys=sorted(k for k,n in counts.items() if n>=30);random.Random(old.SEED).shuffle(keys)
    retired=set()
    for k in keys:
        retired.add(k)
        if len(retired)>=6 and sum(counts[e] for e in retired)>=440:break
    t60=sorted(set(counts)-retired,key=lambda k:sha(("T60"+k).encode()))
    retired.update(t60[:12])
    t62=sorted(set(t60[12:]),key=lambda k:sha(("T62"+k).encode()))
    retired.update(t62[:12])
    groups=sorted(set(t62[12:]),key=lambda k:sha(("T64"+k).encode()))
    assert len(groups)>=16
    gs={"holdout":set(groups[:4]),"cal":set(groups[4:8]),"fit":set(groups[8:])}
    assert sum(map(len,gs.values()))==len(set.union(*gs.values()))
    assert not set.union(*gs.values())&retired
    pp={};seen=set()
    for s,lim in (("holdout",24),("cal",24),("fit",180)):
        pp[s]=old.pair_select([r for r in rr if r["video_ref"] in gs[s]],lim,641200+len(seen),seen)
        assert len(pp[s])>=({"holdout":16,"cal":16,"fit":96}[s]),s
        seen.update(r["text_hash"] for p in pp[s] for r in p["members"])
    ids={s:[r["id"] for p in v for r in p["members"]] for s,v in pp.items()}
    assert len(set(sum(ids.values(),[])))==sum(map(len,ids.values()))
    emit("T64_TARGET_PLAN",{"pairs":{s:len(v) for s,v in pp.items()},
      "recordings":{s:len({p["episode"] for p in v}) for s,v in pp.items()},
      "recording_hashes":{s:sorted({sha(p["episode"].encode())[:16] for p in v}) for s,v in pp.items()},
      "excluded_prior_CAL_holdout_groups":len(retired),"historical_train_only":True,
      "not_global_blind":True,"plan_sha256":sha(json.dumps(ids,sort_keys=True).encode()),
      "annotation_sha256":old.ANNOT_SHA,"source_revision":old.REV})
    return pp

def prepare(x,m):
    with torch.no_grad():
        q,mask=normalize(torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(m,dtype=torch.bool))
    return q.numpy(),mask.numpy()

def source_acquire(rows,stage):
    def one(r):
        a=src.download(r)
        return prepare(a[:,:,:2],np.any(a!=0,axis=-1))
    ff=[]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for i,item in enumerate(pool.map(one,rows),1):
            ff.append(item)
            if i%128==0 or i==len(rows):emit("T64_SOURCE_ACQUIRE",{"stage":stage,"count":i,"planned":len(rows)})
    assert len(ff)==len(rows)
    emit("T64_SOURCE_RECEIPT",{"stage":stage,"clips":len(ff),"native_frames":sum(len(x) for x,m in ff),"source_catalog_gitsha":src.CAT})
    return ff

def target_acquire(pairs,stage):
    rows=[r for p in pairs for r in p["members"]]
    def one(r):
        raw=DL.fetch(r["pose_url"],40*1024*1024).body
        data.check_data(r,"pose",raw);d=bridge.decode(raw)
        assert len(d["xy"])==int(r["n_frames"]) and abs(float(d["fps"])-float(r["fps"]))<=.05
        x,m=d["xy"],d["mask"]
        assert x.shape==(len(m),75,2)
        return prepare(x,m),sha(raw)
    ff=[];receipts=[]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for i,(item,h) in enumerate(pool.map(one,rows),1):
            ff.append(item);receipts.append((rows[i-1]["id"],h,len(item[0])))
            if i%64==0 or i==len(rows):emit("T64_TARGET_ACQUIRE",{"stage":stage,"count":i,"planned":len(rows)})
    assert len(ff)==len(rows)
    emit("T64_TARGET_RECEIPT",{"stage":stage,"clips":len(ff),"native_frames":sum(len(x) for x,m in ff),
       "receipts_sha256":sha(json.dumps(receipts).encode()),"transport":DL.snapshot()})
    return ff

class Model(nn.Module):
    def __init__(self,n,mode="visual"):
        super().__init__();self.encoder=Shared();self.head=nn.Linear(OUT,n,bias=False);self.mode=mode
    def forward(self,x,m,v):
        z,obs=self.encoder.evidence(x,m,v,self.mode)
        return self.head(z),obs

def intervention(seq,rows,kind):
    out=[];changed=total=0
    for (x,m),r in zip(seq,rows):
        ident=r if isinstance(r,str) else r[0]
        q=prior.control(x,m,kind,ident)
        changed+=int(((q!=x).any(-1)&m).any(-1).sum());total+=len(x)
        out.append((q,m))
    assert all(np.array_equal(a[1],b[1]) for a,b in zip(out,seq))
    return out,{"modified_frames":changed,"frames":total,"masks_preserved":True}

@torch.inference_mode()
def inference(net,seq,batch=16):
    net.eval();log=[];obs=[];start=time.perf_counter()
    for i in range(0,len(seq),batch):
        q,a=net(*collate(seq[i:i+batch]));log.append(q);obs.append(a)
    return torch.cat(log),torch.cat(obs),time.perf_counter()-start

def cls_metrics(log,obs,rows):
    y=torch.tensor([r[1]-1 for r in rows]);signer=torch.tensor([r[2] for r in rows])
    ordered=log.sort(-1,descending=True).values
    emitmask=obs&(ordered[:,0]-ordered[:,1]>EPS)
    pred=torch.where(emitmask,log.argmax(-1),-1)
    truth=log.gather(1,y[:,None])
    worst=(log>=truth-EPS).sum(-1)
    def block(ix):
        n=int(ix.sum());e=int((ix&emitmask).sum());c=int((ix&(pred==y)).sum())
        f=[]
        for k in range(64):
            tp=int((ix&(pred==k)&(y==k)).sum());fp=int((ix&(pred==k)&(y!=k)).sum());fn=int((ix&(pred!=k)&(y==k)).sum())
            f.append(2*tp/max(1,2*tp+fp+fn))
        return {"n":n,"top1":c,"top3":int((ix&emitmask&(worst<=3)).sum()),"top5":int((ix&emitmask&(worst<=5)).sum()),
            "emitted":e,"abstained":n-e,"precision_conditional":c/e if e else None,"macro_f1":float(np.mean(f))}
    return {"global":block(torch.ones(len(y),dtype=torch.bool)),
        "by_signer":{str(s):block(signer==s) for s in (5,6)},
        "by_class":{str(c+1):{"n":int((y==c).sum()),"correct":int(((y==c)&(pred==c)).sum())} for c in range(64)}}

def source_train(fit,rows,seed,arm):
    torch.manual_seed(seed);net=Model(64);init=digest_state(net.encoder)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.004)
    y=torch.tensor([r[1]-1 for r in rows])
    if arm=="shuffled_labels":
        y=y[torch.from_numpy(np.random.default_rng(seed+13).permutation(len(y)))]
    rng=np.random.default_rng(seed)
    for epoch in range(1,SOURCE_EPOCHS+1):
        net.train();losses=[];seen=0
        for ids in np.array_split(rng.permutation(len(fit)),math.ceil(len(fit)/24)):
            q,obs=net(*collate([fit[i] for i in ids]));t=y[ids]
            if not obs.any():continue
            loss=F.cross_entropy(q[obs],t[obs]);assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            seen+=int(obs.sum());losses.append(float(loss.detach()))
        assert seen>0
        emit("T64_SOURCE_EPOCH",{"seed":seed,"arm":arm,"epoch":epoch,"admitted":seen,"loss":float(np.mean(losses))})
    emit("T64_SOURCE_FROZEN",{"seed":seed,"arm":arm,"initial_sha256":init,"encoder_sha256":digest_state(net.encoder),"model_sha256":digest_state(net)})
    return net

@torch.inference_mode()
def pair_eval(net,seq,pairs,target,details=False):
    y,z,support=target;q,obs,elapsed=inference(net,seq)
    loss,s,g,ok=pair_objective(q,z,support,obs)
    strict=(g>EPS).all(-1)&ok;margin=(g[:,0]+g[:,1])/2
    assigned=(margin>EPS)&ok;tied=(margin.abs()<=EPS)&ok
    wrong=(margin< -EPS)&ok;assert int((assigned|tied|wrong).sum())==int(ok.sum())
    by={}
    for i,p in enumerate(pairs):
        k=sha(p["episode"].encode())[:16];row=by.setdefault(k,{"pairs":0,"supported":0,"admitted":0,"strict":0,"assigned":0})
        for name,v in (("pairs",1),("supported",support[i]),("admitted",ok[i]),("strict",strict[i]),("assigned",assigned[i])):row[name]+=int(v)
    r={"pairs":len(pairs),"supported":int(support.sum()),"admitted_pairs":int(ok.sum()),"strict":int(strict.sum()),
        "assigned":int(assigned.sum()),"ties":int(tied.sum()),"wrong":int(wrong.sum()),
        "mean_margin":float(margin[ok].mean()) if ok.any() else None,"loss":float(loss),
        "clips":len(seq),"admitted_clips":int(obs.sum()),"coverage":float(obs.float().mean()),
        "mean_abs_evidence":float(q.abs().mean()),"seconds":elapsed,"by_recording":by}
    if details:
        r["pair_rows"]=[{"pair":i,"recording":sha(p["episode"].encode())[:16],"admitted":bool(ok[i]),"supported":bool(support[i]),"scores":s[i].tolist()} for i,p in enumerate(pairs)]
    return r

def target_train(fit,cal,pp,tgt,seed,arm,source_models):
    torch.manual_seed(seed);net=Model(tgt["fit"][0].shape[-1],"nuisance" if arm=="nuisance" else "visual")
    head_sha=digest_state(net.head);base_sha=digest_state(net.encoder)
    if arm in ("transfer","shuffled_labels"):
        net.encoder.load_state_dict(source_models[(seed,arm)].encoder.state_dict(),strict=True)
    init=digest_state(net.encoder)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.004);rng=np.random.default_rng(seed)
    y,z,sup=tgt["fit"];best=None
    for epoch in range(1,TARGET_EPOCHS+1):
        net.train();losses=[];seen=0
        for ix in np.array_split(rng.permutation(len(pp["fit"])),math.ceil(len(pp["fit"])/8)):
            ids=np.stack((2*ix,2*ix+1),1).ravel()
            log,obs=net(*collate([fit[i] for i in ids]));loss,_,_,ok=pair_objective(log,z[ids],sup[ix],obs)
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            seen+=int(ok.sum());losses.append(float(loss.detach()))
        report=pair_eval(net,cal,pp["cal"],tgt["cal"])
        emit("T64_TARGET_CAL",{"seed":seed,"arm":arm,"epoch":epoch,"fit_pairs":seen,"fit_loss":float(np.mean(losses)),**{k:v for k,v in report.items() if k!="by_recording"}})
        key=(report["strict"],-report["loss"],-epoch)
        if best is None or key>best[0]:best=(key,{k:v.detach().clone() for k,v in net.state_dict().items()},epoch)
    net.load_state_dict(best[1])
    emit("T64_TARGET_FROZEN",{"seed":seed,"arm":arm,"epoch":best[2],"random_encoder_sha256":base_sha,"initial_encoder_sha256":init,"initial_head_sha256":head_sha,"weights_sha256":digest_state(net)})
    return net

def smoke():
    torch.set_num_threads(3);torch.manual_seed(SEEDS[0])
    x=torch.rand(3,25,75,2);m=torch.rand(3,25,75)>.15;m[:,:,11:13]=True;m[:,:,33]=True
    x,m=normalize(x,m);v=torch.ones(3,25,dtype=torch.bool);v[2,15:]=False
    model=Model(64)
    q,obs=model(x,m,v);loss=F.cross_entropy(q[obs],torch.tensor([1,2,3])[obs]);loss.backward()
    assert torch.isfinite(loss) and model.encoder.hand.weight.grad.abs().sum()>0
    a,_=model(torch.zeros_like(x),m,v);assert not a.any()
    b,ad=model(x,torch.zeros_like(m),v);assert not b.any() and not ad.any()
    from t64_shared import swap_hands
    sx,sm=swap_hands(x,m);w,_=model(sx,sm,v);assert torch.allclose(w,q,atol=2e-6,rtol=1e-5)
    seq=[(x[i,:15].numpy(),m[i,:15].numpy()) for i in range(2)]
    n,ad=inference(model,seq)[:2]
    assert n.shape==(2,64) and ad.shape==(2,)
    z=F.normalize(torch.rand(2,64),dim=-1);ll,_,g,ok=pair_objective(n,z,torch.tensor([True]),ad)
    assert torch.isfinite(ll) and g.shape==(1,4)
    emit("T64_SMOKE",{"passed":True,"synthetic_only":True})

def main():
    smoke();torch.use_deterministic_algorithms(True)
    # Freeze source and target cohorts before reading coordinates or selecting any model.
    raw=pathlib.Path("isolated/docs/catalog/lsa64.json").read_bytes()
    assert src.gitsha(raw)==src.CAT;doc=json.loads(raw);assert doc["revision"]==src.REV
    fit_rows=[r for r in doc["rows"] if r[2] in (1,2,3,4)]
    val_rows=[r for r in doc["rows"] if r[2] in (5,6)]
    assert len(fit_rows)==1280 and len(val_rows)==640
    assert {(r[1],r[2],r[3]) for r in fit_rows+val_rows}=={(c,s,k) for c in range(1,65) for s in range(1,7) for k in range(1,6)}
    pp=target_plan(DL.fetch(data.SOURCE["lsat"]["annotations"],24*1024*1024).body)
    words,idf=vocab(pp["fit"]);yfit,_,_=targets(pp["fit"],words,idf);center=F.normalize(yfit*idf,dim=-1).mean(0)
    tgt={}
    for s,v in pp.items():
        y,_,support=targets(v,words,idf);z=text_embedding(y,idf,center);support=support&((z[::2]-z[1::2]).norm(dim=-1)>EPS)
        tgt[s]=(y,z,support);assert int(support.sum())>=({"fit":80,"cal":12,"holdout":12}[s]),s
    emit("T64_PROTOCOL",{"seeds":SEEDS,"source_revision":src.REV,"catalog_gitsha":src.CAT,"source_fit":len(fit_rows),
        "source_historical_screen":len(val_rows),"source_epochs":SOURCE_EPOCHS,"source_selection":"fixed epoch, no selection on historical screen",
        "target_epochs":TARGET_EPOCHS,"target_arms":ARMS,"target_supported_pairs":{s:int(t[2].sum()) for s,t in tgt.items()},
        "vocab_size":len(words),"target_selection":"CAL strict then loss then earliest epoch, independently for each arm/seed",
        "layout":"75 shared 2D points; symmetric learned hand pooling, image-normalized plane, native frame differences, no physical FPS claim",
        "visual_evidence":"shared encoder(x)-encoder(zero geometry with identical masks)",
        "comparison":"source supervised vs per-example label permutation vs random initialization; same target head initialization and schedule; trained nuisance on zero geometry",
        "script_sha256":sha(pathlib.Path(__file__).read_bytes()),"torch":torch.__version__,"numpy":np.__version__})
    sf=source_acquire(fit_rows,"fit")
    sm={}
    for seed in SEEDS:
        for arm in ("transfer","shuffled_labels"):sm[(seed,arm)]=source_train(sf,fit_rows,seed,arm)
    del sf
    # These are historic screening signers, not a new test, and never select source weights.
    sv=source_acquire(val_rows,"historical_screen")
    for kind in CONTROLS:
        f,change=intervention(sv,val_rows,kind) if kind not in ("original","empty") else (sv,None)
        for seed in SEEDS:
            for arm in ("transfer","shuffled_labels"):
                if kind=="empty":q=torch.zeros(len(sv),64);obs=torch.zeros(len(sv),dtype=torch.bool);elapsed=0.
                else:q,obs,elapsed=inference(sm[(seed,arm)],f)
                emit("T64_SOURCE_RESULT",{"seed":seed,"arm":arm,"condition":kind,"intervention":change,"seconds":elapsed,**cls_metrics(q,obs,val_rows)})
        del f
    del sv
    fit=target_acquire(pp["fit"],"fit");cal=target_acquire(pp["cal"],"cal")
    models={}
    for seed in SEEDS:
        for arm in ARMS:models[(seed,arm)]=target_train(fit,cal,pp,tgt,seed,arm,sm)
    del fit,cal,sm
    emit("T64_ALL_FROZEN",{"models":len(models),"holdout_geometry_opened":False,"official_test_opened":False})
    hold=target_acquire(pp["holdout"],"holdout")
    ids=[r["id"] for p in pp["holdout"] for r in p["members"]]
    for kind in CONTROLS:
        f,change=intervention(hold,ids,kind) if kind not in ("original","empty") else (hold,None)
        for seed in SEEDS:
            for arm in ARMS:
                if kind=="empty":
                    report={"pairs":len(pp["holdout"]),"strict":0,"assigned":0,"coverage":0.,"abstained":len(hold),"no_forward":True}
                else:report=pair_eval(models[(seed,arm)],f,pp["holdout"],tgt["holdout"],True)
                emit("T64_TARGET_RESULT",{"seed":seed,"arm":arm,"condition":kind,"intervention":change,**report})
        del f
    emit("T64_COMPLETE",{"source_models":4,"target_models":len(models),"official_test_opened":False,"promotion":False,"scope":"isolated classification and weak caption association, not translation","weights_or_corpus_export":False})

if __name__=="__main__":
    if "--smoke" in sys.argv:smoke()
    else:main()
