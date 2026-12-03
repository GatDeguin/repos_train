"""T60: causal atlas weak caption alignment, TRAIN-only development.
No word/sign identity, no test, no corpus/weights export."""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections, concurrent.futures as cf, hashlib, json, pathlib, random, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import t30_lsat_semantic as old
import train_data as data
import lsat_pose_bridge as bridge
from t41_temporal_downloads import PacedDownloader
sys.path.insert(0,str(pathlib.Path("causal/tools").resolve()))
from t55_causal_atlas import Atlas,reciprocal_loss
from t56_features import transform,collate,FD

SEEDS=(601203,601204)
MODES=("relation","raw","nuisance")
CONDITIONS=("original","static","reverse","shuffle","zero","empty")
EPOCHS=6
EPS=1e-6
P=pathlib.Path("t60_local");P.mkdir(exist_ok=True)
DL=PacedDownloader(requests_per_second=4.,max_attempts=5,max_elapsed=300.)
def sha(x):return hashlib.sha256(x).hexdigest()
def emit(tag,x):print(tag,json.dumps(x,sort_keys=True,allow_nan=False),flush=True)
def digest_state(net):
    h=hashlib.sha256()
    for k,v in sorted(net.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def plans(raw):
    assert sha(raw)==old.ANNOT_SHA
    rows=data.read_t(raw)
    # Never acquire DEV or TEST coordinates. Exclude the original T30 CAL groups.
    rr=[q for r in rows if r["split"]=="train" and (q:=old.eligible(r)) is not None]
    counts=collections.Counter(r["video_ref"] for r in rr)
    keys=sorted(k for k,n in counts.items() if n>=30);random.Random(old.SEED).shuffle(keys)
    retired=set()
    for k in keys:
        retired.add(k)
        if len(retired)>=6 and sum(counts[e] for e in retired)>=440:break
    groups=sorted(set(counts)-retired,key=lambda k:sha(("T60"+k).encode()))
    assert len(groups)>=20
    gs={"holdout":set(groups[:6]),"cal":set(groups[6:12]),"fit":set(groups[12:])}
    seen=set();out={}
    for stage,limit in (("holdout",36),("cal",36),("fit",320)):
        pool=[r for r in rr if r["video_ref"] in gs[stage]]
        out[stage]=old.pair_select(pool,limit,601200+len(seen),seen)
        assert len(out[stage])>=({"holdout":24,"cal":24,"fit":160}[stage]),stage
        seen.update(r["text_hash"] for p in out[stage] for r in p["members"])
    ids={s:[r["id"] for p in pp for r in p["members"]] for s,pp in out.items()}
    assert len(set(sum(ids.values(),[])))==sum(map(len,ids.values()))
    emit("T60_PROTOCOL",{"source_revision":old.REV,"annotation_sha256":old.ANNOT_SHA,
      "split":"TRAIN only; recording groups disjoint within T60; earlier CAL groups reconstructed/excluded; not globally unseen",
      "retired_recordings":len(retired),"pairs":{s:len(v) for s,v in out.items()},
      "recordings":{s:len({p["episode"] for p in v}) for s,v in out.items()},
      "plan_sha256":sha(json.dumps(ids,sort_keys=True).encode()),"seeds":SEEDS,
      "modes":MODES,"epochs":EPOCHS,"width":48,"units":64,"hz":16,
      "cal_selection":"strict reciprocal count, then lower CAL loss, then earliest epoch",
      "controls":"fixed original point masks and timestamp grid; static=per-track mean; reverse/shuffle permute observed values within each point track; zero clears coordinates; empty abstains",
      "script_sha256":sha(pathlib.Path(__file__).read_bytes()),"torch":torch.__version__,"numpy":np.__version__})
    return out

def acquire(pairs,stage):
    rows=[r for p in pairs for r in p["members"]]
    def one(r):
        raw=DL.fetch(r["pose_url"],40*1024*1024).body
        data.check_data(r,"pose",raw);d=bridge.decode(raw)
        fps=float(d["fps"])
        assert len(d["xy"])==int(r["n_frames"]) and abs(fps-float(r["fps"]))<=.05
        x,m=old.normalization(d)
        assert x.shape==(len(m),104,2) and np.isfinite(x).all()
        return r["id"],(x,m,fps),sha(raw)
    bank={};receipts=[]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for i,(key,values,h) in enumerate(pool.map(one,rows),1):
            bank[key]=values
            x,m,fps=values
            receipts.append((key,h,len(x),fps,int(m[:,33:75].sum())))
            if i%64==0 or i==len(rows):emit("T60_ACQUIRE",{"stage":stage,"count":i,"planned":len(rows)})
    assert len(bank)==len(rows)
    emit("T60_RECEIPTS",{"stage":stage,"clips":len(bank),"native_frames":sum(r[2] for r in receipts),
          "manual_observations":sum(r[4] for r in receipts),"receipt_sha256":sha(json.dumps(receipts).encode()),
          "transport":DL.snapshot()})
    return bank

def vocab(pairs):
    count=collections.Counter(w for p in pairs for r in p["members"] for w in r["words"])
    words=sorted(count,key=lambda w:(-count[w],w))[:1024]
    words=[w for w in words if count[w]>=2];assert len(words)>=16
    n=2*len(pairs)
    idf=torch.tensor([np.log((n+1)/(count[w]+1))+1 for w in words],dtype=torch.float32)
    return words,idf

def targets(pairs,words,idf):
    y=torch.tensor([[float(w in r["words"]) for w in words] for p in pairs for r in p["members"]])
    z=F.normalize(y*idf,dim=-1)
    a,b=y[::2],y[1::2]
    support=((a>b).any(-1)&(b>a).any(-1))
    return y,z,support

def changed_view(x,m,ctrl,ident):
    q=x.copy();rng=np.random.default_rng(int(sha(ident.encode())[:8],16))
    for j in range(m.shape[1]):
        ix=np.flatnonzero(m[:,j])
        if not len(ix):continue
        if ctrl=="static":q[ix,j]=q[ix,j].mean(0)
        elif ctrl=="reverse":q[ix,j]=q[ix[::-1],j]
        elif ctrl=="shuffle":q[ix,j]=q[rng.permutation(ix),j]
        elif ctrl=="zero":q[ix,j]=0
    return q

def make_features(bank,pairs,mode,ctrl):
    result=[];changed=total=0
    for p in pairs:
        for r in p["members"]:
            x,m,fps=bank[r["id"]];q=changed_view(x,m,ctrl,r["id"])
            total+=int(m.sum());changed+=int(((q!=x).any(-1)&m).sum())
            _,f=transform(np.arange(len(x))/fps,q,m,hz=16,mode=mode)
            assert len(f)>0 and f.shape[1]==FD
            result.append(f)
    return result,{"observations":total,"changed":changed}

class Model(nn.Module):
    def __init__(self,v):
        super().__init__()
        self.atlas=Atlas(features=FD,width=48,units=64)
        self.head=nn.Linear(112,v)
    def forward(self,x,m):
        o,_=self.atlas(x,m)
        return self.head(o["pooled"])

def calc(logits,y,z,weight):
    emb=F.normalize(logits-logits.mean(-1,keepdim=True),dim=-1)
    scores=emb@z.T
    pairs=torch.arange(len(y)).reshape(-1,2)
    hinge,gaps=reciprocal_loss(scores,pairs,.1)
    bce=F.binary_cross_entropy_with_logits(logits,y,pos_weight=weight)
    return bce+hinge,gaps

@torch.inference_mode()
def evaluate(net,features,pairs,y,z,support,weight):
    net.eval();out=[];gaps=[];ls=[]
    for start in range(0,len(features),16):
        stop=min(start+16,len(features));x,m=collate(features[start:stop]);logits=net(x,m)
        loss,g=calc(logits,y[start:stop],z[start:stop],weight)
        out.append(logits);gaps.append(g);ls.append((float(loss),stop-start))
    logits=torch.cat(out);g=torch.cat(gaps)
    good=(g>EPS).all(-1)&support
    # Four margins are row and column preferences. Assignment contrast = half sum row margins.
    assignment=(g[:,:2].sum(-1)>2*EPS)&support
    tie=(g[:,:2].sum(-1).abs()<=2*EPS)&support
    top=logits.topk(min(5,logits.shape[1]),-1).indices
    hits=y.gather(1,top)
    by={}
    for ep in sorted({p["episode"] for p in pairs}):
        ix=torch.tensor([p["episode"]==ep for p in pairs])
        by[sha(ep.encode())[:16]]={"pairs":int(ix.sum()),"supported":int((ix&support).sum()),
          "strict":int((ix&good).sum()),"assigned":int((ix&assignment).sum())}
    return {"pairs":len(pairs),"supported":int(support.sum()),"strict":int(good.sum()),
        "assigned":int(assignment.sum()),"ties":int(tie.sum()),
        "mean_joint_margin":float((g[:,:2].sum(-1)/2)[support].mean()) if support.any() else None,
        "top1_caption_token_hits":int(hits[:,0].sum()),"top5_caption_token_hits":int(hits.sum()),
        "clips":len(features),"coverage":1.,"loss":sum(a*b for a,b in ls)/len(features),"by_recording":by}

def smoke():
    torch.set_num_threads(3);torch.manual_seed(SEEDS[0])
    m=np.ones((32,104),bool);m[5:10,1]=False
    x=np.random.default_rng(0).normal(size=(32,104,2)).astype("float32");x[~m]=0
    q=changed_view(x,m,"shuffle","fixture")
    assert np.array_equal(x[~m],q[~m])
    f=[transform(np.arange(32)/30,x,m,mode="relation")[1],
       transform(np.arange(32)/30,q,m,mode="relation")[1]]
    a,b=collate(f);net=Model(16);y=torch.eye(16)[:2];z=y.clone()
    loss,g=calc(net(a,b),y,z,torch.ones(16))
    loss.backward();assert torch.isfinite(loss) and g.shape==(1,4)
    assert net.atlas.unit.weight.grad.abs().sum()>0
    # Event head is intentionally not trained by this weak objective.
    for ctrl in CONDITIONS[:-1]:
        v=changed_view(x,m,ctrl,"fixture")
        assert np.array_equal(transform(np.arange(32)/30,x,m,mode="nuisance")[1],transform(np.arange(32)/30,v,m,mode="nuisance")[1])
    emit("T60_SMOKE",{"passed":True,"synthetic_only":True})

def main():
    smoke();torch.use_deterministic_algorithms(True)
    pp=plans(DL.fetch(data.SOURCE["lsat"]["annotations"],24*1024*1024).body)
    words,idf=vocab(pp["fit"])
    target={s:targets(pairs,words,idf) for s,pairs in pp.items()}
    for s in ("cal","holdout"):
        assert int(target[s][2].sum())>=20,"insufficient caption support"
    fit=acquire(pp["fit"],"fit");cal=acquire(pp["cal"],"cal")
    y,z,_=target["fit"];weight=((len(y)-y.sum(0))/y.sum(0).clamp_min(1)).sqrt().clamp(1,10)
    models={}
    for mode in MODES:
        ff,_=make_features(fit,pp["fit"],mode,"original");cc,_=make_features(cal,pp["cal"],mode,"original")
        for seed in SEEDS:
            torch.manual_seed(seed);net=Model(len(words));init=digest_state(net)
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.004)
            rng=np.random.default_rng(seed);best=None
            for epoch in range(1,EPOCHS+1):
                net.train()
                for ix in np.array_split(rng.permutation(len(pp["fit"])),int(np.ceil(len(pp["fit"])/8))):
                    ids=np.stack([2*ix,2*ix+1],1).ravel()
                    a,b=collate([ff[i] for i in ids]);loss,_=calc(net(a,b),y[ids],z[ids],weight)
                    assert torch.isfinite(loss)
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                report=evaluate(net,cc,pp["cal"],*target["cal"],weight)
                emit("T60_CAL",{"mode":mode,"seed":seed,"epoch":epoch,**{k:v for k,v in report.items() if k!="by_recording"}})
                key=(report["strict"],-report["loss"],-epoch)
                if best is None or key>best[0]:best=(key,{k:v.detach().clone() for k,v in net.state_dict().items()},epoch)
            net.load_state_dict(best[1]);models[(mode,seed)]=net
            emit("T60_FROZEN",{"mode":mode,"seed":seed,"epoch":best[2],"initial_sha256":init,"weights_sha256":digest_state(net)})
        del ff,cc
    del fit,cal
    for seed in SEEDS:
        # The initial digest is recorded for external audit of equivalent initializations.
        assert len([m for m in models if m[1]==seed])==3
    emit("T60_ALL_FROZEN",{"models":len(models),"holdout_geometry_opened":False,"official_test_opened":False})
    bank=acquire(pp["holdout"],"holdout")
    for mode in MODES:
        for ctrl in (CONDITIONS if mode!="nuisance" else ("original","empty")):
            if ctrl=="empty":
                for seed in SEEDS:emit("T60_RESULT",{"mode":mode,"seed":seed,"condition":ctrl,"pairs":len(pp["holdout"]),"strict":0,"assigned":0,"coverage":0.,"abstained":2*len(pp["holdout"]),"no_forward":True})
                continue
            f,changes=make_features(bank,pp["holdout"],mode,ctrl)
            for seed in SEEDS:
                net=models[(mode,seed)];t=time.perf_counter()
                result=evaluate(net,f,pp["holdout"],*target["holdout"],weight)
                emit("T60_RESULT",{"mode":mode,"seed":seed,"condition":ctrl,"geometry_intervention":changes,"evaluation_seconds":time.perf_counter()-t,**result})
            del f
    emit("T60_COMPLETE",{"models":len(models),"official_test_opened":False,"promotion":False,"scope":"weak caption association; not free translation; no corpus or weights exported"})

if __name__=="__main__":
    if "--smoke" in sys.argv:smoke()
    else:main()
