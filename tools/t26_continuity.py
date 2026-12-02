"""T26: learn paired motion continuations with matched context/target support.
Natural ASL train/dev; no LSA-T accessed by CI. No semantic annotations or media exported.
"""
import collections, csv, io, hashlib, json, pathlib, random, concurrent.futures as cf, os
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file
import t25_motion as old

P=pathlib.Path("audit")
REV="d714db758d7b542e7b5552e5c6cb34703d7d5ee0"
ANNOTATION_SHA="f9822bae99eaf3b1e53ebd4c7bcf29d3452eac2a7bd95a7349316f004c5a1867"
SEED=260202; L=old.L; H=old.H; K=old.K
MAX_ENDPOINT_DISTANCE=.45
# Equal masks for both candidates; no future targets used to select the nearest pair.
# Windows may not overlap within pairs or between pairs.
def paired_windows(x,m):
    raw=old.windows(x,m)
    starts=[i for i in range(0,len(x)-L-H+1,4)
            if (m[i+L:i+L+H,6:] & m[i+L-1:i+L,6:]).sum()>=H*21
            and m[i:i+L,6:].mean()>=.55]
    assert len(starts)==len(raw)
    used=[]; out=[]
    def free(i):
        return all(abs(i-k)>=L+H for k in used)
    for i,(a,am,ay,av) in zip(starts,raw):
        if not free(i):continue
        options=[]
        for j,(b,bm,by,bv) in zip(starts,raw):
            if j<=i or j-i<L+H or not free(j):continue
            cm=am&bm
            cv=av&bv&cm[-1:,6:]
            if cm[:,6:].mean()<.55 or cv.sum()<H*21:continue
            support=cm[-1,6:]
            if support.sum()<21:continue
            dist=np.linalg.norm(a[-1,6:][support]-b[-1,6:][support],axis=-1).mean()
            if dist<=MAX_ENDPOINT_DISTANCE:options.append((float(dist),j,b,by,cm,cv))
        if not options:continue
        dist,j,b,by,cm,cv=min(options,key=lambda q:(q[0],q[1]))
        used.extend([i,j])
        # Compare future displacements from their OWN last visible pose, rather than absolute coordinates.
        # The masks supplied to the model are shared history masks only. Shared future mask is scoring only.
        xpair=np.stack([a,b]); ypair=np.stack([ay-a[-1:,6:],by-b[-1:,6:]])
        out.append((xpair,cm,ypair,cv,i,j,dist))
    return out

def stack(rows):
    return tuple(torch.from_numpy(np.stack([r[k] for r in rows])) for k in range(4))

class PairNet(nn.Module):
    def __init__(self,mode="dynamic"):
        super().__init__();self.mode=mode
        self.inp=nn.Linear(5*K,96)
        self.gru=nn.GRU(96,96,batch_first=True)
        self.out=nn.Sequential(nn.Linear(96,128),nn.GELU(),nn.Linear(128,H*42*2))
    def forward(self,x,m):
        # x: B,T,K,2; masks only for observed history.
        x=torch.where(m[...,None],x,torch.zeros_like(x))
        anchor=x[:,-1:]
        delta=torch.where((m&m[:,-1:])[...,None],x-anchor,torch.zeros_like(x))
        if self.mode in ("static","mask"):delta=torch.zeros_like(delta)
        if self.mode=="mask":anchor=torch.zeros_like(anchor)
        a=anchor.expand_as(x)*m[...,None]
        f=torch.cat([delta.flatten(2),a.flatten(2),m.float()],-1)
        _,h=self.gru(torch.relu(self.inp(f)))
        return self.out(h[0]).reshape(-1,H,42,2)

def paired_predict(net,x,m):
    n=len(x);m=m[:,None].expand(-1,2,-1,-1).reshape(-1,L,K)
    return net(x.reshape(-1,L,K,2),m).reshape(n,2,H,42,2)
def matrix(pred,y,v):
    # p=B,2,H,42,2; candidates identical scoring support, same duration.
    d=(pred[:,:,None]-y[:,None]).square().sum(-1).clamp_min(1e-12).sqrt()
    return (d*v[:,None,None]).sum((-1,-2))/v.sum((-1,-2))[:,None,None].clamp_min(1)
def aggregate(E):
    a,b,c,d=E[:,0,0],E[:,0,1],E[:,1,0],E[:,1,1]
    margin=b+c-a-d
    return {"n":len(E),"assigned":int((margin>1e-7).sum()),"ties":int((margin.abs()<=1e-7).sum()),
            "strict":int(((a+1e-7<b)&(d+1e-7<c)).sum()),"mean_margin":float(margin.mean()),
            "mean_error":float((a+d).mean()/2)}
def fit(tr,dv,mode,rank):
    torch.manual_seed(SEED)
    net=PairNet(mode);opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.001)
    trace=[];best=None
    x,m,y,v=tr; xd,md,yd,vd=dv
    for ep in range(24):
        net.train()
        for ids in torch.randperm(len(x)).split(64):
            p=paired_predict(net,x[ids],m[ids]);target=y[ids];mask=v[ids]
            loss=(nn.functional.smooth_l1_loss(p,target,reduction="none",beta=.1)*mask[:,None,...,None]).sum()/(mask.sum()*4).clamp_min(1)
            if rank:
                E=matrix(p,target,mask)
                # Strict row margins: use both candidates equally. Softplus discourages choosing generic futures.
                margins=torch.stack([E[:,0,1]-E[:,0,0],E[:,1,0]-E[:,1,1]],1)
                loss=loss+.10*nn.functional.softplus(-margins/.08).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        net.eval()
        with torch.inference_mode():E=matrix(paired_predict(net,xd,md),yd,vd);s=aggregate(E)
        trace.append(s)
        # Predeclared dev selection: maximize assignment; tie-break on strict, then forecast error.
        key=(s["assigned"]+.5*s["ties"],s["strict"],-s["mean_error"])
        if best is None or key>best[0]:best=(key,{k:t.detach().clone() for k,t in net.state_dict().items()},ep+1)
    net.load_state_dict(best[1]);return net.eval(),trace,best[2]
def permute(x,m,seed):
    # Same permutation for each pair side; last context frame fixed.
    x=x.clone();rng=np.random.default_rng(seed)
    for i in range(len(x)):
        by=collections.defaultdict(list)
        for t in range(L-1):by[m[i,t].numpy().tobytes()].append(t)
        for ids in by.values():x[i,:,ids]=x[i,:,rng.permutation(ids).tolist()].clone()
    return x
def predictions(models,x,m):
    n=len(x);mm=m[:,None].expand(-1,2,-1,-1).reshape(-1,L,K)
    xx=x.reshape(-1,L,K,2); last=xx[:,-1:,6:]
    ret={"persistence":torch.zeros((n,2,H,42,2)),
         "velocity":(old.baseline(xx*mm[...,None],mm,"velocity")-last*mm[:,-1:,6:,None]).reshape(n,2,H,42,2)}
    for k,net in models.items():ret[k]=paired_predict(net,x,m)
    for s in (11,23,37):ret["rank_shuffle_"+str(s)]=paired_predict(models["rank"],permute(x,m,s),m)
    z=x[:,:,-1:].expand_as(x).clone()
    ret["rank_static_history"]=paired_predict(models["rank"],z,m)
    ret["rank_zero"]=paired_predict(models["rank"],torch.zeros_like(x),m)
    return ret
def score(models,seqs):
    rows=[]
    for key,(x,m) in seqs.items():
        p=paired_windows(x,m)
        if not p:rows.append({"id":key,"n":0});continue
        a,b,c,d=stack(p)
        with torch.inference_mode():Es={k:matrix(pred,c,d) for k,pred in predictions(models,a,b).items()}
        rows.append({"id":key,"n":len(p),"pairs":[{"a":r[4],"b":r[5],"endpoint_distance":r[6],"target_support":int(r[3].sum())} for r in p],"metrics":{k:aggregate(e) for k,e in Es.items()},"matrices":{k:e.tolist() for k,e in Es.items()}})
    return rows
def summarize(rows):
    rows=[r for r in rows if r["n"]];n=sum(r["n"] for r in rows)
    return {k:{"pairs":n,"clips":len(rows),"assigned":sum(r["metrics"][k]["assigned"] for r in rows),"ties":sum(r["metrics"][k]["ties"] for r in rows),
        "strict":sum(r["metrics"][k]["strict"] for r in rows),
        "macro_assignment":float(np.mean([(r["metrics"][k]["assigned"]+.5*r["metrics"][k]["ties"])/r["n"] for r in rows])),
        "macro_error":float(np.mean([r["metrics"][k]["mean_error"] for r in rows]))} for k in rows[0]["metrics"]}
def main():
    P.mkdir(exist_ok=True);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    base="https://huggingface.co/datasets/"+old.REPO+"/resolve/"+REV+"/"
    raw=old.fetch(base+"annotations.csv",40_000_000)
    if old.sha(raw)!=ANNOTATION_SHA:raise ValueError("annotation hash")
    rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    # same T25 selection with pinned revision and deterministic historical selection algorithm.
    tr=old.choose(rows,"train",128);dv=old.choose(rows,"dev",32)
    assert len(tr)==128 and len(dv)==32 and not ({r["video_ref"] for r in tr}&{r["video_ref"] for r in dv})
    protocol={"seed":SEED,"revision":REV,"annotation_sha256":ANNOTATION_SHA,
              "train_ids":[r["id"] for r in tr],"dev_ids":[r["id"] for r in dv],"L":L,"H":H,"max_endpoint_distance":MAX_ENDPOINT_DISTANCE,"same_recording":True,"same_history_mask":True,"same_target_mask":True,"nonoverlap":True,"selection":"dev assignment ties half, strict then lower error","scope":"natural ASL visual continuation, no LSA-T fit or semantics"}
    (P/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    with cf.ThreadPoolExecutor(max_workers=12) as ex:result=list(ex.map(lambda r:old.download(r,base),tr+dv))
    good={i:s for i,s,m in result if s is not None};metadata=[m for i,s,m in result]
    trs={r["id"]:good[r["id"]] for r in tr if r["id"] in good};dvs={r["id"]:good[r["id"]] for r in dv if r["id"] in good}
    (P/"acquisition.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    if len(trs)!=128 or len(dvs)!=32:raise ValueError("retrieval incomplete")
    trows=[w for x,m in trs.values() for w in paired_windows(x,m)];drows=[w for x,m in dvs.values() for w in paired_windows(x,m)]
    print("Pairs train",len(trows),"dev",len(drows),flush=True)
    if len(trows)<100 or len(drows)<25:raise ValueError("insufficient pair support")
    t=stack(trows);d=stack(drows);models={};hist={}
    for name,mode,rank in [("rank","dynamic",True),("forecast","dynamic",False),("static","static",True),("mask","mask",True)]:
        net,trace,epoch=fit(t,d,mode,rank);models[name]=net;hist[name]={"trace":trace,"selected_epoch":epoch}
        save_file(net.state_dict(),str(P/(name+".safetensors")))
    rr=score(models,dvs)
    report={"train_pairs":len(trows),"dev_pairs":len(drows),"train_clips":len(trs),"dev_clips":len(dvs),"metrics":summarize(rr),"rows":rr,"history":hist,"weight_sha256":{k:old.sha((P/(k+".safetensors")).read_bytes()) for k in models},"scope":"development selected, natural ASL matched motion continuations, not lexical or semantic evaluation"}
    (P/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps({k:v for k,v in report.items() if k not in ("rows","history")},indent=2),flush=True)
if __name__=="__main__":main()
