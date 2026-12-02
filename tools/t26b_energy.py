"""T26-B: direct compatibility of observed past/future segments. NOT a future predictor.
No text, no LSA-T fit. Same frozen disjoint DEV pairs as T26. Expanded pairs only in ASL TRAIN."""
import collections,csv,io,json,pathlib,concurrent.futures as cf,os,random
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file
import t25_motion as old
import t26_continuity as base
L,H,K=base.L,base.H,base.K
P=pathlib.Path("audit");SEED=260203

def expanded_pairs(x,m):
    raw=old.windows(x,m)
    starts=[i for i in range(0,len(x)-L-H+1,4)
            if (m[i+L:i+L+H,6:] & m[i+L-1:i+L,6:]).sum()>=H*21
            and m[i:i+L,6:].mean()>=.55]
    assert len(starts)==len(raw)
    out=[]
    for k,(i,(a,am,ay,av)) in enumerate(zip(starts,raw)):
        opts=[]
        for j,(b,bm,by,bv) in zip(starts[k+1:],raw[k+1:]):
            if j-i<L+H:continue
            cm=am&bm;cv=av&bv&cm[-1:,6:];support=cm[-1,6:]
            if cm[:,6:].mean()<.55 or cv.sum()<H*21 or support.sum()<21:continue
            dist=float(np.linalg.norm(a[-1,6:][support]-b[-1,6:][support],axis=-1).mean())
            if dist<=base.MAX_ENDPOINT_DISTANCE:opts.append((dist,j,b,by,cm,cv))
        for dist,j,b,by,cm,cv in sorted(opts,key=lambda q:(q[0],q[1]))[:3]:
            out.append((np.stack([a,b]),cm,np.stack([ay-a[-1:,6:],by-b[-1:,6:]]),cv,i,j,dist))
    return out

class Encoder(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.inp=nn.Linear(d,64)
        self.tcn=nn.Sequential(nn.Conv1d(64,64,3,padding=1),nn.GELU(),nn.Conv1d(64,64,3,padding=1),nn.GELU())
        self.out=nn.Sequential(nn.Linear(128,64),nn.LayerNorm(64))
    def forward(self,x):
        h=torch.nn.functional.gelu(self.inp(x)).transpose(1,2)
        z=self.tcn(h)+h
        return torch.nn.functional.normalize(self.out(torch.cat([z.mean(-1),z[:,:,-1]],-1)),dim=-1)

class Energy(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.history=Encoder(5*K);self.future=Encoder(3*42)
    def forward(self,x,m,y,v):
        # x: B,2,L,K,2; m:B,L,K; y:B,2,H,42,2; v:B,H,42.
        n=len(x)
        m=m[:,None].expand(-1,2,-1,-1);v=v[:,None].expand(-1,2,-1,-1)
        x=torch.where(m[...,None],x,torch.zeros_like(x))
        anchor=x[:,:,-1:]
        delta=torch.where((m&m[:,:,-1:])[...,None],x-anchor,torch.zeros_like(x))
        if self.mode in ("static","mask"):delta=torch.zeros_like(delta)
        if self.mode=="mask":anchor=torch.zeros_like(anchor)
        a=anchor.expand_as(x)*m[...,None]
        f=torch.cat([delta.flatten(3),a.flatten(3),m.float()],-1)
        y=torch.where(v[...,None],y,torch.zeros_like(y))
        if self.mode=="mask":y=torch.zeros_like(y)
        g=torch.cat([y.flatten(3),v.float()],-1)
        q=self.history(f.reshape(-1,L,5*K)).reshape(n,2,64)
        k=self.future(g.reshape(-1,H,3*42)).reshape(n,2,64)
        return q@k.transpose(1,2)

def metrics(S):
    a,b,c,d=S[:,0,0],S[:,0,1],S[:,1,0],S[:,1,1]
    margin=a+d-b-c
    return {"n":len(S),"assigned":int((margin>1e-7).sum()),"ties":int((margin.abs()<=1e-7).sum()),
            "strict_rows":int(((a-b>1e-7)&(d-c>1e-7)).sum()),
            "strict_both":int(((a-b>1e-7)&(a-c>1e-7)&(d-b>1e-7)&(d-c>1e-7)).sum()),"mean_margin":float(margin.mean())}
def fit(tr,dv,mode):
    torch.manual_seed(SEED)
    net=Energy(mode);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    xx,mm,yy,vv=tr;dx,dm,dy,dv0=dv
    hist=[];best=None
    for ep in range(24):
        net.train()
        for ids in torch.randperm(len(xx)).split(128):
            S=net(xx[ids],mm[ids],yy[ids],vv[ids])
            a,b,c,d=S[:,0,0],S[:,0,1],S[:,1,0],S[:,1,1]
            margins=torch.stack([a-b,a-c,d-b,d-c],-1)
            loss=nn.functional.softplus((.08-margins)/.10).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        net.eval()
        with torch.inference_mode():s=metrics(net(dx,dm,dy,dv0))
        hist.append(s)
        # Select on source DEV strict both first, not on LSA or on assignment alone.
        key=(s["strict_both"],s["strict_rows"],s["assigned"]+.5*s["ties"],s["mean_margin"])
        if best is None or key>best[0]:best=(key,{k:t.detach().clone() for k,t in net.state_dict().items()},ep+1)
    net.load_state_dict(best[1]);return net.eval(),hist,best[2]
def score(models,seqs):
    rows=[]
    for id,(x,m) in seqs.items():
        pp=base.paired_windows(x,m)
        if not pp:rows.append({"id":id,"n":0});continue
        a,b,c,d=base.stack(pp)
        with torch.inference_mode():
            ss={k:net(a,b,c,d) for k,net in models.items()}
            ss["dynamic_static"]=models["dynamic"](a[:,:,-1:].expand_as(a),b,c,d)
            ss["dynamic_zero"]=models["dynamic"](torch.zeros_like(a),b,c,d)
            for seed in (11,23,37):ss["dynamic_shuffle_"+str(seed)]=models["dynamic"](base.permute(a,b,seed),b,c,d)
        rows.append({"id":id,"n":len(pp),"pairs":[{"a":r[4],"b":r[5],"endpoint_distance":r[6],"target_support":int(r[3].sum())} for r in pp],
                     "metrics":{k:metrics(s) for k,s in ss.items()},"scores":{k:s.tolist() for k,s in ss.items()}})
    return rows
def summary(rows):
    good=[r for r in rows if r["n"]];n=sum(r["n"] for r in good)
    return {k:{"pairs":n,"clips":len(good),
      **{f:sum(r["metrics"][k][f] for r in good) for f in ("assigned","ties","strict_rows","strict_both")},
      "macro_assignment":float(np.mean([(r["metrics"][k]["assigned"]+.5*r["metrics"][k]["ties"])/r["n"] for r in good]))} for k in good[0]["metrics"]}
def main():
    P.mkdir(exist_ok=True);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    prefix="https://huggingface.co/datasets/"+old.REPO+"/resolve/"+base.REV+"/"
    raw=old.fetch(prefix+"annotations.csv",40_000_000);assert old.sha(raw)==base.ANNOTATION_SHA
    rr=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    tr=old.choose(rr,"train",128);dv=old.choose(rr,"dev",32)
    assert len(tr)==128 and len(dv)==32 and not ({r["video_ref"] for r in tr}&{r["video_ref"] for r in dv})
    protocol={"revision":base.REV,"annotation_sha256":base.ANNOTATION_SHA,"train_ids":[r["id"] for r in tr],"dev_ids":[r["id"] for r in dv],"seed":SEED,"same_dev_pairs_as_T26":True,"train_pair_expansion":"at most 3 nearest same-clip contexts per anchor; no overlap inside pair; overlap across training pairs allowed","selection":"strict_both, strict_rows, assignment half credit for ties, then mean margin; DEV ASL only","scope":"observed motion compatibility, future candidates provided only for this task; not forecasting or translation"}
    (P/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    with cf.ThreadPoolExecutor(max_workers=12) as ex:results=list(ex.map(lambda r:old.download(r,prefix),tr+dv))
    good={i:s for i,s,_ in results if s is not None};assert len(good)==160
    (P/"acquisition.json").write_text(json.dumps([r for _,_,r in results],indent=2),encoding="utf-8")
    ts={r["id"]:good[r["id"]] for r in tr};ds={r["id"]:good[r["id"]] for r in dv}
    tp=[p for x,m in ts.values() for p in expanded_pairs(x,m)];dp=[p for x,m in ds.values() for p in base.paired_windows(x,m)]
    assert len(tp)>=241 and len(dp)==62
    t=base.stack(tp);d=base.stack(dp);models={};hist={}
    print("TRAIN pairs",len(tp),"DEV pairs",len(dp),flush=True)
    for name in ("dynamic","static","mask"):
        net,trace,ep=fit(t,d,name);models[name]=net;hist[name]={"selected_epoch":ep,"trace":trace}
        save_file(net.state_dict(),str(P/(name+".safetensors")))
    rows=score(models,ds);report={"train_pairs":len(tp),"dev_pairs":len(dp),"metrics":summary(rows),"rows":rows,"history":hist,"weight_sha256":{k:old.sha((P/(k+".safetensors")).read_bytes()) for k in models}}
    (P/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps({k:v for k,v in report.items() if k not in ("rows","history")},indent=2))
if __name__=="__main__":main()
