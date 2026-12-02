"""T25: visual-only motion pretraining on natural ASL, not semantic transfer.
No LSA-T data opened by this job. No clips or poses included in outputs.
"""
import collections, csv, io, json, hashlib, pathlib, random, urllib.request, urllib.parse, concurrent.futures as cf, os, time
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
import numpy as np
import torch
from torch import nn
from pose_format import Pose
from safetensors.torch import save_file
import lsat_pose_bridge as bridge

P=pathlib.Path("audit");P.mkdir(exist_ok=True)
SEED=251202;L=12;H=6;K=48
REPO="pedroodb/glosl-how2sign"
def fetch(url,lim):
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"noncommercial-motion-research/1.0"}),timeout=45) as r:b=r.read(lim+1)
    if not b or len(b)>lim:raise ValueError("size")
    return b
def sha(b):return hashlib.sha256(b).hexdigest()
def normalize(x,m,wh):
    """XY relative to per-frame shoulder center, pixel-correct metric; body6+hands42."""
    m=np.asarray(m,bool); x=np.asarray(x,np.float32)*np.asarray(wh,np.float32)
    span=np.linalg.norm(x[:,11]-x[:,12],axis=-1)
    ok=m[:,11]&m[:,12]&(span>1e-5)&np.isfinite(span)
    ix=[0,11,12,13,14,15]+list(range(33,75))
    center=(x[:,11]+x[:,12])/2
    y=(x[:,ix]-center[:,None,:])/np.maximum(span[:,None,None],1e-5)
    v=m[:,ix]&ok[:,None]&np.isfinite(y).all(-1)
    return np.where(v[:,:,None],np.clip(y,-8,8),0).astype(np.float32),v
def sample(d):
    x,m=normalize(d["xy"],d["mask"],d["source_dimensions"])
    fps=d["fps"];ix=np.unique(np.rint(np.arange(0,len(x),fps/15)).astype(int));ix=ix[ix<len(x)]
    return x[ix],m[ix]
def windows(x,m):
    rows=[]
    for i in range(0,len(x)-L-H+1,4):
        p=x[i:i+L];pm=m[i:i+L];y=x[i+L:i+L+H,6:];ym=m[i+L:i+L+H,6:]&pm[-1,6:][None,:]
        # Admission is identical across models. No future mask enters model.
        if ym.sum()<H*21 or pm[:,6:].mean()<.55:continue
        rows.append((p,pm,y,ym))
    return rows
class Motion(nn.Module):
    def __init__(self,masked=False):
        super().__init__();self.masked=masked
        self.inp=nn.Linear(K*3,96);self.gru=nn.GRU(96,96,batch_first=True)
        self.out=nn.Sequential(nn.Linear(96,128),nn.GELU(),nn.Linear(128,H*42*2))
    def forward(self,x,m):
        xx=x*m[...,None]
        if self.masked:xx=torch.zeros_like(xx)
        f=torch.cat([xx.flatten(2),m.float()],-1)
        _,h=self.gru(torch.relu(self.inp(f)))
        y=self.out(h[0]).reshape(-1,H,42,2)
        return y if self.masked else y+xx[:,-1:,6:]
def baseline(x,m,k):
    last=x[:,-1:,6:]
    if k=="persistence":return last.repeat(1,H,1,1)
    valid=m[:,-1,6:]&m[:,-3,6:]
    v=((x[:,-1,6:]-x[:,-3,6:])/2).clamp(-.3,.3)*valid[...,None]
    return last+v[:,None]*torch.arange(1,H+1)[None,:,None,None]
def arrays(w):
    return tuple(torch.from_numpy(np.stack(v)) for v in zip(*w))
def fit(train,dev,masked):
    torch.manual_seed(SEED);model=Motion(masked)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    xt,mt,yt,vt=train;xd,md,yd,vd=dev
    history=[];best=None
    for ep in range(16):
        model.train()
        for ix in torch.randperm(len(xt)).split(128):
            p=model(xt[ix],mt[ix]);v=vt[ix,...,None]
            loss=(nn.functional.smooth_l1_loss(p,yt[ix],reduction="none",beta=.10)*v).sum()/(v.sum()*2).clamp_min(1)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        model.eval()
        with torch.inference_mode():
            y=torch.cat([model(x,m) for x,m in zip(xd.split(256),md.split(256))])
            e=errors(y,yd,vd).mean().item()
        history.append(e)
        if best is None or e<best[0]:best=(e,{k:t.detach().clone() for k,t in model.state_dict().items()},ep+1)
    model.load_state_dict(best[1]);return model.eval(),history,best[2]
def errors(pred,y,mask):
    return (((pred-y).square().sum(-1)+1e-12).sqrt()*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
def score(models,seqs):
    result={}
    for name,(x,m) in seqs.items():
        w=windows(x,m)
        if not w:result[name]={"windows":0};continue
        a,b,c,d=arrays(w)
        with torch.inference_mode():
            pred={"persistence":baseline(a,b,"persistence"),"velocity":baseline(a,b,"velocity"),**{k:torch.cat([net(xx,mm) for xx,mm in zip(a.split(256),b.split(256))]) for k,net in models.items()}}
            result[name]={"windows":len(w),"mean_error":{k:float(errors(p,c,d).mean()) for k,p in pred.items()},"per_horizon":{k:[float((((p[:,h]-c[:,h]).square().sum(-1)+1e-12).sqrt()*d[:,h]).sum()/d[:,h].sum()) for h in range(H)] for k,p in pred.items()}}
    return result
def download(r,base):
    i=r["id"]
    try:
        path=r["pose_file"]
        if not path.startswith("poses/") or ".." in path or not path.endswith(".pose"):raise ValueError("bad path")
        raw=fetch(base+urllib.parse.quote(path,safe="/"),30_000_000)
        d=bridge.decode(raw);x,m=sample(d)
        if not windows(x,m):raise ValueError("no admitted windows")
        return i,(x,m),{"id":i,"split":r["split"],"recording":r["video_ref"],"sha256":sha(raw),"frames":len(x),"windows":len(windows(x,m))}
    except Exception as e:return i,None,{"id":i,"split":r["split"],"recording":r.get("video_ref"),"error":f"{type(e).__name__}: {e}"}
def choose(rows,split,n):
    group=collections.defaultdict(list)
    for r in rows:
        if r["split"]==split and r["video_ref"] and 45<=int(r["n_frames"])<=450:group[r["video_ref"]].append(r)
    rng=random.Random(SEED);keys=sorted(group);rng.shuffle(keys)
    for k in keys:rng.shuffle(group[k])
    return [group[k][0] for k in keys[:n]]
def main():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    api=json.loads(fetch("https://huggingface.co/api/datasets/"+REPO,8_000_000))
    rev=api["sha"];assert len(rev)==40
    base="https://huggingface.co/datasets/"+REPO+"/resolve/"+rev+"/"
    card=json.loads(fetch(base+"card.json",2_000_000))
    raw=fetch(base+"annotations.csv",40_000_000)
    rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    tr=choose(rows,"train",128);dv=choose(rows,"dev",32)
    assert len(tr)==128 and len(dv)==32 and not ({r["video_ref"] for r in tr}&{r["video_ref"] for r in dv})
    protocol={"seed":SEED,"revision":rev,"annotation_sha256":sha(raw),"card":card,"train_ids":[r["id"] for r in tr],"dev_ids":[r["id"] for r in dv],"lookback":L,"horizon":H,"fps":15,"selection":"one per video_ref, no text read by model; only train and dev; no test rows downloaded","goal":"future hand geometry in natural ASL; no word/sign mapping and no semantic claims"}
    (P/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    with cf.ThreadPoolExecutor(max_workers=12) as ex:result=list(ex.map(lambda r:download(r,base),tr+dv))
    good={i:s for i,s,m in result if s is not None};metadata=[m for i,s,m in result]
    trs={r["id"]:good[r["id"]] for r in tr if r["id"] in good};dvs={r["id"]:good[r["id"]] for r in dv if r["id"] in good}
    (P/"acquisition.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print("Recovered",len(trs),len(dvs),"of",len(tr),len(dv),flush=True)
    if len(trs)<100 or len(dvs)<24:raise ValueError("insufficient coverage")
    train=arrays([w for x,m in trs.values() for w in windows(x,m)]);dev=arrays([w for x,m in dvs.values() for w in windows(x,m)])
    models={};history={}
    for name,masked in [("visual",False),("mask_only",True)]:
        net,trace,epoch=fit(train,dev,masked);models[name]=net;history[name]={"dev_mean_window":trace,"selected_epoch":epoch}
        save_file(net.state_dict(),str(P/(name+".safetensors")))
    res=score(models,dvs)
    macro={k:float(np.mean([r["mean_error"][k] for r in res.values() if r["windows"]])) for k in ("persistence","velocity","visual","mask_only")}
    report={"train_clips":len(trs),"dev_clips":len(dvs),"train_windows":len(train[0]),"dev_windows":len(dev[0]),"dev_macro_clip":macro,"dev_rows":res,"history":history,"weights":{k:sha((P/(k+".safetensors")).read_bytes()) for k in models},"scope":"visual-only cross-language pretraining, DEV used for checkpoint selection, no linguistic validation"}
    (P/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps({k:v for k,v in report.items() if k not in ("dev_rows","history")},indent=2),flush=True)
if __name__=="__main__":main()
