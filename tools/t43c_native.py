"""T43-C-N: causal hidden digit reconstruction on original GloSL LSA-T .pose.
Same T42 admitted clips. Artificial occlusions on observed joints; no real
occlusion ground truth, streaming deployment or linguistic meaning asserted.
Only weights, source receipts and error statistics exported.
"""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections,hashlib,json,math,pathlib,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import t41_temporal_resolution as source
from t41_temporal_resolution import old,data
P=pathlib.Path("audit_t43c");P.mkdir(exist_ok=True)
PRE=pathlib.Path("t42_frozen")
source.OUT=P;source.CACHE=pathlib.Path("_t43c_private_cache");source.CACHE.mkdir(exist_ok=True)
T,G,K,D,BS,EP=24,6,104,48,64,7
SEEDS=(432202,432203,432204);MODES=("relation","raw","nuisance")
EDGES=[(i,j) for h in (0,21) for i in range(h,h+21) for j in range(i+1,h+21)]+[(i,21+j) for i in (0,4,8,12,16,20) for j in (0,4,8,12,16,20)]
EI,EJ=np.array(EDGES).T;FD=3*K+10+1+8+1+3*len(EDGES)
def sha(x):return hashlib.sha256(x).hexdigest()
def fh(p):return sha(pathlib.Path(p).read_bytes())
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def dump(n,o):(P/n).write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
def take(q,ix):return tuple(v[ix] for v in q)
def window_set(receipts,stage):
    out=[];rr=[];rejected=collections.Counter()
    order=np.r_[33:75,0:33,75:104]
    for cid,spec in sorted(receipts.items()):
        p=source.CACHE/(spec["sha256"]+".npz")
        assert fh(p)==spec["cache_sha256"]
        with np.load(p,allow_pickle=False) as q:
            fps=float(q["fps"]);ix=source.sample_indices(len(q["x"]),fps,"physical16")
            x=q["x"][ix][:,order];m=q["mask"][ix][:,order];t=ix/fps
        rng=np.random.default_rng(int(sha(cid.encode())[:12],16)+432201)
        starts=list(range(int(rng.integers(0,T)),len(x)-T+1,T))
        if not starts and len(x)>=T:starts=[0]
        if len(starts)>8:starts=sorted(rng.choice(starts,8,replace=False).tolist())
        if not starts:rejected["no_full_window"]+=1
        for st in starts:
            a=x[st:st+T];mm=m[st:st+T];clock=t[st:st+T];cand=[]
            if np.any(np.diff(clock)<=0) or np.max(np.diff(clock))>.14:rejected["clock"]+=1;continue
            for d in range(10):
                w=21*(d//5);j=w+1+4*(d%5)
                if not mm[:,w].all():continue
                for l in range(5,T-G-4):
                    if mm[l-2:l+G,j:j+4].all():cand.append((d,l))
            if not cand:rejected["no_observed_target"]+=1;continue
            d,l=cand[int(rng.integers(len(cand)))];w=21*(d//5);j=w+1+4*(d%5);r=l+G
            mcp=[w+1+4*k for k in range(5) if k!=d%5]
            ok=mm[:l,mcp]&mm[:l,w:w+1];dist=np.linalg.norm(a[:l,mcp]-a[:l,w:w+1],axis=-1);sc=float(np.median(dist[ok])) if ok.any() else 0.
            if not np.isfinite(sc) or sc<.012:rejected["prefix_scale"]+=1;continue
            g=(a-a[:,w:w+1])/sc;y=g[l:r,j:j+4].reshape(G,8).copy()
            last=g[l-1,j:j+4].reshape(8);vel=(last-g[l-2,j:j+4].reshape(8))/(clock[l-1]-clock[l-2]);elapsed=(clock[l:r]-clock[l-1]).astype(np.float32)
            persist=np.broadcast_to(last,(G,8)).copy();cv=persist+elapsed[:,None]*vel
            obs=mm.copy();obs[l:r,j:j+4]=False;obs[r:]=False
            g=np.where(obs[...,None],np.clip(g,-30,30),0).astype(np.float32)
            one=np.eye(10,dtype=np.float32)[d];flag=np.zeros(T,np.float32);flag[l:r]=1
            base=np.zeros((T,8),np.float32);base[l:r]=persist;ec=np.zeros(T,np.float32);ec[l:r]=elapsed
            out.append((g,obs,one,flag,base,ec,y.astype(np.float32),persist.astype(np.float32),cv.astype(np.float32),np.int64(l)))
            rr.append({"id":cid,"episode":spec["episode"],"source_sha256":spec["sha256"],"native_start":int(ix[st]),"native_end":int(ix[st+T-1]),"digit":d,"gap_start":l,"gap_seconds":float(elapsed[-1]),"scale":sc,"mask_sha256":sha(obs.tobytes()),"persistence_mae":float(np.abs(persist-y).mean()),"velocity_mae":float(np.abs(cv-y).mean())})
    assert len(out)>=100
    q=tuple(torch.from_numpy(np.stack([r[i] for r in out])) for i in range(10))
    for i in range(len(q[0])):
        d=int(q[2][i].argmax());j=21*(d//5)+1+4*(d%5);l=int(q[-1][i]);assert not q[1][i,l:l+G,j:j+4].any() and not q[1][i,l+G:].any()
    dump(stage+"_windows.json",{"rows":rr,"rejections":dict(rejected),"clips":len({r["id"] for r in rr}),"episodes":len({r["episode"] for r in rr})})
    print("T43CN_WINDOWS",stage,len(rr),len({r["id"] for r in rr}),dict(rejected),flush=True)
    return q,rr
def feature(q,mode,kind="original"):
    x,m,one,flag,base,clock,y,p,cv,l=q;x=x.clone();m=m.bool()
    if kind!="original":
        # Causal interventions: last visible prefix point or actual past lag.
        for i in range(len(x)):
            a=int(l[i]);z=a+G
            for k in range(K):
                prev=torch.where(m[i,:a,k])[0];hold=x[i,prev[-1],k].clone() if len(prev) else torch.zeros(2)
                for t in range(a,z):
                    if not m[i,t,k]:continue
                    if kind=="zero":x[i,t,k]=0
                    elif kind=="static":x[i,t,k]=hold
                    elif kind=="lag":
                        k0=t-3;x[i,t,k]=q[0][i,k0,k] if k0>=0 and m[i,k0,k] else hold
    if mode=="nuisance":
        for i in range(len(x)):
            d=int(one[i].argmax());j=21*(d//5)+1+4*(d%5);v=x[i,:,j:j+4].clone();x[i]=0;x[i,:,j:j+4]=v
    x=torch.where(m[...,None],x,torch.zeros_like(x));pm=m[:,:,EI]&m[:,:,EJ]
    e=(x[:,:,EI]-x[:,:,EJ] if mode=="relation" else x[:,:,EI])*pm[...,None]
    return torch.cat([x.flatten(2),m.float(),one[:,None].expand(-1,T,-1),flag[...,None],base,clock[...,None],e.flatten(2),pm.float()],-1)
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.inp=nn.Linear(FD,D)
        self.conv=nn.ModuleList([nn.Conv1d(D,D,5),nn.Conv1d(D,D,5,dilation=2),nn.Conv1d(D,D,3,dilation=4)])
        self.norm=nn.ModuleList([nn.LayerNorm(D) for _ in self.conv]);self.out=nn.Linear(D,8)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,x):
        h=F.gelu(self.inp(x))
        for c,n in zip(self.conv,self.norm):
            h=n(h+F.gelu(c(F.pad(h.transpose(1,2),((c.kernel_size[0]-1)*c.dilation[0],0))).transpose(1,2)))
        return self.out(h)
def gap(z,l):return z[torch.arange(len(z))[:,None],l[:,None]+torch.arange(G)[None,:]]
@torch.inference_mode()
def predict(net,q,mode,kind="original"):
    net.eval();out=[]
    for i in torch.arange(len(q[0])).split(BS):
        v=take(q,i);out.append(v[-3]+gap(net(feature(v,mode,kind)),v[-1]))
    return torch.cat(out)
def errors(v,q):return (v-q[6]).abs().mean((1,2)),(v-q[6]).square().mean((1,2)).sqrt()
def train(seed,mode,fit,cal):
    torch.manual_seed(seed);net=Net();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003);rng=np.random.default_rng(seed);best=None;hist=[]
    for ep in range(EP):
        net.train();ls=[]
        for ids in np.array_split(rng.permutation(len(fit[0])),math.ceil(len(fit[0])/BS)):
            v=take(fit,ids);p=v[-3]+gap(net(feature(v,mode)),v[-1]);loss=F.smooth_l1_loss(p,v[6],beta=.1)
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();ls.append(float(loss.detach()))
        val=float(errors(predict(net,cal,mode),cal)[0].mean());hist.append({"epoch":ep+1,"loss":float(np.mean(ls)),"cal_mae":val})
        print("T43CN_EPOCH",seed,mode,ep+1,val,flush=True)
        if best is None or val<best[0]:best=(val,{k:x.detach().clone() for k,x in net.state_dict().items()},ep+1)
    net.load_state_dict(best[1]);path=P/f"{seed}_{mode}.safetensors";save_file(net.state_dict(),str(path));return net.eval(),{"epoch":best[2],"history":hist,"sha256":fh(path),"parameters":sum(p.numel() for p in net.parameters())}
def prefix_check(net,f):
    net.eval()
    with torch.inference_mode():
        a=net(f);ff=f.clone();ff[:,12:]=999.;assert torch.equal(a[:,:12],net(ff)[:,:12])
def smoke():
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True);net=Net().eval();net.out.weight.data.normal_()
    f=torch.randn(4,T,FD);prefix_check(net,f);net.train();net(f).square().mean().backward();assert torch.isfinite(net.inp.weight.grad).all()
    print("T43CN_PREFLIGHT causal prefix and gradient",flush=True)
def main():
    smoke()
    manifest=read(PRE/"SHA256SUMS.json")
    for path in ("frozen.json","protocol.json","fit_acquisition.json","cal_acquisition.json","dev_acquisition.json"):assert fh(PRE/path)==manifest[path]
    fr=read(PRE/"frozen.json");assert fh(PRE/"protocol.json")==fr["protocol_sha256"]
    exp={s:{r["id"]:r for r in read(PRE/(s+"_acquisition.json")) if r["status"]=="admitted"} for s in ("fit","cal","dev")}
    assert {s:len(v) for s,v in exp.items()}=={"fit":1023,"cal":144,"dev":238}
    ep={s:{r["episode"] for r in v.values()} for s,v in exp.items()}
    assert all(not(ep[a]&ep[b]) for a,b in (("fit","cal"),("fit","dev"),("cal","dev")))
    raw=source.DOWNLOADS.get(data.SOURCE["lsat"]["annotations"],24*1024*1024);assert sha(raw)==old.ANNOT_SHA
    rows=data.read_t(raw);by={r["id"]:v for r in rows if r["split"] in ("train","dev") and (v:=old.eligible(r)) is not None}
    for s,rs in exp.items():assert all(by[i]["split"]==("dev" if s=="dev" else "train") for i in rs)
    dump("protocol.json",{"scope":"Causal offline replay of artificially hidden observed finger geometry, original pinned GloSL LSA-T poses from T42 cohort. No TEST; no meaning/translation claim.","source_revision":old.REV,"annotation_sha256":old.ANNOT_SHA,"parent_frozen_sha256":fh(PRE/"frozen.json"),"cohort":{s:len(v) for s,v in exp.items()},"seeds":SEEDS,"epochs":EP,"modes":MODES,"selection":"CAL MAE only; same capacity and schedule in all arms","window":"16Hz nearest native frame indices and actual dt; 24 steps, hide 6 steps of one four-joint digit; no target future endpoint; target wrist remains visible; prefix-only scale from other digits; max 8 windows per clip","architecture":"48d left-only dilated temporal conv, per-timestep LayerNorm; no lookahead. Explicit hand pair offsets vs equal-size duplicated coordinate block; nuisance keeps only target history, masks, timing and persistence.","control":"persistence, past-only velocity, trained nuisance, causal last-prefix static, causal lag and zero other visible in-gap geometry; fixed original masks","test_policy":"no TEST acquisition, no geometry or full captions exported"})
    ff=source.acquire("fit",by,exp["fit"],True);cc=source.acquire("cal",by,exp["cal"],True)
    fit,rf=window_set(ff,"fit");cal,rc=window_set(cc,"cal")
    nets={};hist={}
    for seed in SEEDS:
        for mode in MODES:
            k=f"{seed}_{mode}";nets[k],hist[k]=train(seed,mode,fit,cal);dump("checkpoint.json",hist)
    dump("frozen.json",{"protocol_sha256":fh(P/"protocol.json"),"fit_windows_sha256":fh(P/"fit_windows.json"),"cal_windows_sha256":fh(P/"cal_windows.json"),"models":hist,"DEV_opened":False,"TEST_opened":False})
    del fit,cal
    dd=source.acquire("dev",by,exp["dev"],True);q,rr=window_set(dd,"dev")
    preds={"persistence":q[-3],"velocity":q[-2]};checks=0
    for k,net in nets.items():
        mode=k.split("_")[1];prefix_check(net,feature(take(q,torch.arange(8)),mode));checks+=8*12*8
        for kind in ("original","static","lag","zero") if mode=="relation" else ("original",):
            v=predict(net,q,mode,kind);preds[k+"_"+kind]=v
            z=Net();p=P/(k+".safetensors");assert fh(p)==hist[k]["sha256"];z.load_state_dict(load_file(str(p)),strict=True);assert torch.equal(v,predict(z,q,mode,kind));checks+=v.numel()
    metrics={};detail={};baseline=errors(preds["persistence"],q)[0]
    for k,p in preds.items():
        a,b=errors(p,q);per={}
        for ep0 in sorted({r["episode"] for r in rr}):
            ids=[i for i,r in enumerate(rr) if r["episode"]==ep0];per[ep0]={"windows":len(ids),"mae":float(a[ids].mean())}
        metrics[k]={"mae":float(a.mean()),"mean_rmse":float(b.mean()),"macro_mae":float(np.mean([r["mae"] for r in per.values()])),"better_than_persistence":int((a<baseline-1e-8).sum()),"by_episode":per}
        detail[k]={"mae":a.tolist(),"rmse":b.tolist()};print("T43CN_DEV",k,metrics[k]["mae"],metrics[k]["better_than_persistence"],flush=True)
    dump("report.json",{"metrics":metrics,"window_errors":detail,"verification":{"reinferred_values_and_prefix_checks":checks,"max_difference":0.,"no_test":True}})
    dump("SHA256SUMS.json",{p.name:fh(p) for p in P.iterdir() if p.is_file() and p.name!="SHA256SUMS.json"})
    print("T43CN_COMPLETE",len(rf),len(rc),len(rr),checks,flush=True)
if __name__=="__main__":
    import sys
    if "--smoke" in sys.argv:smoke()
    else:main()
