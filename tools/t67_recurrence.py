"""T67: cross-recording weak recurrence, FIT-only feasibility; no translation claim.
No prior CAL/holdout geometry, official DEV/TEST, corpus or weight export."""
import collections, math, pathlib, sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from t64_transfer_train import target_plan,target_acquire,intervention
from t64_shared import Shared,collate
from t60_causal_alignment import DL,data,sha,emit,digest_state

SEEDS=(671203,671204)
ARMS=("local","global","nuisance","shuffled")
EPOCHS=4
EPS=1e-6

def cycles(pairs,allowed=None,limit=96):
    # The textual cue is weak supervision only: neither necessary nor sufficient
    # evidence of a sign, meaning, or absence of meaning in the negative clip.
    index=collections.defaultdict(list)
    for i,p in enumerate(pairs):
        a,b=p["members"]
        for k,(u,v) in enumerate(((a,b),(b,a))):
            for w in u["words"]-v["words"]:
                if allowed is None or w in allowed:index[w].append((i,k))
    candidates=[]
    for w,entries in sorted(index.items()):
        if len(entries)>max(3,len(pairs)*.45):continue
        for j,(i,k) in enumerate(entries):
            for h,l in entries[j+1:]:
                if pairs[i]["episode"]==pairs[h]["episode"]:continue
                a,b=pairs[i]["members"][k],pairs[i]["members"][1-k]
                c,d=pairs[h]["members"][l],pairs[h]["members"][1-l]
                # Require one shared exclusive cue, so other shared differences
                # cannot automatically be treated as the target.
                if (a["words"]-b["words"])&(c["words"]-d["words"])!={w}:continue
                cost=abs(math.log(a["duration"]/c["duration"]))+abs(math.log(b["duration"]/d["duration"]))
                if cost>.8:continue
                candidates.append((cost,w,i,k,h,l))
    counts=collections.Counter();usage=collections.Counter();out=[]
    for _,w,i,k,h,l in sorted(candidates):
        if counts[w]>=4 or usage[i]>=3 or usage[h]>=3:continue
        out.append((2*i+k,2*i+1-k,2*h+l,2*h+1-l,w))
        counts[w]+=1;usage[i]+=1;usage[h]+=1
        if len(out)>=limit:break
    return out

def score(z,w,m,n,mode):
    if mode=="global":
        a=(z*m[...,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1)
        b=(w*n[...,None]).sum(1)/n.sum(1,keepdim=True).clamp_min(1)
        return F.cosine_similarity(a,b,dim=-1,eps=1e-6)
    s=F.normalize(z,dim=-1,eps=1e-6)@F.normalize(w,dim=-1,eps=1e-6).transpose(-1,-2)
    mask=m[:,:,None]&n[:,None,:]
    return (torch.logsumexp((8*s).masked_fill(~mask,-1e4),dim=(1,2))-mask.sum((1,2)).clamp_min(1).log())/8

class Reader(nn.Module):
    def __init__(self,arm):
        super().__init__();self.shared=Shared();self.arm=arm
    def view(self,x,m,v):
        f,obs=self.shared.frame(x,m&v[...,None])
        link=obs[:,1:]&obs[:,:-1]&v[:,1:]&v[:,:-1]
        d=torch.cat((torch.zeros_like(f[:,:1]),(f[:,1:]-f[:,:-1])*link[...,None]),1)
        links=torch.cat((torch.zeros_like(obs[:,:1]),link),1)
        o,_=self.shared.atlas(torch.cat((f,d,links[...,None].float()),-1),v)
        return o["context"]+o["units"]@self.shared.atlas.codebook,obs&v
    def forward(self,x,m,v):
        null,obs=self.view(torch.zeros_like(x),m,v)
        if self.arm=="nuisance":z=null
        else:
            visual,observed=self.view(x,m,v)
            assert torch.equal(obs,observed)
            z=visual-null
        # Masked four-native-frame pooling, not a claimed physical time scale.
        pad=(-z.shape[1])%4
        z=F.pad(z*obs[...,None],(0,0,0,pad))
        obs=F.pad(obs,(0,pad),value=False).reshape(len(z),-1,4)
        z=z.reshape(len(z),-1,4,z.shape[-1]).sum(2)/obs.sum(2).clamp_min(1)[...,None]
        return z,obs.any(2)

def batch(net,bank,cc,flip=None):
    ix=np.array([c[:4] for c in cc])
    if flip is not None:
        ix[flip,2:4]=ix[flip,2:4][:,::-1]
    z,m=net(*collate([bank[i] for i in ix.ravel()]))
    z=z.reshape(len(ix),4,*z.shape[1:]);m=m.reshape(len(ix),4,-1)
    mode="global" if net.arm=="global" else "local"
    def s(a,b):return score(z[:,a],z[:,b],m[:,a],m[:,b],mode)
    p=s(0,2);g=torch.stack((p-s(1,2),p-s(0,3)),1)
    ok=m.any(2).all(1);return g,ok

@torch.inference_mode()
def evaluate(net,bank,cc):
    net.eval();g=[];ok=[]
    for k in range(0,len(cc),4):
        a,b=batch(net,bank,cc[k:k+4]);g.append(a);ok.append(b)
    g=torch.cat(g);ok=torch.cat(ok);strict=(g>EPS).all(1)&ok
    return {"cycles":len(cc),"admitted":int(ok.sum()),"strict":int(strict.sum()),
        "mean_margin":float(g[ok].mean()) if ok.any() else None,
        "exclusive_flags":strict.tolist()}

def smoke():
    u=torch.eye(8);a=torch.stack([u[0],u[1],u[1],u[1],u[1]])[None]
    b=torch.stack([u[0],u[2],u[2],u[2],u[2]])[None]
    c=torch.stack([u[3],u[5],u[5],u[5],u[5]])[None]
    d=torch.stack([u[4],u[6],u[6],u[6],u[6]])[None]
    m=torch.ones(1,5,dtype=torch.bool)
    for mode in ("local","global"):
        p=score(a,b,m,m,mode);assert p>score(c,b,m,m,mode) and p>score(a,d,m,m,mode)
        z=torch.cat((a,torch.randn(1,3,8)),1);mask=torch.cat((m,torch.zeros(1,3,dtype=torch.bool)),1)
        assert torch.allclose(p,score(z,b,mask,m,mode))
        assert torch.isfinite(score(z,b,mask&False,m,mode)).all()
    net=Reader("local");seq=[(np.random.default_rng(i).normal(size=(16,75,2)).astype("float32"),np.ones((16,75),bool)) for i in range(4)]
    g,ok=batch(net,seq,[(0,1,2,3,"fixture")]);assert ok.all() and torch.isfinite(g).all()
    F.softplus(.15-g).mean().backward()
    assert net.shared.hand.weight.grad is not None
    emit("T67_SMOKE",{"passed":True,"synthetic_only":True})

def main():
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True);smoke()
    raw=DL.fetch(data.SOURCE["lsat"]["annotations"],24*1024*1024).body
    pp=target_plan(raw)["fit"]
    groups=sorted({p["episode"] for p in pp},key=lambda x:sha(("T67"+x).encode()))
    assert len(groups)>=6,"insufficient disjoint FIT recordings"
    dev=set(groups[:max(3,len(groups)//3)])
    fit=[p for p in pp if p["episode"] not in dev];val=[p for p in pp if p["episode"] in dev]
    fc=cycles(fit);vc=cycles(val,{c[4] for c in fc},32)
    emit("T67_PLAN",{"scope":"T64 FIT only; within-experiment recording split, not blind historical test",
        "fit_recordings":len(groups)-len(dev),"val_recordings":len(dev),"fit_pairs":len(fit),"val_pairs":len(val),
        "fit_cycles":len(fc),"val_cycles":len(vc),"fit_cues":len({c[4] for c in fc}),"val_cues":len({c[4] for c in vc}),
        "plan_sha256":sha(repr((fc,vc)).encode()),"source_sha256":sha(pathlib.Path(__file__).read_bytes())})
    if len(fc)<24 or len(vc)<8:
        emit("T67_STOP",{"reason":"insufficient recurrent cross-recording support","trained":False});return
    fb=target_acquire(fit,"T67_fit");vb=target_acquire(val,"T67_internal_val")
    # Fixed epochs. Internal validation is diagnostic, no selection or promotion.
    models={}
    for seed in SEEDS:
        for arm in ARMS:
            torch.manual_seed(seed);net=Reader(arm);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.004)
            rng=np.random.default_rng(seed);permuted=np.random.default_rng(seed+11).random(len(fc))<.5
            for epoch in range(EPOCHS):
                net.train();losses=[]
                for ix in np.array_split(rng.permutation(len(fc)),math.ceil(len(fc)/4)):
                    g,ok=batch(net,fb,[fc[i] for i in ix],permuted[ix] if arm=="shuffled" else None)
                    if not ok.any():continue
                    loss=F.softplus(6*(.15-g[ok])).mean()/6
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();losses.append(float(loss.detach()))
                assert losses
                emit("T67_EPOCH",{"seed":seed,"arm":arm,"epoch":epoch+1,"loss":float(np.mean(losses))})
            models[(seed,arm)]=net
            emit("T67_FROZEN",{"seed":seed,"arm":arm,"weights_sha256":digest_state(net)})
    ids=[r["id"] for p in val for r in p["members"]]
    for condition in ("original","static","reverse","shuffle","zero","empty"):
        view,change=intervention(vb,ids,condition) if condition not in ("original","empty") else (vb,None)
        for (seed,arm),net in models.items():
            result=evaluate(net,view,vc) if condition!="empty" else {"cycles":len(vc),"admitted":0,"strict":0,"exclusive_flags":[False]*len(vc)}
            emit("T67_RESULT",{"seed":seed,"arm":arm,"condition":condition,"change":change,**result})
    emit("T67_COMPLETE",{"promotion":False,"official_test_opened":False,"historical_eval_geometry_opened":False,"translation_claim":False})

if __name__=="__main__":
    if "--smoke" in sys.argv:smoke()
    else:main()
