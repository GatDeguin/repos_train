"""T68: three-recording weak-caption recurrence; independent clip scores.
Research TRAIN only, not a blind test, not sign-word alignment or free translation.
No corpus, captions, per-person identifiers or weights exported.
"""
import collections, concurrent.futures as cf, itertools, math, pathlib, sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from t64_transfer_train import target_plan
from t60_causal_alignment import old,data,DL,bridge,sha,emit,digest_state

SEEDS=(681203,681204)
ARMS=("local","global","bodygate","nuisance","shuffled")
EPOCHS=4
EPS=1e-6
FACE=(1,4,10,13,14,17,33,133,159,145,263,362,386,374,61,291,70,63,105,66,107,336,296,334,293,300,78,308,152)

def choose(rows,groups,limit,allowed=None,exclude_text=()):
    """Metadata only: positive/negative pairs in three different recordings.
    The recurring cue is a noisy caption proxy, not a sign label.
    """
    by={g:sorted([r for r in rows if r["video_ref"]==g],key=lambda r:r["id"]) for g in groups}
    freq={g:collections.Counter(w for r in v for w in r["words"]) for g,v in by.items()}
    cues=collections.Counter(w for g in groups for w,n in freq[g].items() if 2<=n<=.5*len(by[g]))
    words=sorted([w for w,n in cues.items() if n>=3 and (allowed is None or w in allowed)],key=lambda w:(-cues[w],sha(("T68"+w).encode())))
    occupied=collections.defaultdict(list);used=set();texts=set(exclude_text);out=[]
    def free(r):
        return r["id"] not in used and r["text_hash"] not in texts and all(old.gap(r,s)>=1 for s in occupied[r["video_ref"]])
    for w in words:
        options={}
        for g in groups:
            if not 2<=freq[g][w]<=.5*len(by[g]):continue
            pos=[r for r in by[g] if w in r["words"] and free(r)]
            neg=[r for r in by[g] if w not in r["words"] and free(r)]
            pos=sorted(pos,key=lambda r:sha((w+r["id"]).encode()))[:24]
            neg=sorted(neg,key=lambda r:sha((w+r["id"]).encode()))[:72]
            p=[]
            for a in pos:
                for b in neg:
                    if old.gap(a,b)<1:continue
                    dur=abs(a["duration"]-b["duration"])/max(a["duration"],b["duration"])
                    ln=abs(len(a["tokens"])-len(b["tokens"]))/max(len(a["tokens"]),len(b["tokens"]))
                    if dur>.20 or ln>.40:continue
                    jac=len(a["words"]&b["words"])/len(a["words"]|b["words"])
                    p.append((dur+.35*ln+.1*(1-jac),a["id"],b["id"],a,b))
            if p:options[g]=sorted(p,key=lambda z:z[:3])[:8]
        best=None
        for gs in itertools.combinations(sorted(options),3):
            for pp in itertools.product(*(options[g] for g in gs)):
                rr=[r for p in pp for r in p[3:5]]
                if len({r["text_hash"] for r in rr})!=6:continue
                ex=[p[3]["words"]-p[4]["words"] for p in pp]
                if set.intersection(*ex)!={w}:continue
                # Reject a recurrent cue carried by identical full positive text;
                # the test also requires three independently scored positives.
                key=(sum(p[0] for p in pp),tuple(r["id"] for r in rr))
                if best is None or key<best[0]:best=(key,rr)
        if best is None:continue
        rr=best[1]
        out.append((w,rr))
        for r in rr:
            used.add(r["id"]);texts.add(r["text_hash"]);occupied[r["video_ref"]].append(r)
        if len(out)>=limit:break
    return out

def plans(raw):
    pp=target_plan(raw)["fit"]
    gs=sorted({p["episode"] for p in pp},key=lambda x:sha(("T67"+x).encode()))
    retired=set(gs[:max(3,len(gs)//3)])
    remain=sorted(set(gs)-retired,key=lambda x:sha(("T68"+x).encode()))
    assert len(remain)>=6
    vg=set(remain[:3]);fg=set(remain[3:])
    rr=[q for r in data.read_t(raw) if r["split"]=="train" and r["video_ref"] in set(remain) and (q:=old.eligible(r)) is not None]
    train=choose(rr,sorted(fg),64)
    val=choose(rr,sorted(vg),24,{w for w,_ in train},{r["text_hash"] for _,a in train for r in a})
    assert not fg&vg and not ({r["id"] for _,a in train for r in a}&{r["id"] for _,a in val for r in a})
    assert not ({r["text_hash"] for _,a in train for r in a}&{r["text_hash"] for _,a in val for r in a})
    h=sha(repr([(w,[r["id"] for r in a]) for w,a in train+val]).encode())
    emit("T68_PLAN",{"eligible":len(rr),"fit_recordings":len(fg),"val_recordings":len(vg),"retired_T67_val_recordings":len(retired),"fit_triples":len(train),"val_triples":len(val),"fit_clips":6*len(train),"val_clips":6*len(val),"plan_sha256":h,"annotation_sha256":old.ANNOT_SHA,"script_sha256":sha(pathlib.Path(__file__).read_bytes()),"scope":"historical T67 FIT recordings only; new internal partition, not globally blind","weak_supervision":True})
    return train,val

def features(d):
    """Use observed points only. Palm geometry need not depend on shoulders.
    Coordinates in a common image plane, no calibrated depth or fabricated anchor.
    """
    ix=np.minimum(np.floor(np.arange(0,len(d["xy"])/d["fps"],1/16)*d["fps"]+1e-8).astype(int),len(d["xy"])-1)
    x=d["xy"][ix]*(d["source_dimensions"]/d["source_dimensions"][1])
    m=d["mask"][ix].copy()
    fx=d["face_xy"][ix][:,FACE]*(d["source_dimensions"]/d["source_dimensions"][1])
    fm=d["face_mask"][ix][:,FACE].copy()
    def normed(a,b,anchor,scale,ok):
        mask=b&ok[:,None]
        q=(a-anchor[:,None,:])/np.maximum(scale[:,None,None],1e-6)
        return np.where(mask[...,None],q.clip(-8,8),0).reshape(len(a),-1),np.repeat(mask,2,axis=1)
    span=np.linalg.norm(x[:,11]-x[:,12],axis=1)
    body=m[:,11]&m[:,12]&(span>1e-5)
    ctr=(x[:,11]+x[:,12])/2
    bg,bm=normed(x[:,:33],m[:,:33],ctr,span,body)
    f1,f2=FACE.index(33),FACE.index(263)
    fs=np.linalg.norm(fx[:,f1]-fx[:,f2],axis=1)
    face=fm[:,f1]&fm[:,f2]&(fs>1e-5)
    fc=(fx[:,f1]+fx[:,f2])/2
    fg,ff=normed(fx,fm,fc,fs,face)
    hand=[];good=[];oldgood=[]
    for k in (33,54):
        h=x[:,k:k+21];hm=m[:,k:k+21]
        dist=np.linalg.norm(h[:,[5,9,13,17]]-h[:,:1],axis=-1)
        valid=hm[:,[5,9,13,17]]&hm[:,:1]&(dist>1e-5)
        scale=(dist*valid).sum(1)/np.maximum(valid.sum(1),1)
        ok=hm[:,0]&(hm.sum(1)>=5)&(scale>1e-5)
        hg,mm=normed(h,hm,h[:,0],scale,ok)
        # Relative location only when its actual reference exists.
        wrist,wmm=normed(h[:,:1],hm[:,:1],ctr,span,ok&body)
        fwr,fwm=normed(h[:,:1],hm[:,:1],fc,fs,ok&face)
        hand.append((np.concatenate((hg,wrist,fwr),1),np.concatenate((mm,wmm,fwm),1)))
        good.append(ok);oldgood.append(body&hm[:,0]&(hm.sum(1)>=5))
    (a,am),(b,bm2)=hand
    cnt=am.astype(np.int8)+bm2.astype(np.int8)
    mean=(a+b)/np.maximum(cnt,1)
    dif=np.where(cnt==2,np.abs(a-b),0)
    both=good[0]&good[1]
    dist=np.linalg.norm(x[:,33]-x[:,54],axis=-1)[:,None]
    # Inter-wrist distance in image-height units, not a metric physical length.
    g=np.concatenate((bg,fg,mean,dif,np.where(both[:,None],dist,0)),1).astype(np.float32)
    mask=np.concatenate((bm,ff,cnt>0,cnt==2,both[:,None]),1)
    assert np.isfinite(g).all() and not g[~mask].any()
    obs=good[0]|good[1];gated=obs&body
    return g,mask,obs,gated,oldgood[0]|oldgood[1]

def acquire(triples,stage):
    rows=[r for _,a in triples for r in a]
    def one(r):
        raw=DL.fetch(r["pose_url"],40*1024*1024).body
        data.check_data(r,"pose",raw);d=bridge.decode(raw)
        assert len(d["xy"])==int(r["n_frames"]) and abs(d["fps"]-float(r["fps"]))<=.05
        return features(d),(r["id"],sha(raw),len(d["xy"]))
    bank=[];receipts=[]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for i,(a,rec) in enumerate(pool.map(one,rows),1):
            bank.append(a);receipts.append(rec)
            if i%64==0 or i==len(rows):emit("T68_ACQUIRE",{"stage":stage,"done":i,"planned":len(rows)})
    def support(k):
        flags=[int(a[k].sum())>=8 for a in bank]
        return {"frames":sum(int(a[k].sum()) for a in bank),"clips":sum(flags),"triples":sum(all(flags[i:i+6]) for i in range(0,len(flags),6))}
    emit("T68_SUPPORT",{"stage":stage,"clips":len(bank),"triples":len(triples),"frames":sum(len(a[0]) for a in bank),"independent":support(2),"bodygate":support(3),"legacy_proxy":support(4),"receipt_sha256":sha(repr(receipts).encode()),"transport":DL.snapshot()})
    return bank

def collate(bank,gate):
    t=max(len(a[0]) for a in bank);k=bank[0][0].shape[-1]
    x=torch.zeros(len(bank),t,k);m=torch.zeros(len(bank),t,k,dtype=torch.bool);o=torch.zeros(len(bank),t,dtype=torch.bool)
    for i,a in enumerate(bank):
        n=len(a[0]);x[i,:n]=torch.from_numpy(a[0]);m[i,:n]=torch.from_numpy(a[1]);o[i,:n]=torch.from_numpy(a[3 if gate else 2])
    m=m&o[...,None]
    return x*m,m,o

class Reader(nn.Module):
    def __init__(self,k,v,arm):
        super().__init__();self.arm=arm
        self.frame=nn.Linear(4*k,64)
        self.temporal=nn.Conv1d(64,64,5)
        self.head=nn.Linear(64,v,bias=False)
    def evidence(self,x,m,o):
        link=m[:,1:]&m[:,:-1]
        d=torch.cat((torch.zeros_like(x[:,:1]),(x[:,1:]-x[:,:-1])*link),1)
        lm=torch.cat((torch.zeros_like(m[:,:1]),link),1)
        h=F.gelu(self.frame(torch.cat((x,m.float(),d,lm.float()),-1)))*o[...,None]
        z=F.gelu(self.temporal(F.pad(h.transpose(1,2),(4,0))).transpose(1,2))+h
        return self.head(z)
    def forward(self,x,m,o):
        q0=self.evidence(torch.zeros_like(x),m,o)
        q=q0 if self.arm=="nuisance" else self.evidence(x,m,o)-q0
        n=o.sum(1);ok=n>=8
        if self.arm=="global":s=(q*o[...,None]).sum(1)/n[:,None].clamp_min(1)
        else:s=(torch.logsumexp((4*q).masked_fill(~o[...,None],-1e4),1)-n[:,None].clamp_min(1).log())/4
        return torch.where(ok[:,None],s,0),ok

def batch(net,bank,ix,labels,flip=None):
    scores,obs=net(*collate([bank[6*i+j] for i in ix for j in range(6)],net.arm=="bodygate"))
    y=torch.as_tensor(labels[ix],dtype=torch.long).repeat_interleave(6)
    s=scores.gather(1,y[:,None]).reshape(len(ix),3,2)
    g=s[:,:,0]-s[:,:,1]
    if flip is not None:g=g*torch.as_tensor(flip,dtype=g.dtype)
    ok=obs.reshape(len(ix),3,2).all(2)
    return g,ok

def intervene(bank,kind):
    out=[]
    for i,(x,m,*rest) in enumerate(bank):
        q=x.copy();rng=np.random.default_rng(681200+i)
        for j in range(x.shape[1]):
            ids=np.flatnonzero(m[:,j])
            if not len(ids):continue
            if kind=="static":q[ids,j]=x[ids,j].mean()
            elif kind=="reverse":q[ids,j]=x[ids[::-1],j]
            elif kind=="shuffle":q[ids,j]=x[rng.permutation(ids),j]
            elif kind=="zero":q[ids,j]=0
        out.append((q,m,*rest))
    return out

@torch.inference_mode()
def evaluate(net,bank,labels):
    net.eval();g=[];o=[]
    for ix in np.array_split(np.arange(len(labels)),math.ceil(len(labels)/2)):
        a,b=batch(net,bank,ix,labels);g.append(a);o.append(b)
    g=torch.cat(g);o=torch.cat(o);ok=o.all(1);strict=(g>EPS).all(1)&ok
    return {"triples":len(labels),"admitted":int(ok.sum()),"strict":int(strict.sum()),"pair_admitted":int(o.sum()),"pair_correct":int(((g>EPS)&o).sum()),"mean_margin":float(g[ok].mean()) if ok.any() else None,"admitted_flags":ok.tolist(),"strict_flags":strict.tolist()}

def smoke():
    torch.set_num_threads(3);torch.manual_seed(SEEDS[0])
    r=np.random.default_rng(1);x=r.uniform(.1,.9,(32,75,2)).astype("float32")
    d={"xy":x,"mask":np.ones((32,75),bool),"face_xy":r.uniform(.1,.9,(32,468,2)).astype("float32"),"face_mask":np.ones((32,468),bool),"source_dimensions":np.array([640,480]),"fps":16.}
    a=features(d);assert a[2].all() and a[3].all()
    d["mask"][:,11:13]=False;b=features(d)
    assert b[2].all() and not b[3].any() and not b[4].any()
    assert not b[0][~b[1]].any()
    # Same palm geometry under image-plane translation.
    d["xy"]+=np.array([.05,.03],np.float32);d["face_xy"]+=np.array([.05,.03],np.float32);c=features(d)
    assert np.array_equal(b[1],c[1]) and np.allclose(b[0],c[0],atol=3e-5,rtol=1e-5)
    # Independent clip admission: removing all hand observations forces abstention.
    d["mask"][:,33:]=False;empty=features(d);assert not empty[2].any()
    bank=[a,b,a,b,a,b];net=Reader(a[0].shape[1],1,"local");g,ok=batch(net,bank,np.array([0]),np.array([0]));assert ok.all() and torch.isfinite(g).all()
    F.softplus(-g).mean().backward();assert net.frame.weight.grad is not None
    q,obs=net(*collate(intervene(bank,"zero"),False));assert obs.all() and torch.allclose(q,torch.zeros_like(q),atol=1e-6)
    emit("T68_SMOKE",{"passed":True,"synthetic_only":True,"shoulder_missing_hand_support":True})

def main():
    smoke();torch.use_deterministic_algorithms(True)
    raw=DL.fetch(data.SOURCE["lsat"]["annotations"],24*1024*1024).body
    train,val=plans(raw)
    if len(train)<12 or len(val)<6:
        emit("T68_STOP",{"reason":"metadata triple support too small","trained":False});return
    words={w:i for i,(w,_) in enumerate(train)}
    assert len(words)==len(train)
    tl=np.array([words[w] for w,_ in train]);vl=np.array([words[w] for w,_ in val])
    fb=acquire(train,"fit")
    if sum(all(int(a[2].sum())>=8 for a in fb[i:i+6]) for i in range(0,len(fb),6))<8:
        emit("T68_STOP",{"reason":"insufficient observed FIT triples","trained":False});return
    models={}
    for seed in SEEDS:
        for arm in ARMS:
            torch.manual_seed(seed);net=Reader(fb[0][0].shape[-1],len(words),arm)
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.004)
            rng=np.random.default_rng(seed);flip=np.random.default_rng(seed+9).choice([-1.,1.],(len(tl),3))
            for epoch in range(EPOCHS):
                net.train();losses=[];seen=0
                for ix in np.array_split(rng.permutation(len(tl)),math.ceil(len(tl)/2)):
                    g,ok=batch(net,fb,ix,tl,flip[ix] if arm=="shuffled" else None)
                    if not ok.any():continue
                    loss=F.softplus(.15-g[ok]).mean()
                    full=ok.all(1)
                    if full.any():loss=loss+.5*F.softplus(.15-g[full].amin(1)).mean()
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step();losses.append(float(loss.detach()));seen+=int(ok.sum())
                if not losses:
                    emit("T68_UNTRAINED_ARM",{"seed":seed,"arm":arm,"reason":"no admitted pairs"});break
                emit("T68_EPOCH",{"seed":seed,"arm":arm,"epoch":epoch+1,"admitted_pairs":seen,"loss":float(np.mean(losses))})
            else:
                models[(seed,arm)]=net
                emit("T68_FROZEN",{"seed":seed,"arm":arm,"weights_sha256":digest_state(net)})
    emit("T68_ALL_FROZEN",{"models":len(models),"val_geometry_opened":False})
    vb=acquire(val,"internal_val")
    for kind in ("original","static","reverse","shuffle","zero","empty"):
        bank=intervene(vb,kind) if kind not in ("original","empty") else vb
        for (seed,arm),net in models.items():
            report=evaluate(net,bank,vl) if kind!="empty" else {"triples":len(vl),"admitted":0,"strict":0,"pair_admitted":0,"pair_correct":0,"admitted_flags":[False]*len(vl),"strict_flags":[False]*len(vl)}
            emit("T68_RESULT",{"seed":seed,"arm":arm,"condition":kind,**report})
    emit("T68_COMPLETE",{"promotion":False,"official_test_opened":False,"historical_eval_geometry_opened":False,"translation_claim":False})
if __name__=="__main__":
    if "--smoke" in sys.argv:smoke()
    else:main()
