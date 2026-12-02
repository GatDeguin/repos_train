"""T30: first direct LSA-T weak semantic alignment in the approved GloSL lineage.
Only research on the public pinned dataset. No video, poses, original captions, or
per-person identifiers are exported. TRAIN supplies fit/calibration; DEV is
downloaded after all checkpoints freeze; TEST geometry and text are never used
for model selection. Prior historical panels are retired as independent tests.
"""
import collections, concurrent.futures as cf, hashlib, json, math, os, pathlib, random, re, time, unicodedata
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
import train_data as data
import lsat_pose_bridge as bridge

P=pathlib.Path("audit_t30");P.mkdir(exist_ok=True)
REV="2d50746aac2d6640a5d955e26264424b93401a28"
ANNOT_SHA="4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
SEED=301202; T=48
FACE=[1,4,10,13,14,17,33,133,159,145,263,362,386,374,61,291,70,63,105,66,107,336,296,334,293,300,78,308,152]
K=75+len(FACE)
LIMITS={"fit":480,"cal":96,"dev":120}
MODES=("dynamic","static","bag","nuisance")
EPOCHS=24
EPS=1e-6
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(name,obj):(P/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
def toks(s):
    s=unicodedata.normalize("NFC",s.casefold())
    return tuple(t for t in re.findall(r"[^\W_]+",s,flags=re.UNICODE) if len(t)>1 or t.isdigit())
def tkey(s):return sha(" ".join(toks(s)).encode("utf-8"))
def eligible(r):
    try:
        a,b=float(r["start"]),float(r["end"]);n=int(r["n_frames"]);fps=float(r["fps"]);d=n/fps
        tok=toks(r["text"])
        if not (np.isfinite([a,b,d,fps]).all() and b>a and 1.3<=d<=20 and 2<=len(tok)<=45 and r["video_ref"]):return None
        return {**r,"a":a,"b":b,"duration":d,"tokens":tok,"words":set(tok),"text_hash":tkey(r["text"])}
    except (ValueError,TypeError,KeyError,ZeroDivisionError):return None
def gap(x,y):return max(x["a"],y["a"])-min(x["b"],y["b"])
def pair_select(rows,limit,seed,used_text):
    """Use only pre-model metadata. Nonoverlap, matching duration and length, diverse recordings."""
    g=collections.defaultdict(list)
    for r in rows:
        if r["text_hash"] not in used_text:g[r["video_ref"]].append(r)
    rng=random.Random(seed);keys=sorted(g);rng.shuffle(keys)
    edges={}
    for ep in keys:
        ls=sorted(g[ep],key=lambda r:r["id"]);options=[]
        for i,a in enumerate(ls):
            local=[]
            for b in ls[i+1:]:
                if a["text_hash"]==b["text_hash"] or gap(a,b)<1.:continue
                dur=abs(a["duration"]-b["duration"])/max(a["duration"],b["duration"])
                ln=abs(len(a["tokens"])-len(b["tokens"]))/max(len(a["tokens"]),len(b["tokens"]))
                if dur>.20 or ln>.40:continue
                j=len(a["words"]&b["words"])/len(a["words"]|b["words"])
                if j>.45 or not (a["words"]-b["words"] and b["words"]-a["words"]):continue
                local.append((dur+ln*.35,j,a["id"],b["id"],dur,ln,a,b))
            # Bound metadata RAM; deterministic top 24 partners per anchor.
            options.extend(sorted(local,key=lambda q:q[:4])[:24])
        edges[ep]=collections.deque(sorted(options,key=lambda q:q[:4]))
    selected=[];occupied=collections.defaultdict(list);used=set();seen=set(used_text)
    while len(selected)<limit:
        added=0
        for ep in keys:
            while edges[ep]:
                _,j,_,__,dur,ln,a,b=edges[ep].popleft()
                if a["id"] in used or b["id"] in used or a["text_hash"] in seen or b["text_hash"] in seen:continue
                if any(gap(r,s)<1. for r in (a,b) for s in occupied[ep]):continue
                members=[a,b]
                if rng.random()<.5:members.reverse()
                selected.append({"episode":ep,"members":members,"duration_delta":dur,"length_delta":ln,"jaccard":j})
                occupied[ep].extend([a,b]);used.update([a["id"],b["id"]]);seen.update([a["text_hash"],b["text_hash"]]);added+=1
                break
            if len(selected)>=limit:break
        if not added:break
    return selected
def plan(p):
    return {k:v for k,v in p.items() if k!="members"}|{"members":[{"id":r["id"],"split":r["split"],"clock":[r["a"],r["b"]],"duration":r["duration"],"text_sha256":r["text_hash"],"tokens":len(r["tokens"])} for r in p["members"]]}
def normalization(d):
    wh=d["source_dimensions"];m=d["mask"];x=d["xy"]*wh
    shoulder=np.linalg.norm(x[:,11]-x[:,12],axis=-1)
    ok=m[:,11]&m[:,12]&(shoulder>1e-5)&np.isfinite(shoulder)
    center=(x[:,11]+x[:,12])/2
    face=d["face_xy"][:,FACE]*wh;fm=d["face_mask"][:,FACE]
    x=np.concatenate([x,face],1);m=np.concatenate([m,fm],1)&ok[:,None]&np.isfinite(x).all(-1)
    y=(x-center[:,None])/np.maximum(shoulder[:,None,None],1e-5)
    return np.where(m[...,None],np.clip(y,-8,8),0).astype(np.float32),m
def fetch(r):
    info={"id":r["id"],"split":r["split"]}
    try:
        raw=data.get(r["pose_url"],40*1024*1024);data.check_data(r,"pose",raw);d=bridge.decode(raw)
        if len(d["xy"])!=int(r["n_frames"]) or abs(d["fps"]-float(r["fps"]))>.05:raise ValueError("pose vs annotation clock")
        x,m=normalization(d)
        ix=np.rint(np.linspace(0,len(x)-1,T)).astype(int);x,m=x[ix],m[ix]
        info.update(sha256=sha(raw),frames=len(d["xy"]),fps=d["fps"],bytes=len(raw),manual_support=float(m[:,33:75].mean()),face_support=float(m[:,75:].mean()))
        if info["manual_support"]<.20 or m[:,33:75].any(1).mean()<.55:raise ValueError("insufficient manual support")
        return (x,m),info
    except Exception as e:return None,{**info,"error":f"{type(e).__name__}: {e}"}
def acquire(ps,stage):
    result=[];receipts=[];begin=time.monotonic()
    # Bounded batches limit RAM and ensure partial acquisition evidence is recorded.
    for offset in range(0,len(ps),24):
        batch=ps[offset:offset+24];members=[r for p in batch for r in p["members"]]
        with cf.ThreadPoolExecutor(max_workers=12) as ex:rr=list(ex.map(fetch,members))
        for i,p in enumerate(batch):
            rec=plan(p);rec["files"]=[rr[2*i][1],rr[2*i+1][1]]
            if any(rr[2*i+j][0] is None for j in range(2)):
                rec["status"]="unavailable_or_low_support";receipts.append(rec);continue
            x=np.stack([rr[2*i+j][0][0] for j in range(2)]);m=np.stack([rr[2*i+j][0][1] for j in range(2)])
            common=m[0]&m[1]
            rec["common_manual_support"]=float(common[:,33:75].mean());rec["common_manual_frames"]=float(common[:,33:75].any(1).mean())
            if rec["common_manual_support"]<.18 or rec["common_manual_frames"]<.50:
                rec["status"]="insufficient_common_support";receipts.append(rec);continue
            if rec["files"][0]["sha256"]==rec["files"][1]["sha256"]:
                rec["status"]="duplicate_binary";receipts.append(rec);continue
            rec["status"]="admitted";receipts.append(rec)
            result.append({"x":x,"m":m,"d":np.array([r["duration"] for r in p["members"]],np.float32),"words":[r["words"] for r in p["members"]],"receipt":rec})
        dump(stage+"_acquisition.json",receipts)
        if (offset//24)%4==0 or offset+24>=len(ps):print("Acquisition",stage,len(receipts),"/",len(ps),"admitted",len(result),"seconds",round(time.monotonic()-begin),flush=True)
    return result,receipts
def vocab(rows):
    f=collections.Counter(w for p in rows for ws in p["words"] for w in ws);n=2*len(rows)
    words=sorted((w for w,c in f.items() if 4<=c<=.85*n),key=lambda w:(-f[w],w))[:1024]
    if len(words)<100:raise ValueError("insufficient recurrent train vocabulary")
    df=np.array([f[w] for w in words],np.float32);idf=np.log((n+1)/(df+1)).astype(np.float32)+1
    pw=np.clip(np.sqrt((n-df)/df),1,12).astype(np.float32)
    return words,idf,pw,df
def pack(rows,words,idf):
    index={w:i for i,w in enumerate(words)}
    x=torch.from_numpy(np.stack([r["x"] for r in rows]));m=torch.from_numpy(np.stack([r["m"] for r in rows]));d=torch.from_numpy(np.stack([r["d"] for r in rows]))
    y=torch.zeros(len(rows),2,len(words))
    for i,p in enumerate(rows):
        for j,ws in enumerate(p["words"]):
            idx=[index[w] for w in ws if w in index]
            if idx:y[i,j,idx]=1.
    ex=(y[:,0]!=y[:,1]);support=(y[:,0].bool()&ex).any(-1)&(y[:,1].bool()&ex).any(-1)
    z=F.normalize(y*torch.from_numpy(idf),dim=-1)
    return x,m,d,y,z,support
class Atlas(nn.Module):
    def __init__(self,v,mode):
        super().__init__();self.mode=mode
        self.inp=nn.Linear(12*K+1,80)
        self.layers=nn.ModuleList([nn.Conv1d(80,80,5,padding=2),nn.Conv1d(80,80,5,padding=4,dilation=2),nn.Conv1d(80,80,3,padding=4,dilation=4)])
        self.norms=nn.ModuleList([nn.GroupNorm(8,80) for _ in range(3)])
        self.head=nn.Sequential(nn.Linear(160,160),nn.LayerNorm(160),nn.GELU(),nn.Dropout(.10))
        self.embed=nn.Linear(160,v);self.word=nn.Linear(160,v);self.local_word=nn.Conv1d(80,v,1)
    def forward(self,x,m,d,shared=False):
        n=len(x)
        if shared and self.mode!="nuisance":
            c=m[:,0]&m[:,1];m=c[:,None].expand(-1,2,-1,-1)
        x=torch.where(m[...,None],x,torch.zeros_like(x))
        if self.mode=="static":
            avg=x.sum(2,keepdim=True)/m.sum(2,keepdim=True)[...,None].clamp_min(1);x=avg.expand_as(x)*m[...,None]
        if self.mode=="nuisance":x=torch.zeros_like(x)
        local=x.clone();lm=m.clone()
        for a,b in ((33,54),(54,75),(75,K)):
            local[:,:,:,a:b]=x[:,:,:,a:b]-x[:,:,:,a:a+1]
            lm[:,:,:,a:b]=m[:,:,:,a:b]&m[:,:,:,a:a+1]
        local=local*lm[...,None]
        dd=[];dm=[]
        for lag in (1,4):
            delta=torch.zeros_like(x);mask=torch.zeros_like(m)
            if self.mode not in ("bag","static"):
                mask[:,:,lag:]=m[:,:,lag:]&m[:,:,:-lag]
                delta[:,:,lag:]=(x[:,:,lag:]-x[:,:,:-lag])*mask[:,:,lag:,...,None]
            dd.append(delta);dm.append(mask)
        dur=torch.log(d.clamp_min(.1))[:,:,None,None].expand(n,2,T,1) if self.mode=="nuisance" else torch.zeros((n,2,T,1),dtype=x.dtype,device=x.device)
        f=torch.cat([x.flatten(3),local.flatten(3),dd[0].flatten(3),dd[1].flatten(3),m.float(),lm.float(),dm[0].float(),dm[1].float(),dur],-1)
        h=F.gelu(self.inp(f.reshape(-1,T,12*K+1))).transpose(1,2)
        for conv,norm in zip(self.layers,self.norms):
            if self.mode=="bag":r=F.conv1d(h,conv.weight.sum(-1,keepdim=True),conv.bias)
            else:r=conv(h)
            h=h+F.gelu(norm(r))
        g=self.head(torch.cat([h.mean(-1),h.amax(-1)],-1))
        v=F.normalize(self.embed(g),dim=-1).reshape(n,2,-1)
        local=self.local_word(h)
        # Generic MIL aggregation; no word/sign alignment is supplied.
        word=(self.word(g)+.25*(torch.logsumexp(local,dim=-1)-math.log(T))).reshape(n,2,-1)
        return v,word
def evaluate_matrix(s,word,y,support):
    a,b,c,d=s[:,0,0],s[:,0,1],s[:,1,0],s[:,1,1];joint=a+d-b-c
    strict=torch.stack([a-b,a-c,d-b,d-c],-1).amin(-1)>EPS
    strict&=support;assigned=(joint>EPS)&support;ties=(joint.abs()<=EPS)&support
    ea=y[:,0].bool()&~y[:,1].bool();eb=y[:,1].bool()&~y[:,0].bool();w=word[:,0]-word[:,1]
    ca=((w>EPS)&ea).sum(-1)/ea.sum(-1).clamp_min(1);cb=((w<-EPS)&eb).sum(-1)/eb.sum(-1).clamp_min(1)
    lexical=(ca+cb)/2;lexboth=(ca>.5)&(cb>.5)&support
    # Fixed unprompted top-five word predictions (not sentence generation).
    top=word.topk(min(5,word.shape[-1]),dim=-1).indices;hits=y.gather(-1,top).sum(-1)
    return {"strict":strict,"assigned":assigned,"ties":ties,"row_correct":((a>b+EPS).int()+(d>c+EPS).int())*support,
            "margin":joint,"lexical_accuracy":lexical*support,"lexical_both":lexboth,"top5_hits":hits}
@torch.inference_mode()
def infer(net,ds,shared=True,transform="original",seed=301299):
    x,m,d,y,z,sup=ds
    if transform=="zero":x=torch.zeros_like(x)
    elif transform=="static":
        cm=m[:,0]&m[:,1] if shared else None;v=cm[:,None].expand_as(m) if shared else m
        avg=(x*v[...,None]).sum(2,keepdim=True)/v.sum(2,keepdim=True)[...,None].clamp_min(1)
        x=avg.expand_as(x)*v[...,None]
    elif transform=="shuffle":
        # Permute geometry only within identical common masks. Keep masks and duration unchanged.
        x=x.clone();rng=np.random.default_rng(seed)
        for i in range(len(x)):
            cm=(m[i,0]&m[i,1]).numpy() if shared else None
            if shared:
                g=collections.defaultdict(list)
                for t in range(T):g[cm[t].tobytes()].append(t)
                for ix in g.values():x[i,:,ix]=x[i,:,rng.permutation(ix).tolist()].clone()
            else:
                for j in range(2):
                    g=collections.defaultdict(list)
                    for t in range(T):g[m[i,j,t].numpy().tobytes()].append(t)
                    for ix in g.values():x[i,j,ix]=x[i,j,rng.permutation(ix).tolist()].clone()
    elif transform=="reverse":x=x.flip(2);m=m.flip(2)
    vv=[];ww=[]
    net.eval()
    for a,b,c in zip(x.split(24),m.split(24),d.split(24)):
        v,w=net(a,b,c,shared);vv.append(v);ww.append(w)
    emb=torch.cat(vv);word=torch.cat(ww);s=emb@z.transpose(1,2)
    return s,word,evaluate_matrix(s,word,y,sup)
def totals(me,support):
    n=len(support);p=int(support.sum())
    return {"pairs":n,"lexical_support_pairs":p,"strict":int(me["strict"].sum()),"assigned":int(me["assigned"].sum()),"ties":int(me["ties"].sum()),"row_correct":int(me["row_correct"].sum()),"lexical_pair_mean":float(me["lexical_accuracy"].sum()/max(1,p)),"lexical_both":int(me["lexical_both"].sum()),"top5_hits_per_clip":float(me["top5_hits"].mean()),"mean_joint_margin":float(me["margin"].mean())}
def fit(tr,cal,mode,pw):
    torch.manual_seed(SEED);net=Atlas(tr[3].shape[-1],mode);opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.004)
    x,m,d,y,z,sup=tr;ids0=torch.where(sup)[0];history=[];best=None
    assert len(ids0)>=100
    pos=torch.from_numpy(pw)
    for ep in range(EPOCHS):
        net.train()
        for bi,ii in enumerate(ids0[torch.randperm(len(ids0))].split(24)):
            v,w=net(x[ii],m[ii],d[ii],shared=(ep+bi)%2==0);t=z[ii];yy=y[ii]
            S=v@t.transpose(1,2);a,b,c,d0=S[:,0,0],S[:,0,1],S[:,1,0],S[:,1,1]
            margins=torch.stack([a-b,a-c,d0-b,d0-c],-1)
            loc=F.softplus((.025-margins)/.08).mean()
            logits=v.reshape(-1,v.shape[-1])@t.reshape(-1,t.shape[-1]).T/.10
            ix=torch.arange(len(logits));cross=(F.cross_entropy(logits,ix)+F.cross_entropy(logits.T,ix))/2
            bce=F.binary_cross_entropy_with_logits(w,yy,pos_weight=pos)
            diff=yy[:,0]-yy[:,1];mask=diff!=0
            lex=(F.softplus(-diff*(w[:,0]-w[:,1]))*mask).sum()/mask.sum().clamp_min(1)
            loss=.60*loc+.30*cross+.55*bce+.30*lex
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        _,__,me=infer(net,cal,True);s=totals(me,cal[-1]);history.append(s)
        key=(s["strict"],s["assigned"],s["lexical_both"],s["lexical_pair_mean"])
        if best is None or key>best[0]:best=(key,{k:v.detach().clone() for k,v in net.state_dict().items()},ep+1)
        if (ep+1)%6==0:print("Training",mode,ep+1,s["strict"],s["assigned"],round(s["lexical_pair_mean"],4),flush=True)
    net.load_state_dict(best[1]);return net.eval(),history,best[2]
def report(models,ds,rows,stage,requested,words):
    x,m,d,y,z,sup=ds;outputs={}
    for k,net in models.items():
        outputs[k]=infer(net,ds,True)
        if k in ("dynamic","bag"):outputs[k+"_single"]=infer(net,ds,False)
    for tr in ("zero","static","shuffle","reverse"):outputs["dynamic_"+tr]=infer(models["dynamic"],ds,True,tr)
    # Blank score has identical shared geometry and masks; no duration in full network.
    assert torch.allclose(outputs["dynamic_zero"][0][:,0],outputs["dynamic_zero"][0][:,1],atol=EPS,rtol=0)
    raw=outputs["dynamic"][0]
    checks=0
    with torch.inference_mode():
        xx=x[:8].clone();mm=m[:8];xx[~mm]=999.
        va,wa=models["dynamic"](x[:8],mm,d[:8],True);vb,wb=models["dynamic"](xx,mm,d[:8],True)
        assert torch.equal(va,vb) and torch.equal(wa,wb);checks+=1
        # Mask intersection is not available in ordinary inference; own-mask variant is reported separately.
        # Bag comparator is order invariant (up to floating point roundoff).
        idx=torch.arange(T-1,-1,-1);a,b=models["bag"](x[:8],mm,d[:8],True);c,e=models["bag"](x[:8,:,idx],mm[:,:,idx],d[:8],True)
        assert torch.allclose(a,c,atol=2e-6,rtol=1e-5) and torch.allclose(b,e,atol=2e-6,rtol=1e-5);checks+=1
    records=[]
    for i,r in enumerate(rows):
        metrics={}
        for k,(s,w,me) in outputs.items():
            metrics[k]={"matrix":s[i].tolist(),"strict":bool(me["strict"][i]),"assigned":bool(me["assigned"][i]),"ties":bool(me["ties"][i]),"rows_correct":int(me["row_correct"][i]),"lexical_accuracy":float(me["lexical_accuracy"][i]),"lexical_both":bool(me["lexical_both"][i]),"top5_hits":me["top5_hits"][i].tolist()}
        # Only integer vocabulary indices in artifact, not subtitle sentences or source text.
        records.append({"receipt":r["receipt"],"lexical_support":bool(sup[i]),"reference_word_indices":[torch.where(y[i,j].bool())[0].tolist() for j in range(2)],"dynamic_unprompted_top5":outputs["dynamic_single"][1][i].topk(5,dim=-1).indices.tolist(),"metrics":metrics})
    totals0={k:totals(v[2],sup) for k,v in outputs.items()}
    dynamic=outputs["dynamic"][2]["strict"]
    union_nv=outputs["nuisance"][2]["strict"]|outputs["dynamic_zero"][2]["strict"]
    union_vis=outputs["bag"][2]["strict"]|outputs["static"][2]["strict"]|outputs["dynamic_static"][2]["strict"]|outputs["dynamic_shuffle"][2]["strict"]
    obj={"stage":stage,"requested_pairs":requested,"admitted_pairs":len(rows),"episodes":len({r["receipt"]["episode"] for r in rows}),"metrics":totals0,"strict_dynamic_only_vs_nonvisual":int((dynamic&~union_nv).sum()),"strict_dynamic_only_vs_controls":int((dynamic&~union_nv&~union_vis).sum()),"checks":checks,"rows":records}
    dump(stage+"_report.json",obj)
    print("T30_RESULTS",stage,json.dumps({k:v for k,v in obj.items() if k!="rows"}),flush=True)
    return obj

def main():
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    assert data.SOURCE["lsat"]["revision"]==REV
    raw=data.get(data.SOURCE["lsat"]["annotations"],24*1024*1024)
    assert sha(raw)==ANNOT_SHA
    rows=data.read_t(raw)
    eps={s:{r["video_ref"] for r in rows if r["split"]==s} for s in data.SPLITS}
    assert all(not(eps[s]&eps[t]) for i,s in enumerate(data.SPLITS) for t in data.SPLITS[i+1:])
    assert not any("" in v for v in eps.values())
    # TEST annotations are read only for integrity and split verification; no TEST
    # text, geometry, metrics or candidate selection is used.
    eligible_rows=[q for r in rows if r["split"] in ("train","dev") and (q:=eligible(r)) is not None]
    group=collections.Counter(r["video_ref"] for r in eligible_rows if r["split"]=="train")
    keys=sorted(k for k,n in group.items() if n>=30);random.Random(SEED).shuffle(keys);cal_ep=set()
    for k in keys:
        cal_ep.add(k)
        if len(cal_ep)>=6 and sum(group[e] for e in cal_ep)>=440:break
    assert len(cal_ep)>=5
    pools={"fit":[r for r in eligible_rows if r["split"]=="train" and r["video_ref"] not in cal_ep],"cal":[r for r in eligible_rows if r["split"]=="train" and r["video_ref"] in cal_ep],"dev":[r for r in eligible_rows if r["split"]=="dev"]}
    plans={};seen=set()
    for i,(sp,n) in enumerate(LIMITS.items()):
        plans[sp]=pair_select(pools[sp],n,SEED+i+1,seen)
        seen.update(r["text_hash"] for p in plans[sp] for r in p["members"])
        print("Planned",sp,len(plans[sp]),"episodes",len({p["episode"] for p in plans[sp]}),flush=True)
    protocol={"revision":REV,"annotation_sha256":ANNOT_SHA,"seed":SEED,"limits":LIMITS,"actual_planned":{k:len(v) for k,v in plans.items()},"source_episode_counts":{k:len(v) for k,v in eps.items()},"calibration_episodes":sorted(cal_ep),"frames":T,"points":K,"face_indices":FACE,"pair_contract":"same recording; duration <=20% difference; token length <=40%; token Jaccard <=.45; >=1s gap between any selected intervals of that episode; no duplicate normalized captions across plans","mode_contract":{"dynamic":"ordered coordinates and local relations, lags 1 and 4, body/hands/face, shared or own masks","bag":"same frame network/pooling; no time differences, no temporal convolution","static":"time averaged pose, time-varying masks","nuisance":"duration and own masks; no geometry"},"scope":"New GloSL lineage explicitly authorized by user; noncommercial research; no redistribution of original media or poses; historical evaluations are not independent; weak subtitle supervision, not certified sign labels. One person slot does not certify one physical signer.","plans":{k:[plan(p) for p in v] for k,v in plans.items()}}
    dump("protocol.json",protocol)
    assert len(plans["fit"])>=250 and len(plans["cal"])>=45 and len(plans["dev"])>=60
    tr,ar=acquire(plans["fit"],"fit");ca,ac=acquire(plans["cal"],"cal")
    assert len(tr)>=int(.65*len(plans["fit"])) and len(ca)>=int(.65*len(plans["cal"]))
    seen_binary=set()
    for r in tr+ca:
        for f in r["receipt"]["files"]:
            assert f["sha256"] not in seen_binary;seen_binary.add(f["sha256"])
    words,idf,pw,df=vocab(tr);dump("vocab.json",{"words":words,"df":df.tolist(),"idf":idf.tolist(),"source":"fit captions only"})
    tb=pack(tr,words,idf);cb=pack(ca,words,idf)
    print("Vocabulary",len(words),"fit supported",int(tb[-1].sum()),"cal supported",int(cb[-1].sum()),flush=True)
    models={};history={}
    for name in MODES:
        net,trace,epoch=fit(tb,cb,name,pw);models[name]=net;history[name]={"selected_epoch":epoch,"history":trace}
        save_file(net.state_dict(),str(P/(name+".safetensors")))
        print("Frozen",name,epoch,json.dumps(trace[epoch-1]),flush=True)
    frozen={"protocol_sha256":sha((P/"protocol.json").read_bytes()),"vocabulary_sha256":sha((P/"vocab.json").read_bytes()),"weights":{k:sha((P/(k+".safetensors")).read_bytes()) for k in models},"history":history,"selection":"training-internal CAL only; strict, joint assignment, lexical_both, lexical mean; no DEV fit"}
    dump("frozen.json",frozen)
    report(models,cb,ca,"cal",len(plans["cal"]),words)
    dv,ad=acquire(plans["dev"],"dev")
    assert len(dv)>=int(.65*len(plans["dev"]))
    for r in dv:
        for f in r["receipt"]["files"]:
            assert f["sha256"] not in seen_binary;seen_binary.add(f["sha256"])
    db=pack(dv,words,idf);report(models,db,dv,"dev",len(plans["dev"]),words)
    assert all(sha((P/(k+".safetensors")).read_bytes())==v for k,v in frozen["weights"].items())
    print("Completed direct LSA-T experiment; TEST never acquired",flush=True)
if __name__=="__main__":main()
