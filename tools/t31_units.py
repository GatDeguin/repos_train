"""T31: scale LSA-T directly, train weakly supervised recurring visual units.
No TEST scoring/fitting/download. Noncommercial research; no original poses or
caption sentences exported. Historic and T30 DEV are development, not a blind
external linguistic benchmark. Codebook slots are learned, not sign labels.
"""
import collections, concurrent.futures as cf, hashlib, json, math, os, pathlib, random, time
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
import t30_lsat_semantic as old
import train_data as data

P=pathlib.Path("audit_t31");P.mkdir(exist_ok=True)
REV=old.REV; T=old.T; K=old.K; D=80; C=96
SEED=311202; EPOCHS=18; BATCH=64; EPS=old.EPS
MODES=("units","bag","static","nuisance")
PLAN_SHA={"fit":"c1cc30ca445357ea246dc8cb96604a4292f81dc098259501ad28e57a433a8727","cal":"512bf1a0d175670d0ef1d99737ba22f3434b94d21fef0044cae413a3fd7ffbd8","dev":"31e2b376f1e21e5f4f5acf5feb68d4fbe380860fc1e8be4452decae56b7b8e45"}
def dump(name,obj): (P/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
def digest(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
def original_plans(rows):
    group=collections.Counter(r["video_ref"] for r in rows if r["split"]=="train")
    keys=sorted(k for k,n in group.items() if n>=30);random.Random(old.SEED).shuffle(keys);cal_ep=set()
    for k in keys:
        cal_ep.add(k)
        if len(cal_ep)>=6 and sum(group[e] for e in cal_ep)>=440:break
    pools={"fit":[r for r in rows if r["split"]=="train" and r["video_ref"] not in cal_ep],
           "cal":[r for r in rows if r["split"]=="train" and r["video_ref"] in cal_ep],
           "dev":[r for r in rows if r["split"]=="dev"]}
    plans={};seen=set()
    for i,(sp,n) in enumerate(old.LIMITS.items()):
        plans[sp]=old.pair_select(pools[sp],n,old.SEED+i+1,seen)
        seen.update(r["text_hash"] for p in plans[sp] for r in p["members"])
        assert digest(canon([old.plan(p) for p in plans[sp]]))==PLAN_SHA[sp],sp
    return pools,plans,cal_ep

def hard_panel(pool,olddev):
    """Real same-episode captions differing by one replacement, never invented text.
    No inference of sign boundaries or facts. Exclude exact duplicates, overlap
    with fixed DEV replay and pairs lacking distinct target tokens.
    """
    occupied=collections.defaultdict(list)
    for p in olddev:occupied[p["episode"]].extend(p["members"])
    g=collections.defaultdict(list)
    for r in pool:
        if 3<=len(r["tokens"])<=32 and not any(old.gap(r,s)<1 for s in occupied[r["video_ref"]]):
            g[r["video_ref"]].append(r)
    cand=[]
    for ep,rs in g.items():
        ix=collections.defaultdict(list)
        for r in sorted(rs,key=lambda x:x["id"]):
            t=r["tokens"]
            for i in range(len(t)):ix[(i,t[:i]+t[i+1:])].append(r)
        for (i,_),ls in ix.items():
            for j,a in enumerate(ls):
                for b in ls[j+1:]:
                    wa,wb=a["tokens"][i],b["tokens"][i]
                    if wa==wb or wa in b["words"] or wb in a["words"]:continue
                    if old.gap(a,b)<1:continue
                    dur=abs(a["duration"]-b["duration"])/max(a["duration"],b["duration"])
                    if dur>.25:continue
                    cand.append((dur,a["id"],b["id"],a,b,wa,wb))
    result=[];used=set()
    for dur,_,__,a,b,wa,wb in sorted(cand,key=lambda z:z[:3]):
        if a["id"] in used or b["id"] in used:continue
        ep=a["video_ref"]
        if any(old.gap(r,s)<1. for r in (a,b) for s in occupied[ep]):continue
        used.update((a["id"],b["id"]));occupied[ep].extend((a,b))
        result.append({"episode":ep,"members":[a,b],"duration_delta":dur,"length_delta":0.,
                       "jaccard":len(a["words"]&b["words"])/len(a["words"]|b["words"]),
                       "replacement":[wa,wb]})
    return result

def fit_fetch(rows):
    """All eligible clips in the non-calibration TRAIN episodes. No cap/sampling."""
    X=[];M=[];DUR=[];good=[];receipts=[];seen=set();begin=time.monotonic()
    for start in range(0,len(rows),64):
        rr=rows[start:start+64]
        with cf.ThreadPoolExecutor(max_workers=16) as ex:ret=list(ex.map(old.fetch,rr))
        for r,(v,info) in zip(rr,ret):
            rec={**info,"episode":r["video_ref"],"text_sha256":r["text_hash"],"duration":r["duration"]}
            if v is None:rec["status"]="rejected"
            elif info["sha256"] in seen:rec["status"]="duplicate_binary"
            else:
                seen.add(info["sha256"]);rec["status"]="admitted"
                X.append(v[0]);M.append(v[1]);DUR.append(r["duration"]);good.append(r)
            receipts.append(rec)
        if start%512==0 or start+64>=len(rows):
            dump("fit_acquisition.json",receipts)
            print("FIT_ACQ",len(receipts),len(good),"/",len(rows),"seconds",round(time.monotonic()-begin),flush=True)
    return torch.from_numpy(np.stack(X)),torch.from_numpy(np.stack(M)),torch.tensor(DUR,dtype=torch.float32),good,seen,receipts
def words_for(rows):
    df=collections.Counter(w for r in rows for w in r["words"]);n=len(rows)
    words=sorted((w for w,c in df.items() if 5<=c<=.85*n),key=lambda w:(-df[w],w))[:1600]
    count=np.array([df[w] for w in words],np.float32)
    idf=np.log((n+1)/(count+1)).astype(np.float32)+1
    pw=np.clip(np.sqrt((n-count)/count),1,15).astype(np.float32)
    assert len(words)>=300
    return words,idf,pw,count
def targets(rows,vocab,idf):
    ix={w:j for j,w in enumerate(vocab)};y=torch.zeros(len(rows),len(vocab))
    for i,r in enumerate(rows):
        js=[ix[w] for w in r["words"] if w in ix]
        if js:y[i,js]=1
    z=F.normalize(y*torch.from_numpy(idf),dim=-1)
    return y,z

class UnitNet(nn.Module):
    def __init__(self,v,mode):
        super().__init__();self.mode=mode
        self.input=nn.Linear(12*K+1,D)
        self.conv=nn.ModuleList([nn.Conv1d(D,D,5,padding=2),nn.Conv1d(D,D,5,padding=4,dilation=2)])
        self.norm=nn.ModuleList([nn.GroupNorm(8,D) for _ in range(2)])
        self.codes=nn.Parameter(torch.randn(C,D)*.12)
        self.compose=nn.Conv1d(D,D,3,padding=1)
        self.queries=nn.Parameter(torch.randn(4,D)*.12)
        self.head=nn.Sequential(nn.Linear(6*D+C,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.15))
        self.text=nn.Linear(192,v);self.word=nn.Linear(192,v);self.local=nn.Conv1d(D,v,1)
    def forward(self,x,m,d):
        # independent clip encoder; no query/options or partner geometry in network.
        mode=self.mode
        x=torch.where(m[...,None],x,torch.zeros_like(x))
        if mode=="static":
            mu=x.sum(1,keepdim=True)/m.sum(1,keepdim=True)[...,None].clamp_min(1)
            x=mu.expand_as(x)*m[...,None]
        if mode=="nuisance":x=torch.zeros_like(x)
        l=x.clone();lm=m.clone()
        for a,b in ((33,54),(54,75),(75,K)):
            l[:,:,a:b]=x[:,:,a:b]-x[:,:,a:a+1];lm[:,:,a:b]=m[:,:,a:b]&m[:,:,a:a+1]
        l=l*lm[...,None]
        ds=[];ms=[]
        for lag in (1,4):
            q=torch.zeros_like(x);u=torch.zeros_like(m)
            if mode in ("units","nuisance"):
                u[:,lag:]=m[:,lag:]&m[:,:-lag];q[:,lag:]=(x[:,lag:]-x[:,:-lag])*u[:,lag:,...,None]
            ds.append(q);ms.append(u)
        dur=torch.log(d.clamp_min(.1))[:,None,None].expand(-1,T,1) if mode=="nuisance" else torch.zeros((len(x),T,1),dtype=x.dtype,device=x.device)
        f=torch.cat([x.flatten(2),l.flatten(2),ds[0].flatten(2),ds[1].flatten(2),m.float(),lm.float(),ms[0].float(),ms[1].float(),dur],-1)
        h=F.gelu(self.input(f)).transpose(1,2)
        invariant=mode in ("bag","static")
        for conv,norm in zip(self.conv,self.norm):
            r=F.conv1d(h,conv.weight.sum(-1,keepdim=True),conv.bias) if invariant else conv(h)
            h=h+F.gelu(norm(r))
        z=h.transpose(1,2);book=F.normalize(self.codes,dim=-1)
        q=(F.normalize(z,dim=-1)@book.T/.14).softmax(-1)
        u=(q@book).transpose(1,2)
        u=F.conv1d(u,self.compose.weight.sum(-1,keepdim=True),self.compose.bias) if invariant else self.compose(u)
        h=h+F.gelu(u)
        att=(F.normalize(h.transpose(1,2),dim=-1)@F.normalize(self.queries,dim=-1).T/.15).softmax(1)
        slots=(att.transpose(1,2)@h.transpose(1,2)).flatten(1)
        g=self.head(torch.cat([h.mean(-1),h.amax(-1),slots,q.mean(1)],-1))
        emb=F.normalize(self.text(g),dim=-1)
        pred=self.word(g)+.35*(torch.logsumexp(self.local(h),dim=-1)-math.log(T))
        return emb,pred,q
def reg(q):
    p=q.mean((0,1)).clamp_min(1e-8)
    return (q.clamp_min(1e-8)*(-q.clamp_min(1e-8).log())).sum(-1).mean()+.8*(p*p.log()).sum()
def pair_net(net,x,m,d,shared=True,transform="original",seed=3112):
    if shared and net.mode!="nuisance":
        mm=m[:,0]&m[:,1];m=mm[:,None].expand_as(m)
    if transform=="zero":x=torch.zeros_like(x)
    elif transform=="static":
        mu=(x*m[...,None]).sum(2,keepdim=True)/m.sum(2,keepdim=True)[...,None].clamp_min(1);x=mu.expand_as(x)*m[...,None]
    elif transform=="reverse":x=x.flip(2);m=m.flip(2)
    elif transform=="shuffle":
        x=x.clone();rng=np.random.default_rng(seed)
        for i in range(len(x)):
            for j in range(2):
                groups=collections.defaultdict(list)
                for t in range(T):groups[m[i,j,t].numpy().tobytes()].append(t)
                for ids in groups.values():x[i,j,ids]=x[i,j,rng.permutation(ids).tolist()].clone()
    z,w,q=net(x.reshape(-1,T,K,2),m.reshape(-1,T,K),d.reshape(-1))
    return z.reshape(len(x),2,-1),w.reshape(len(x),2,-1),q
@torch.inference_mode()
def infer(net,ds,shared=True,transform="original"):
    net.eval();x,m,d,y,z,sup=ds;vv=[];ww=[]
    for a,b,c in zip(x.split(24),m.split(24),d.split(24)):
        v,w,q=pair_net(net,a,b,c,shared,transform);vv.append(v);ww.append(w)
    w=torch.cat(ww);s=torch.cat(vv)@z.transpose(1,2)
    return s,w,old.evaluate_matrix(s,w,y,sup)
def fit(train,pairs,cal,mode,pw):
    torch.manual_seed(SEED);net=UnitNet(train[3].shape[-1],mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.004)
    x,m,d,y,z=train;px,pm,pd,py,pz,ps=pairs
    ids0=torch.where(y.any(-1))[0];pids=torch.where(ps)[0];history=[];best=None
    pos=torch.from_numpy(pw);assert len(pids)>=100
    for ep in range(EPOCHS):
        net.train();pperm=pids[torch.randperm(len(pids))]
        for bi,ids in enumerate(ids0[torch.randperm(len(ids0))].split(BATCH)):
            emb,w,q=net(x[ids],m[ids],d[ids]);tar=z[ids];yy=y[ids]
            logits=emb@tar.T/.10
            # Multi-positive caption similarity accounts for duplicate/near-identical texts in TRAIN.
            same=(tar@tar.T)>=.90;ii=torch.arange(len(ids));same[ii,ii]=True
            def mp(l,p):return (torch.logsumexp(l,dim=-1)-torch.logsumexp(l.masked_fill(~p,-1e9),dim=-1)).mean()
            cross=(mp(logits,same)+mp(logits.T,same.T))/2
            bce=F.binary_cross_entropy_with_logits(w,yy,pos_weight=pos)
            loss=.35*cross+.75*bce+.05*(1-(emb*tar).sum(-1)).mean()+.025*reg(q)
            # Matched TRAIN contrasts with shared masks, not required by clip inference.
            jj=pperm[(torch.arange(16)+16*bi)%len(pperm)]
            ve,we,qe=pair_net(net,px[jj],pm[jj],pd[jj],shared=(bi+ep)%2==0)
            S=ve@pz[jj].transpose(1,2);a,b,c,d0=S[:,0,0],S[:,0,1],S[:,1,0],S[:,1,1]
            margins=torch.stack([a-b,a-c,d0-b,d0-c],-1)
            diff=py[jj,0]-py[jj,1];mask=diff!=0
            contrast=(F.softplus(-diff*(we[:,0]-we[:,1]))*mask).sum()/mask.sum().clamp_min(1)
            loss=loss+.35*F.softplus((.025-margins)/.08).mean()+.2*contrast
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        _,__,me=infer(net,cal,True);s=old.totals(me,cal[-1]);history.append(s)
        key=(s["strict"],s["assigned"],s["lexical_both"],s["top5_hits_per_clip"])
        if best is None or key>best[0]:best=(key,{k:v.detach().clone() for k,v in net.state_dict().items()},ep+1)
        if (ep+1)%3==0:print("FIT",mode,ep+1,s["strict"],s["assigned"],s["top5_hits_per_clip"],flush=True)
    net.load_state_dict(best[1]);return net.eval(),history,best[2]

def fit_pairs(plans,x,m,d,rs,vocab,idf):
    idx={r["id"]:i for i,r in enumerate(rs)};out=[]
    for p in plans:
        ids=[idx.get(r["id"]) for r in p["members"]]
        if None in ids:continue
        a,b=ids;cm=m[a]&m[b]
        if cm[:,33:75].float().mean()<.18 or cm[:,33:75].any(-1).float().mean()<.5:continue
        out.append({"x":x[ids].numpy(),"m":m[ids].numpy(),"d":d[ids].numpy(),"words":[rs[i]["words"] for i in ids]})
    return old.pack(out,vocab,idf),len(out)

def eval_report(models,rows,ds,stage,requested,prior,fittext):
    x,m,d,y,z,sup=ds;outs={}
    for k,net in models.items():
        outs[k]=infer(net,ds,True)
        if k in ("units","bag","static"):outs[k+"_single"]=infer(net,ds,False)
    for k in ("zero","static","shuffle","reverse"):outs["units_"+k]=infer(models["units"],ds,True,k)
    p=prior[None,None].expand_as(y);emb=F.normalize(p,dim=-1);score=emb@z.transpose(1,2)
    outs["frequency"]=(score,p,old.evaluate_matrix(score,p,y,sup))
    checks=0
    with torch.inference_mode():
        xx=x[:8].clone();mm=m[:8];xx[~mm]=999.
        a,b,_=pair_net(models["units"],x[:8],mm,d[:8],True);c,e,_=pair_net(models["units"],xx,mm,d[:8],True)
        assert torch.equal(a,c) and torch.equal(b,e);checks+=1
        a,b,_=pair_net(models["bag"],x[:8],mm,d[:8],True);c,e,_=pair_net(models["bag"],x[:8].flip(2),mm.flip(2),d[:8],True)
        assert torch.allclose(a,c,atol=3e-6,rtol=1e-5) and torch.allclose(b,e,atol=3e-6,rtol=1e-5);checks+=1
        assert torch.allclose(outs["units_zero"][0][:,0],outs["units_zero"][0][:,1],atol=EPS,rtol=0);checks+=1
    records=[]
    for i,r in enumerate(rows):
        rec=r["receipt"];metric={}
        for name,(s,w,me) in outs.items():
            metric[name]={"matrix":s[i].tolist(),"strict":bool(me["strict"][i]),"assigned":bool(me["assigned"][i]),"ties":bool(me["ties"][i]),"row_correct":int(me["row_correct"][i]),
                          "lexical_accuracy":float(me["lexical_accuracy"][i]),"lexical_both":bool(me["lexical_both"][i]),"top5_hits":me["top5_hits"][i].tolist(),
                          "top5":w[i].topk(5,dim=-1).indices.tolist()}
        records.append({"receipt":rec,"lexical_support":bool(sup[i]),"seen_fit_text":[a["text_sha256"] in fittext for a in rec["members"]],
                        "reference_indices":[torch.where(y[i,j].bool())[0].tolist() for j in range(2)],"metrics":metric})
    o={"stage":stage,"requested_pairs":requested,"admitted_pairs":len(rows),"episodes":len({r["receipt"]["episode"] for r in rows}),"checks":checks,
       "metrics":{k:old.totals(v[2],sup) for k,v in outs.items()},"rows":records}
    dump(stage+"_report.json",o);print("T31_RESULTS",stage,json.dumps({k:v for k,v in o.items() if k!="rows"}),flush=True)

@torch.inference_mode()
def usage(net,x,m,d,rs):
    counts=np.zeros(C,np.int64);per_ep=collections.defaultdict(lambda:np.zeros(C,np.int64));avg=np.zeros(C,np.float64);n=0;changes=0;trans=0
    net.eval()
    for i in range(0,len(x),64):
        _,__,q=net(x[i:i+64],m[i:i+64],d[i:i+64]);q=q.numpy();ix=q.argmax(-1);avg+=q.sum((0,1));n+=ix.size
        for j,row in enumerate(ix):
            c=np.bincount(row,minlength=C);counts+=c;per_ep[rs[i+j]["video_ref"]]+=c
        changes+=int((ix[:,1:]!=ix[:,:-1]).sum());trans+=ix.shape[0]*(T-1)
    pp=counts/max(1,counts.sum());entropy=-sum(v*np.log(v) for v in pp if v)
    recurrence=np.stack(list(per_ep.values()));n_ep=(recurrence>=T).sum(0)
    return {"slots":C,"used_argmax":int((counts>0).sum()),"effective_slots":float(np.exp(entropy)),"slots_in_5_or_more_episodes_at_least_48_frames":int((n_ep>=5).sum()),"mean_change_rate":changes/max(1,trans),"argmax_counts":counts.tolist(),"soft_mass":(avg/n).tolist(),"episodes_per_slot_min48":n_ep.tolist(),"scope":"TRAIN recurrence/usage only; prototypes are not certified signs or semantic units"}
def main():
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    raw=data.get(data.SOURCE["lsat"]["annotations"],24*1024*1024);assert digest(raw)==old.ANNOT_SHA
    rows=data.read_t(raw);assert data.SOURCE["lsat"]["revision"]==REV
    ep={sp:{r["video_ref"] for r in rows if r["split"]==sp} for sp in data.SPLITS}
    assert all(not(ep[s]&ep[t]) for i,s in enumerate(data.SPLITS) for t in data.SPLITS[i+1:])
    elig=[v for r in rows if r["split"] in ("train","dev") and (v:=old.eligible(r)) is not None]
    pools,plans,cal_ep=original_plans(elig);hard=hard_panel(pools["dev"],plans["dev"])
    # Original T30 plans hash-verified. Full eligible FIT, sorted by ID for deterministic training.
    fitrows=sorted(pools["fit"],key=lambda r:r["id"]);assert len(fitrows)>4000
    protocol={"revision":REV,"annotation_sha256":old.ANNOT_SHA,"seed":SEED,"source_counts":dict(collections.Counter(r["split"] for r in rows)),
              "episode_counts":{k:len(v) for k,v in ep.items()},"calibration_episodes":sorted(cal_ep),"eligible_fit":len(fitrows),
              "eligible_cal":len(pools["cal"]),"fit_rule":"all eligible T30 TRAIN outside frozen six calibration episodes; no cap",
              "fit_plan_sha256":digest(canon([r["id"] for r in fitrows])),"T30_plan_hashes":PLAN_SHA,"dev_plans":[old.plan(p) for p in plans["dev"]],
              "cal_plans":[old.plan(p) for p in plans["cal"]],"hard_plans":[old.plan(p) for p in hard],
              "hard_panel_rule":"actual captions one token replacement, same episode, no overlap with T30 DEV, >=1s gap, duration difference <=25%; no fact certification",
              "architecture":{"frames":T,"points":K,"codes":C,"width":D,"epochs":EPOCHS,"modes":list(MODES)},
              "scope":"Approved GloSL research lineage, TEST not acquired or used for selection; no original media/poses/subtitle sentences exported. Historical exposure and weak captions limit generalization claims."}
    dump("protocol.json",protocol);print("T31_PLAN",json.dumps({k:v for k,v in protocol.items() if k not in ("dev_plans","cal_plans","hard_plans")}),"hard_pairs",len(hard),flush=True)
    x,m,d,good,seen,receipts=fit_fetch(fitrows);assert len(good)>=.65*len(fitrows)
    # T30 acquire writes receipts only; copy to this audit and retain no geometry artifacts.
    old.P=P
    ca,car=old.acquire(plans["cal"],"cal");assert len(ca)>=60
    for r in ca:
        for f in r["receipt"]["files"]:assert f["sha256"] not in seen;seen.add(f["sha256"])
    vocab,idf,pw,df=words_for(good)
    dump("vocab.json",{"words":vocab,"idf":idf.tolist(),"df":df.tolist(),"source":"all admitted FIT captions only"})
    y,z=targets(good,vocab,idf);prior=torch.log1p(torch.from_numpy(df))
    tb=(x,m,d,y,z);cb=old.pack(ca,vocab,idf);pb,npair=fit_pairs(plans["fit"],x,m,d,good,vocab,idf)
    print("ADMITTED",len(good),"fit pairs",npair,"cal",len(ca),"vocab",len(vocab),"supported train",int(y.any(-1).sum()),flush=True)
    models={};hist={}
    for mode in MODES:
        net,trace,epoch=fit(tb,pb,cb,mode,pw);models[mode]=net;hist[mode]={"selected_epoch":epoch,"history":trace}
        save_file(net.state_dict(),str(P/(mode+".safetensors")))
        print("FROZEN",mode,epoch,trace[epoch-1],flush=True)
    frozen={"protocol_sha256":digest((P/"protocol.json").read_bytes()),"vocabulary_sha256":digest((P/"vocab.json").read_bytes()),
            "weights":{k:digest((P/(k+".safetensors")).read_bytes()) for k in models},"histories":hist,
            "selection":"CAL TRAIN only, strict then assignment then lexical both then top5","fit_admitted":len(good),"fit_supported":int(y.any(-1).sum()),"fit_matched_pairs":npair}
    dump("frozen.json",frozen);dump("codebook_usage.json",usage(models["units"],x,m,d,good))
    fittext={r["text_hash"] for r in good}
    eval_report(models,ca,cb,"cal",len(plans["cal"]),prior,fittext)
    # No DEV visual bytes opened before freeze.
    dv,dr=old.acquire(plans["dev"],"dev");assert len(dv)>=100
    for r in dv:
        for f in r["receipt"]["files"]:assert f["sha256"] not in seen;seen.add(f["sha256"])
    eval_report(models,dv,old.pack(dv,vocab,idf),"dev",len(plans["dev"]),prior,fittext)
    if hard:
        hh,hr=old.acquire(hard,"hard")
        for r in hh:
            for f in r["receipt"]["files"]:assert f["sha256"] not in seen;seen.add(f["sha256"])
        if hh:eval_report(models,hh,old.pack(hh,vocab,idf),"hard",len(hard),prior,fittext)
    assert all(digest((P/(k+".safetensors")).read_bytes())==v for k,v in frozen["weights"].items())
    print("T31_COMPLETE",len(good),len(ca),len(dv),flush=True)
if __name__=="__main__":main()
