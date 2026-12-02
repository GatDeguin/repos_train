"""T32: hard visual bottleneck with balanced spherical clustering, then weak
lexical learning. Frozen T31 perceptual encoders; no bypass to raw features in
dictionary arms. No TEST geometry, no fitting/selection on DEV. Source subtitle
occurrence is weak supervision; not linguistic certification. No raw poses or
caption sentences exported.
"""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections,hashlib,json,math,pathlib,random,concurrent.futures as cf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import t31_units as b
from t31_units import old,data
P=pathlib.Path("audit_t32");P.mkdir(exist_ok=True);old.P=P
PRE=pathlib.Path("t31_frozen");SEED=321203;N=1024;T=b.T;K=b.K;D=b.D;C=b.C
ALPHAS=(1.,10.,100.,1000.);LAM=(0.,.5,2.)
MODES=("balanced_bag","balanced_order","ordinary_bag","original_bag","invariant_bag","raw","nuisance")
def dump(n,o):(P/n).write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding="utf-8")
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def plans_from(items,by):
    rr=[]
    for p in items:
        members=[by[r["id"]] for r in p["members"]]
        q={**p,"members":members};assert old.plan(q)==p
        rr.append(q)
    return rr
def acquire_fit(rs,expected):
    xs=[];ms=[];ds=[];good=[];receipt=[]
    for i in range(0,len(rs),64):
        rows=rs[i:i+64]
        with cf.ThreadPoolExecutor(max_workers=16) as ex:ret=list(ex.map(old.fetch,rows))
        for r,(v,f) in zip(rows,ret):
            if v is not None:
                assert f["sha256"]==expected[r["id"]]["sha256"]
                xs.append(v[0]);ms.append(v[1]);ds.append(r["duration"]);good.append(r)
            receipt.append({**f,"episode":r["video_ref"],"status":"admitted" if v is not None else "rejected"})
        if i%256==0 or i+64>=len(rs):print("T32 fit acquisition",len(receipt),len(good),flush=True)
    dump("fit_acquisition.json",receipt);assert len(good)>=900
    return (torch.from_numpy(np.stack(xs)),torch.from_numpy(np.stack(ms)),torch.tensor(ds,dtype=torch.float32)),good
@torch.inference_mode()
def hidden(net,x,m,d):
    mode=net.mode
    x=torch.where(m[...,None],x,torch.zeros_like(x))
    if mode=="static":
        mu=x.sum(1,keepdim=True)/m.sum(1,keepdim=True)[...,None].clamp_min(1);x=mu.expand_as(x)*m[...,None]
    if mode=="nuisance":x=torch.zeros_like(x)
    l=x.clone();lm=m.clone()
    for a,b0 in ((33,54),(54,75),(75,K)):
        l[:,:,a:b0]=x[:,:,a:b0]-x[:,:,a:a+1];lm[:,:,a:b0]=m[:,:,a:b0]&m[:,:,a:a+1]
    l=l*lm[...,None];ds=[];ms=[]
    for lag in (1,4):
        q=torch.zeros_like(x);u=torch.zeros_like(m)
        if mode in ("units","nuisance"):
            u[:,lag:]=m[:,lag:]&m[:,:-lag];q[:,lag:]=(x[:,lag:]-x[:,:-lag])*u[:,lag:,:,None]
        ds.append(q);ms.append(u)
    dur=torch.log(d.clamp_min(.1))[:,None,None].expand(-1,T,1) if mode=="nuisance" else torch.zeros((len(x),T,1),dtype=x.dtype,device=x.device)
    f=torch.cat([x.flatten(2),l.flatten(2),ds[0].flatten(2),ds[1].flatten(2),m.float(),lm.float(),ms[0].float(),ms[1].float(),dur],-1)
    h=F.gelu(net.input(f)).transpose(1,2)
    for conv,norm in zip(net.conv,net.norm):
        r=F.conv1d(h,conv.weight.sum(-1,keepdim=True),conv.bias) if mode in ("bag","static") else conv(h)
        h=h+F.gelu(norm(r))
    return h.transpose(1,2)
def latents(net,ds,shared=False,transform="original"):
    x,m,d=ds[:3];pair=x.ndim==5
    if pair and shared and net.mode!="nuisance":
        v=m[:,0]&m[:,1];m=v[:,None].expand_as(m)
    if transform=="zero":x=torch.zeros_like(x)
    elif transform=="shuffle":
        x=x.clone();rng=np.random.default_rng(SEED+9)
        xx=x.reshape(-1,T,K,2);mm=m.reshape(-1,T,K)
        for i in range(len(xx)):
            g=collections.defaultdict(list)
            for j in range(T):g[mm[i,j].numpy().tobytes()].append(j)
            for ids in g.values():xx[i,ids]=xx[i,rng.permutation(ids).tolist()].clone()
    elif transform=="static":
        mu=(x*m[...,None]).sum(-3,keepdim=True)/m.sum(-2,keepdim=True)[...,None].clamp_min(1);x=mu.expand_as(x)*m[...,None]
    elif transform=="reverse":x=x.flip(-3);m=m.flip(-2)
    shape=x.shape[:-3]
    x=x.reshape(-1,T,K,2);m=m.reshape(-1,T,K);d=d.reshape(-1)
    h=torch.cat([hidden(net,a,bb,c) for a,bb,c in zip(x.split(64),m.split(64),d.split(64))])
    return h.reshape(*shape,T,D)
def book_fit(h,balanced):
    x=F.normalize(h[:,::4].reshape(-1,D),dim=-1);g=torch.Generator().manual_seed(SEED)
    c=x[torch.randperm(len(x),generator=g)[:C]].clone()
    for _ in range(16):
        sim=x@c.T
        if balanced:
            q=torch.exp((sim-sim.amax(1,keepdim=True))/.07).clamp_min(1e-15)
            for _ in range(12):
                q=q/q.sum(1,keepdim=True).clamp_min(1e-15);q=q/q.sum(0,keepdim=True).clamp_min(1e-15)
            q=q/q.sum(1,keepdim=True).clamp_min(1e-15)
        else:q=F.one_hot(sim.argmax(1),C).float()
        mass=q.sum(0);new=F.normalize(q.T@x,dim=-1);c=torch.where((mass>1e-6)[:,None],new,c)
    return c
def dictionary(h,book):
    v=F.normalize(h,dim=-1);s=v@book.T;ids=s.argmax(-1);q=F.one_hot(ids,C).float()
    return q,s.amax(-1)
def stat(q,cos):
    cnt=q.reshape(-1,C).sum(0).double();p=cnt[cnt>0]/cnt.sum()
    return {"active":int((cnt>0).sum()),"effective":float(torch.exp(-(p*p.log()).sum())),"mean_cosine":float(cos.mean()),"counts":cnt.int().tolist()}
G=torch.Generator().manual_seed(SEED+2);PROJ=F.normalize(torch.randn(C,12,generator=G),dim=0)
def qfeat(q,ordered):
    f=[q.mean(-2),q.amax(-2)]
    if ordered:
        f += [v.mean(-2) for v in q.split(T//4,dim=-2)]
        z=q@PROJ
        for lag in (1,4):f.append((z[...,:-lag,:].transpose(-2,-1)@z[...,lag:,:]/(T-lag)).flatten(-2))
    return torch.cat(f,-1)
def features(lat,books):
    out={}
    for name,h,book,order in (
        ("balanced_bag",lat["units"],books["balanced"],False),
        ("balanced_order",lat["units"],books["balanced"],True),
        ("ordinary_bag",lat["units"],books["ordinary"],False),
        ("original_bag",lat["units"],books["original"],False),
        ("invariant_bag",lat["bag"],books["invariant"],False),
        ("nuisance",lat["nuisance"],books["nuisance"],True)):
        q,cs=dictionary(h,book);out[name]=qfeat(q,order)
    h=lat["units"];out["raw"]=torch.cat([h.mean(-2),h.amax(-2)],-1)
    return out
def mat(w,y,z,sup):
    emb=F.normalize(w-w.mean(-1,keepdim=True),dim=-1)
    s=emb@z.transpose(1,2)
    return s,old.evaluate_matrix(s,w,y,sup)
def predict(f,ck):return (((f-ck["mu"])/ck["sd"]).clamp(-10,10)@ck["beta"])+ck["bias"]
def fit(name,x,p,c,y,yp,cy,cz,sup):
    mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(.02);f=((x-mu)/sd).clamp(-10,10)
    pp=((p-mu)/sd).clamp(-10,10);df=pp[:,0]-pp[:,1];dy=yp[:,0]-yp[:,1]
    bias=y.mean(0);tar=y-bias;hist=[];best=None
    for lam in LAM:
        A=torch.cat([f,math.sqrt(lam)*df],0).double() if lam else f.double()
        B=torch.cat([tar,math.sqrt(lam)*dy],0).double() if lam else tar.double()
        e,Q=torch.linalg.eigh(A.T@A);e=e.clamp_min(0);r=Q.T@(A.T@B)
        for a in ALPHAS:
            beta=(Q@(r/(e[:,None]+a))).float();ck={"mu":mu,"sd":sd,"beta":beta,"bias":bias}
            w=predict(c,ck);s,me=mat(w,cy,cz,sup);t=old.totals(me,sup)
            hist.append({"alpha":a,"pair_weight":lam,**t})
            key=(t["strict"],t["assigned"],t["lexical_both"],t["lexical_pair_mean"],a,-lam)
            if best is None or key>best[0]:best=(key,ck,a,lam,t)
    _,ck,a,l,t=best;save_file({k:v.contiguous() for k,v in ck.items()},str(P/(name+".safetensors")))
    print("T32 frozen",name,a,l,t["strict"],t["assigned"],t["lexical_pair_mean"],flush=True)
    return ck,{"selected":{"alpha":a,"pair_weight":l,**t},"history":hist,"sha256":sha(P/(name+".safetensors"))}

def make_recur(pool,occupied,fitrows,vocab):
    # Match captions from the same episode and seek two distinct episodes per term.
    # No model predictions used. Exclude every earlier DEV/hard planned interval.
    df=collections.Counter(w for r in fitrows for w in r["words"]);ee=collections.defaultdict(set)
    for r in fitrows:
        for w in r["words"]:ee[w].add(r["video_ref"])
    terms={w for w in vocab if df[w]>=5 and df[w]<=.18*len(fitrows) and len(ee[w])>=3}
    g=collections.defaultdict(list);held=collections.defaultdict(list)
    for p in occupied:held[p["episode"]].extend(p["members"])
    for r in pool:
        if 3<=len(r["tokens"])<=32 and all(old.gap(r,s)>=1 for s in held[r["video_ref"]]):g[r["video_ref"]].append(r)
    edges=collections.defaultdict(lambda:collections.defaultdict(list));n=0
    for ep,rs in g.items():
        for i,a in enumerate(rs):
            for bb in rs[i+1:]:
                dur=abs(a["duration"]-bb["duration"])/max(a["duration"],bb["duration"]);ln=abs(len(a["tokens"])-len(bb["tokens"]))/max(len(a["tokens"]),len(bb["tokens"]))
                if old.gap(a,bb)<1 or dur>.20 or ln>.40:continue
                common=a["words"]&bb["words"];j=len(common)/len(a["words"]|bb["words"])
                if len(common)<2 or j<.12:continue
                n+=1
                for x,y in ((a,bb),(bb,a)):
                    for w in (x["words"]-y["words"])&terms:
                        edges[w][ep].append((dur+.25*ln-.25*j,x["id"],y["id"],x,y,dur,ln,j))
    for e in edges.values():
        for ep in e:e[ep].sort(key=lambda z:z[:3])
    occ=collections.defaultdict(list);used=set();out=[]
    def ok(q):return all(r["id"] not in used and all(old.gap(r,s)>=1 for s in occ[r["video_ref"]]) for r in q[3:5])
    for w in sorted((w for w,e in edges.items() if len(e)>=2),key=lambda w:(-len(edges[w]),df[w],w)):
        avail=[next((q for q in ls if ok(q)),None) for ls in edges[w].values()];avail=sorted((q for q in avail if q is not None),key=lambda q:q[:3])
        if len(avail)<2:continue
        for _,__,___,a,bb,dur,ln,j in avail[:2]:
            ep=a["video_ref"];used.update((a["id"],bb["id"]));occ[ep].extend((a,bb));out.append({"episode":ep,"members":[a,bb],"duration_delta":dur,"length_delta":ln,"jaccard":j,"target":w})
        if len(out)>=32:break
    return out,{"eligible_terms":len(terms),"metadata_candidate_edges":n,"selected_pairs":len(out),"selected_terms":len(out)//2}

def recalc(stage,models,books,ck,ds,rows):
    x,m,d,y,z,sup=ds;lat={k:latents(n,ds,True) for k,n in models.items()};fs=features(lat,books)
    outs={}
    for name,f in fs.items():
        w=predict(f,ck[name]);s,me=mat(w,y,z,sup);outs[name]=(s,w,me)
    for name in ("balanced_bag","balanced_order","invariant_bag"):
        vv={k:latents(n,ds,False) for k,n in models.items()};ff=features(vv,books)[name];w=predict(ff,ck[name]);s,me=mat(w,y,z,sup);outs[name+"_single"]=(s,w,me)
    for tr in ("zero","shuffle","static","reverse"):
        vv={k:latents(n,ds,True,tr) for k,n in models.items()}
        ff=features(vv,books)
        for name in ("balanced_bag","balanced_order"):
            w=predict(ff[name],ck[name]);s,me=mat(w,y,z,sup);outs[name+"_"+tr]=(s,w,me)
    for name,net in models.items():
        outs["T31_"+name]=b.infer(net,ds,True)
        if name in ("units","bag"):outs["T31_"+name+"_single"]=b.infer(net,ds,False)
    metrics={k:old.totals(v[2],sup) for k,v in outs.items()}
    # All prediction scores recorded without original subtitle sentences.
    rr=[];idx={w:i for i,w in enumerate(VOCAB)}
    for i,r in enumerate(rows):
        rec=r["receipt"];q={"receipt":rec,"support":bool(sup[i]),"reference_indices":[torch.where(y[i,j].bool())[0].tolist() for j in range(2)],"metrics":{}}
        for k,(s,w,me) in outs.items():
            a={"matrix":s[i].tolist(),"strict":bool(me["strict"][i]),"assigned":bool(me["assigned"][i]),"lexical_accuracy":float(me["lexical_accuracy"][i]),"lexical_both":bool(me["lexical_both"][i]),"top5":w[i].topk(5,dim=-1).indices.tolist(),"top5_hits":me["top5_hits"][i].tolist()}
            if "target" in rec:
                j=idx.get(rec["target"]);a["target_margin"]=float(w[i,0,j]-w[i,1,j]) if j is not None else None
            q["metrics"][k]=a
        rr.append(q)
    result={"stage":stage,"admitted_pairs":len(rows),"metrics":metrics,"rows":rr,"codebook":{k:stat(*dictionary(lat["units"],books[k])) for k in ("original","ordinary","balanced")}}
    if stage=="recurrence":
        targets=collections.defaultdict(list)
        for r in rr:targets[r["receipt"]["target"]].append(r)
        result["recurrence"]={}
        for k in outs:
            n=sum(r["metrics"][k]["target_margin"] is not None and r["metrics"][k]["target_margin"]>old.EPS for r in rr)
            complete=[ls for ls in targets.values() if len(ls)==2 and all(r["metrics"][k]["target_margin"] is not None for r in ls)]
            result["recurrence"][k]={"positive_margins":n,"pairs":len(rr),"complete_terms":len(complete),"both_recordings_correct":sum(all(r["metrics"][k]["target_margin"]>old.EPS for r in ls) for ls in complete)}
    dump(stage+"_report.json",result);print("T32_RESULTS",stage,json.dumps({k:v for k,v in result.items() if k not in ("rows","codebook")}),flush=True)
    return result

VOCAB=[]
def main():
    global VOCAB
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    fr=read(PRE/"frozen.json");pr=read(PRE/"protocol.json");v=read(PRE/"vocab.json");assert sha(PRE/"protocol.json")==fr["protocol_sha256"] and sha(PRE/"vocab.json")==fr["vocabulary_sha256"]
    VOCAB=v["words"];idf=np.array(v["idf"],np.float32);models={}
    for mode in ("units","bag","nuisance"):
        src=PRE/(mode+".safetensors");assert sha(src)==fr["weights"][mode];net=b.UnitNet(len(VOCAB),mode);net.load_state_dict(load_file(str(src)),strict=True);models[mode]=net.eval()
    raw=data.get(data.SOURCE["lsat"]["annotations"],24*1024*1024);assert hashlib.sha256(raw).hexdigest()==old.ANNOT_SHA
    assert data.SOURCE["lsat"]["revision"]==old.REV
    rs=data.read_t(raw);by={r["id"]:q for r in rs if r["split"] in ("train","dev") and (q:=old.eligible(r)) is not None}
    cp=plans_from(pr["cal_plans"],by);dp=plans_from(pr["dev_plans"],by);hp=plans_from(pr["hard_plans"],by)
    full={r["id"]:r for r in read(PRE/"fit_acquisition.json") if r["status"]=="admitted"};assert len(full)==fr["fit_admitted"]
    g=collections.defaultdict(list)
    for i,r in full.items():assert by[i]["split"]=="train" and r["episode"] not in pr["calibration_episodes"];g[r["episode"]].append(by[i])
    rng=random.Random(SEED);keys=sorted(g);rng.shuffle(keys)
    for k in keys:g[k].sort(key=lambda r:r["id"]);rng.shuffle(g[k])
    sample=[]
    for i in range(max(map(len,g.values()))):
        for k in keys:
            if i<len(g[k]):sample.append(g[k][i])
            if len(sample)==N:break
        if len(sample)==N:break
    assert len(sample)==N
    rp,rm=make_recur([r for r in by.values() if r["split"]=="dev"],dp+hp,[by[i] for i in full],VOCAB)
    proto={"source":"pinned GloSL LSA-T, T31 frozen encoders and vocabulary; no TEST fitted/evaluated","revision":old.REV,"annotation_sha256":old.ANNOT_SHA,"T31_frozen_sha256":sha(PRE/"frozen.json"),"seed":SEED,"fit_ids":[r["id"] for r in sample],"fit_episodes":len(g),"cal_plans":[old.plan(p) for p in cp],"dev_plans":[old.plan(p) for p in dp],"recurrence_plans":[old.plan(p) for p in rp],"recurrence_metadata":rm,"methods":list(MODES),"selection":"CAL only: strict, assignment, lexical both, lexical mean; alpha and pair penalty frozen before DEV","balanced":"16 spherical updates with Sinkhorn on TRAIN subsampled hidden states, inference nearest single centroid; no raw features in dictionary arms","limitations":"only weak subtitle occurrence; T31 encoders frozen; T31 DEV reused, no independent semantic or signer claim; recurrence pairs from pinned metadata, not certified absent meanings"}
    dump("protocol.json",proto);print("T32 plan",len(sample),rm,flush=True)
    fit,good=acquire_fit(sample,full)
    # Verify exact latent computation against T31's actual codebook posterior on a sample.
    with torch.inference_mode():
        h=hidden(models["units"],*(a[:12] for a in fit));orig=F.normalize(models["units"].codes,dim=-1)
        q=(F.normalize(h,dim=-1)@orig.T/.14).softmax(-1)
        _,__,q0=models["units"](*(a[:12] for a in fit));assert torch.equal(q.argmax(-1),q0.argmax(-1)) and torch.allclose(q,q0,atol=2e-6,rtol=1e-5)
    train_lat={k:latents(n,fit) for k,n in models.items()}
    books={"original":orig.detach().contiguous(),"balanced":book_fit(train_lat["units"],True),"ordinary":book_fit(train_lat["units"],False),"invariant":book_fit(train_lat["bag"],True),"nuisance":book_fit(train_lat["nuisance"],True)}
    save_file({k:v.contiguous() for k,v in books.items()}|{"projection":PROJ.contiguous()},str(P/"books.safetensors"))
    dump("fit_codebook_usage.json",{k:stat(*dictionary(train_lat["units"],books[k])) for k in ("original","ordinary","balanced")})
    fs=features(train_lat,books)
    # Training pair loss on fixed, newly matched TRAIN subset only.
    tp=old.pair_select(good,220,SEED+10,set())
    pp,n=b.fit_pairs(tp,*fit,good,VOCAB,idf);assert n>=100
    pf=features({k:latents(net,pp,True) for k,net in models.items()},books)
    ca,_=old.acquire(cp,"cal");assert len(ca)>=60;cd=old.pack(ca,VOCAB,idf)
    cf0=features({k:latents(net,cd,True) for k,net in models.items()},books)
    y,z=b.targets(good,VOCAB,idf);ck={};history={}
    for name in MODES:ck[name],history[name]=fit_model(name,fs[name],pf[name],cf0[name],y,pp[3],cd[3],cd[4],cd[5])
    frozen={"protocol_sha256":sha(P/"protocol.json"),"books_sha256":sha(P/"books.safetensors"),"fit_admitted":len(good),"fit_pairs":n,"histories":history}
    dump("frozen.json",frozen)
    recalc("cal",models,books,ck,cd,ca)
    dv,_=old.acquire(dp,"dev");assert len(dv)>=100
    # T31 replay must match pose hashes and admission IDs.
    olddv=read(PRE/"dev_acquisition.json");lookup={tuple(x["id"] for x in r["members"]):r for r in olddv if r["status"]=="admitted"}
    for r in dv:
        rr=r["receipt"];key=tuple(x["id"] for x in rr["members"]);assert key in lookup and rr["files"]==lookup[key]["files"]
    assert len(dv)==len(lookup)
    recalc("dev",models,books,ck,old.pack(dv,VOCAB,idf),dv)
    if rp:
        rr,_=old.acquire(rp,"recurrence")
        if rr:recalc("recurrence",models,books,ck,old.pack(rr,VOCAB,idf),rr)
    assert sha(P/"books.safetensors")==frozen["books_sha256"]
    assert all(sha(P/(k+".safetensors"))==v["sha256"] for k,v in history.items())
    print("T32_COMPLETE",len(good),len(ca),len(dv),flush=True)
fit_model=fit
if __name__=="__main__":main()
