"""T39: selective lexical evidence from frozen T34. Research only.
T32 FIT subset intersected with T34 admissions; CAL/DEV/recurrence replay.
No TEST acquisition, no raw video/poses/caption sentences in artifacts.
Labels are weak subtitle occurrence, not gloss or factual certification.
"""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections, concurrent.futures as cf, hashlib, json, math, pathlib, random, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import t34_continuous as a
import t32_bottleneck as bridge
from t34_continuous import b,old,data
P=pathlib.Path("audit_t39");P.mkdir(exist_ok=True);old.P=P
PRE=pathlib.Path("t34_frozen");P32=pathlib.Path("t32_frozen")
T,K=a.T,a.K
SEED=391202;EPOCHS=24;BS=64;EPS=1e-6
MODES=("visual","plain","bag","nuisance")
VOCAB=[];TERM=[];FULL=[]
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def dump(n,x):(P/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf-8")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def acquire_fit(rs,expected):
    good=[];xs=[];ms=[];ds=[];rec=[];backs=0
    for i in range(0,len(rs),32):
        batch=rs[i:i+32]
        with cf.ThreadPoolExecutor(max_workers=6) as ex:ret=list(ex.map(old.fetch,batch))
        if any("429" in str(f.get("error","")) for _,f in ret):
            backs+=1;dump("fit_acquisition.json",rec);print("T39 backoff",backs,flush=True)
            if backs>=3:raise RuntimeError("source rate limit; stop acquisition")
            time.sleep(45*backs)
            for j,(v,f) in enumerate(ret):
                if v is None and "429" in str(f.get("error","")):ret[j]=old.fetch(batch[j])
        for r,(v,f) in zip(batch,ret):
            if v is not None:
                assert f["sha256"]==expected[r["id"]]["sha256"];good.append(r);xs.append(v[0]);ms.append(v[1]);ds.append(r["duration"]);status="admitted"
            else:status="rejected"
            rec.append({**f,"episode":r["video_ref"],"status":status})
        if i%256==0 or i+32>=len(rs):
            dump("fit_acquisition.json",rec);print("T39 acquisition",len(rec),len(good),flush=True)
    assert len(good)>=.95*len(rs)
    return (torch.from_numpy(np.stack(xs)),torch.from_numpy(np.stack(ms)),torch.tensor(ds,dtype=torch.float32)),good

@torch.inference_mode()
def latent(enc,x,m,d):
    q=[];hook=enc.mix_norm.register_forward_hook(lambda mod,inp,out:q.append(out.detach()))
    try:
        ev,loc=enc(x,m,d);assert len(q)==1 and q[0].shape==(len(x),T,96)
        z=q[0]
        # Equal-dimensional pooling for all encoders, no temporal order added to bag.
        feat=torch.cat([z.mean(1),z.amax(1),z.std(1,unbiased=False)],-1)
        return feat,ev
    finally:hook.remove()
def features(enc,ds,shared=False,kind="original"):
    x,m,d=ds[:3];shape=x.shape[:-3]
    if x.ndim==5:x,m=a.transform(x,m,kind,shared,enc.mode)
    elif kind=="zero":x=torch.zeros_like(x)
    x=x.reshape(-1,T,K,2);m=m.reshape(-1,T,K);d=d.reshape(-1)
    ff=[];ee=[];orig=[]
    for v,w,k in zip(x.split(32),m.split(32),d.split(32)):
        h,e=latent(enc,v,w,k)
        if enc.mode=="nuisance":
            h0=torch.zeros_like(h);e0=torch.zeros_like(e)
        else:h0,e0=latent(enc,torch.zeros_like(v),w,k)
        ff.append(h-h0);ee.append(e-e0);orig.append(e)
    return (torch.cat(ff).reshape(*shape,288),torch.cat(ee).reshape(*shape,-1),torch.cat(orig).reshape(*shape,-1))
class Head(nn.Module):
    def __init__(self,n,sd,prior):
        super().__init__();self.register_buffer("sd",sd);self.register_buffer("prior",prior)
        self.net=nn.Sequential(nn.Linear(288,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,n))
    def evidence(self,x):
        u=(x/self.sd).clamp(-10,10)
        return self.net(u)-self.net(torch.zeros_like(u))
def select_terms(good,words):
    ep=collections.defaultdict(set);df=collections.Counter()
    for r in good:
        for w in r["words"]:df[w]+=1;ep[w].add(r["video_ref"])
    return [i for i,w in enumerate(words) if 6<=df[w]<=.12*len(good) and len(ep[w])>=3]
def label(rows,words):
    return b.targets(rows,words,np.ones(len(words),np.float32))[0]
def pack_pairs(ps,ft,good):
    idx={r["id"]:i for i,r in enumerate(good)};out=[]
    for p in ps:
        ii=[idx.get(r["id"]) for r in p["members"]]
        if None in ii:continue
        x,m,d=ft;cm=m[ii[0]]&m[ii[1]]
        if cm[:,33:75].float().mean()<.18 or cm[:,33:75].any(-1).float().mean()<.5:continue
        out.append({"x":x[ii].numpy(),"m":m[ii].numpy(),"d":d[ii].numpy(),"words":[r["words"] for r in p["members"]],"receipt":old.plan(p)})
    ds=old.pack(out,VOCAB,np.ones(len(VOCAB),np.float32))
    return ds,out
def pred(net,f,scale=1.):
    net.eval()
    with torch.inference_mode():return net.prior+scale*net.evidence(f)
def budget(logits,y,k):
    z=logits.topk(k,dim=-1).indices;hit=y.gather(-1,z)
    return {"n":int(y.shape[0]),"k":k,"hits":int(hit.sum()),"emissions":int(hit.numel()),"precision":float(hit.mean()),"recall":float(hit.sum()/y.sum().clamp_min(1))},z,hit
def fit(name,xf,yp,pf,py,cal,cy,prior):
    torch.manual_seed(SEED);net=Head(yp.shape[-1],xf.std(0,unbiased=False).clamp_min(.03),prior)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    pw=torch.sqrt((len(yp)-yp.sum(0))/yp.sum(0).clamp_min(1)).clamp(1,10)
    hist=[];best=None
    for ep in range(EPOCHS):
        net.train();pi=torch.randperm(len(pf))
        for bi,i in enumerate(torch.randperm(len(xf)).split(BS)):
            v=net.evidence(xf[i]);loss=F.binary_cross_entropy_with_logits(prior+v+pw.log(),yp[i],pos_weight=pw)
            if name!="plain":
                j=pi[(torch.arange(20)+20*bi)%len(pi)]
                ev=net.evidence(pf[j]);diff=py[j,0]-py[j,1];mask=diff!=0
                rank=(F.softplus(-diff*(ev[:,0]-ev[:,1]))*mask).sum()/mask.sum().clamp_min(1)
                loss=loss+.4*rank
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        net.eval();p=pred(net,cal)
        # Selection on unweighted CAL NLL; not DEV or term-specific hand rules.
        nll=float(F.binary_cross_entropy_with_logits(p,cy));top=budget(p,cy,3)[0]
        hist.append({"epoch":ep+1,"nll":nll,"top3_hits":top["hits"]})
        key=(-nll,top["hits"])
        if best is None or key>best[0]:best=(key,{k:v.detach().clone() for k,v in net.state_dict().items()},ep+1)
    net.load_state_dict(best[1]);net.eval()
    choices=[]
    for t in (0.,.25,.5,.75,1.,1.5,2.):
        p=pred(net,cal,t);choices.append((float(F.binary_cross_entropy_with_logits(p,cy)),t))
    scale=min(choices)[1]
    save_file(net.state_dict(),str(P/(name+".safetensors")))
    print("T39 frozen",name,best[2],scale,budget(pred(net,cal,scale),cy,3)[0],flush=True)
    return net,{"epoch":best[2],"scale":scale,"history":hist,"scale_candidates":choices,"sha256":sha(P/(name+".safetensors"))}

def get_stage(plans,stage):
    rr,_=old.acquire(plans,stage)
    ref={tuple(x["id"] for x in p["members"]):p for p in read(PRE/(stage+"_acquisition.json")) if p["status"]=="admitted"}
    assert len(rr)==len(ref)
    for r in rr:
        p=r["receipt"];assert p["files"]==ref[tuple(x["id"] for x in p["members"])]["files"]
    return rr,old.pack(rr,VOCAB,np.ones(len(VOCAB),np.float32))

def outputs(enc,heads,sc,ds,prior):
    # Separate one-clip prediction and controlled shared-mask ranking.
    out={};paired={}
    for src in ("continuous","bag","nuisance"):
        n=enc[src];f,e,raw=features(n,ds,False);p,pe,pr=features(n,ds,True)
        names={"continuous":["visual","plain"],"bag":["bag"],"nuisance":["nuisance"]}[src]
        for name in names:
            out[name]=pred(heads[name],f,sc[name]["scale"]).flatten(0,1)
            paired[name]=heads[name].evidence(p).detach()
        if src=="continuous":
            out["T34_original"]=(n.prior[TERM]+raw[...,TERM]*.25).flatten(0,1)
            out["T34_residual"]=(prior+e[...,TERM]*.25).flatten(0,1)
            paired["T34_original"]=pr[...,TERM];paired["T34_residual"]=pe[...,TERM]
    for kind in ("zero","static","shuffle","reverse"):
        n=enc["continuous"];f,e,raw=features(n,ds,False,kind);p,pe,pr=features(n,ds,True,kind)
        out["visual_"+kind]=pred(heads["visual"],f,sc["visual"]["scale"]).flatten(0,1)
        paired["visual_"+kind]=heads["visual"].evidence(p).detach()
    yy=ds[3].flatten(0,1);out["frequency"]=prior[None].expand_as(yy);paired["frequency"]=torch.zeros_like(ds[3])
    assert torch.equal(paired["visual_zero"],torch.zeros_like(paired["visual_zero"]))
    assert torch.equal(out["visual_zero"],out["frequency"])
    return out,paired

def select_gate(logits,y,episodes):
    # An absolute confidence threshold, up to five outputs per clip. If CAL does
    # not demonstrate 35% precision with coverage, abstain rather than lower target.
    p=logits.sigmoid();v,ix=p.topk(5,dim=-1);hit=y.gather(-1,ix);c=[]
    for t in (.03,.04,.05,.06,.08,.1,.15,.2,.25,.3,.4,.5,.6,.7,.8,.9):
        keep=v>=t;n=int(keep.sum());h=int((hit*keep).sum());active=keep.any(-1)
        e=len({ep for ep,b in zip(episodes,active.tolist()) if b})
        if n>=24 and int(active.sum())>=12 and e>=4 and h/n>=.35:c.append({"threshold":t,"emissions":n,"hits":h,"clips":int(active.sum()),"episodes":e,"precision":h/n})
    return max(c,key=lambda a:(a["emissions"],a["precision"])) if c else {"threshold":1.1,"emissions":0,"hits":0,"clips":0,"episodes":0,"precision":None}
def report(stage,rr,ds,out,paired,gates):
    y=ds[3].flatten(0,1);ep=[r["receipt"]["episode"] for r in rr for _ in (0,1)]
    yy=ds[3];diff=yy[:,0]-yy[:,1];common=diff!=0
    rr0=[{"receipt":r["receipt"],"metrics":{}} for r in rr];res={}
    for name,lg in out.items():
        z=paired[name];margin=(z[:,0]-z[:,1])*diff;den=common.sum();m=margin[common]
        pair_positive=((margin>EPS)&common).sum(-1);pair_den=common.sum(-1)
        met={"budgets":{},"exclusive_comparisons":int(den),"exclusive_correct":int((m>EPS).sum()),"exclusive_ties":int((m.abs()<=EPS).sum())}
        for k in (1,3,5):
            a0,ix,hit=budget(lg,y,k);met["budgets"][str(k)]=a0
        pr,ix=lg.sigmoid().topk(5,dim=-1);hit=y.gather(-1,ix)
        keep=pr>=gates[name]["threshold"];n=int(keep.sum());h=int((hit*keep).sum())
        met["selective"]={"threshold":gates[name]["threshold"],"emissions":n,"hits":h,"precision":h/n if n else None,"clips":int(keep.any(-1).sum()),"episodes":len({s for s,k in zip(ep,keep.any(-1).tolist()) if k}),"reference_occurrences":int(y.sum())}
        # Frequency gets exactly the same number of emitted items per clip.
        pri=out["frequency"].topk(5,dim=-1).indices;ph=y.gather(-1,pri)
        budget_mask=torch.arange(5)[None]<keep.sum(-1)[:,None]
        met["selective"]["matched_frequency_hits"]=int((ph*budget_mask).sum())
        term_groups=collections.defaultdict(list)
        for i,r in enumerate(rr):
            item={"top5_indices":ix[2*i:2*i+2].tolist(),"top5_hits":hit[2*i:2*i+2].int().tolist(),"probabilities":pr[2*i:2*i+2].tolist(),"emitted":keep[2*i:2*i+2].tolist(),"frequency_hits":(ph*budget_mask)[2*i:2*i+2].int().tolist(),"exclusive_correct":int(pair_positive[i]),"exclusive_total":int(pair_den[i]),"exclusive_ties":int(((margin[i].abs()<=EPS)&common[i]).sum())}
            w=r["receipt"].get("target")
            if w in VOCAB:
                j=VOCAB.index(w);v=float(z[i,0,j]-z[i,1,j]);item["target_margin"]=v;term_groups[w].append(v)
            rr0[i]["metrics"][name]=item
        if stage=="recurrence":
            term_groups={k:v for k,v in term_groups.items() if len(v)==2}
            met["recurrence"]={"terms":len(term_groups),"both_recordings":sum(all(q>EPS for q in v) for v in term_groups.values())}
        res[name]=met
    obj={"stage":stage,"pairs":len(rr),"clips":len(y),"episodes":len(set(ep)),"positive_occurrences":int(y.sum()),"metrics":res,"rows":rr0}
    dump(stage+"_report.json",obj)
    print("T39 RESULTS",stage,json.dumps({k:{"top1":v["budgets"]["1"]["hits"],"top3":v["budgets"]["3"]["hits"],"top5":v["budgets"]["5"]["hits"],"exclusive":v["exclusive_correct"],"den":v["exclusive_comparisons"],"selective":v["selective"],"recurrence":v.get("recurrence")} for k,v in res.items()}),flush=True)
def main():
    global VOCAB,TERM,FULL
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    fr=read(PRE/"frozen.json");pr=read(PRE/"protocol.json");vr=read(PRE/"vocab.json");p32=read(P32/"protocol.json")
    assert sha(PRE/"protocol.json")==fr["protocol_sha256"]
    FULL=vr["words"];enc={}
    for src in ("continuous","bag","nuisance"):
        p=PRE/(src+".safetensors");assert sha(p)==fr["models"][src]["sha256"]
        n=a.Atlas(len(FULL),src,torch.zeros(len(FULL)));n.load_state_dict(load_file(str(p)),strict=True);enc[src]=n.eval()
    # Preflight parent latent dimensions and null cancellation before downloading.
    x=torch.zeros(2,T,K,2);m=torch.ones(2,T,K,dtype=torch.bool);d=torch.ones(2)
    for src,n in enc.items():
        z,e,_=features(n,(x,m,d));assert z.shape==(2,288) and e.shape==(2,len(FULL))
        if src!="nuisance":assert torch.equal(z,torch.zeros_like(z))
    raw=data.get(data.SOURCE["lsat"]["annotations"],24*1024*1024);assert hashlib.sha256(raw).hexdigest()==old.ANNOT_SHA
    rows=data.read_t(raw);by={r["id"]:q for r in rows if r["split"] in ("train","dev") and (q:=old.eligible(r)) is not None}
    exp={r["id"]:r for r in read(PRE/"fit_acquisition.json") if r["status"]=="admitted"};assert len(exp)==4150
    tr=[by[i] for i in p32["fit_ids"] if i in exp];assert len(tr)>=1000
    cp=bridge.plans_from(pr["cal_plans"],by);dp=bridge.plans_from(pr["dev_plans"],by);rp=bridge.plans_from(pr["recurrence_plans"],by)
    assert all(r["split"]=="train" and r["video_ref"] not in {p["episode"] for p in cp} for r in tr)
    dump("protocol.json",{"revision":old.REV,"annotation_sha256":old.ANNOT_SHA,"parent_frozen_sha256":sha(PRE/"frozen.json"),"fit_ids":[r["id"] for r in tr],"cal_plans":pr["cal_plans"],"dev_plans":pr["dev_plans"],"recurrence_plans":pr["recurrence_plans"],"selection":"term df>=6 <=12% of admitted FIT subset, >=3 FIT recordings; epoch/scale CAL NLL; selective threshold CAL precision>=35%, >=24 emissions >=12 clips >=4 episodes, otherwise abstain. Fixed top1/3/5 always evaluated.","scope":"weak natural caption occurrence; T34 frozen; old DEV diagnostic; no TEST use; no raw geometry or caption sentences exported","seed":SEED,"epochs":EPOCHS})
    ft,good=acquire_fit(tr,exp);TERM=select_terms(good,FULL);VOCAB=[FULL[i] for i in TERM];assert len(VOCAB)>=100
    y=label(good,VOCAB)
    # Prior computed from all 4150 admitted T34 FIT captions; no DEV statistics.
    df=collections.Counter(w for i in exp for w in by[i]["words"]);prior=torch.logit(torch.tensor([df[w]/len(exp) for w in VOCAB]).clamp(.001,.999))
    dump("vocab.json",{"words":VOCAB,"parent_indices":TERM,"subset_df":y.sum(0).int().tolist(),"full_fit_df":[df[w] for w in VOCAB],"full_fit_count":len(exp)})
    tp=old.pair_select(good,220,bridge.SEED+10,set());pd,trainpairs=pack_pairs(tp,ft,good);assert len(trainpairs)>=100
    ca,cd=get_stage(cp,"cal");cy=cd[3].flatten(0,1)
    heads={};sc={}
    print("T39 TRAIN",len(good),len(trainpairs),len(VOCAB),flush=True)
    for src in ("continuous","bag","nuisance"):
        n=enc[src];xf,_,__=features(n,ft);pf,_,__=features(n,pd,True);cf0,_,__=features(n,cd,False)
        for name in {"continuous":["visual","plain"],"bag":["bag"],"nuisance":["nuisance"]}[src]:
            heads[name],sc[name]=fit(name,xf,y,pf,pd[3],cf0.flatten(0,1),cy,prior)
    out,pair=outputs(enc,heads,sc,cd,prior);episodes=[r["receipt"]["episode"] for r in ca for _ in (0,1)]
    gates={k:select_gate(v,cy,episodes) for k,v in out.items()}
    frozen={"protocol_sha256":sha(P/"protocol.json"),"vocab_sha256":sha(P/"vocab.json"),"fit":len(good),"fit_pairs":len(trainpairs),"heads":sc,"gates":gates}
    dump("frozen.json",frozen);report("cal",ca,cd,out,pair,gates)
    # DEV geometry opened only after freeze. Reuse visual threshold for all
    # counterfactuals so abstention comparison doesn't favor separately tuned controls.
    for k in gates:
        if k.startswith("visual_"):gates[k]=gates["visual"]
    for stage,plan in (("dev",dp),("recurrence",rp)):
        rr,ds=get_stage(plan,stage);out,pair=outputs(enc,heads,sc,ds,prior);report(stage,rr,ds,out,pair,gates)
    assert all(sha(P/(k+".safetensors"))==v["sha256"] for k,v in sc.items())
    print("T39_COMPLETE",flush=True)
if __name__=="__main__":main()
