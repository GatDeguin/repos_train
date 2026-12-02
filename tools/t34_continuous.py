"""T34: continuous factorized visual units, local multi-instance evidence and explicit caption prior.
Same admitted full T31 FIT, same frozen CAL and DEV. No TEST acquisition or selection.
Weak subtitle occurrence is not annotated signs or verified facts. Research only.
"""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections,concurrent.futures as cf,hashlib,json,math,pathlib,random,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import t31_units as b
import t32_bottleneck as a
from t31_units import old,data
P=pathlib.Path("audit_t34");P.mkdir(exist_ok=True);old.P=P
PRE=pathlib.Path("t31_frozen");P32=pathlib.Path("t32_frozen")
T,K=b.T,b.K;D=80;H=4;R=24;S=341202;EP=12;BS=64;EPS=old.EPS
MODES=("continuous","bag","nuisance")
VOCAB=[];IDF=None
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def dump(n,x):(P/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf-8")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def acquire_fit(rs,expected):
    x=[];m=[];d=[];good=[];rec=[];begin=time.monotonic()
    for i in range(0,len(rs),64):
        batch=rs[i:i+64]
        with cf.ThreadPoolExecutor(max_workers=16) as ex:ret=list(ex.map(old.fetch,batch))
        for r,(v,f) in zip(batch,ret):
            if v is None:
                print("T34_RETRY",r["id"],f.get("error"),flush=True)
                for attempt in range(2):
                    v,f=old.fetch(r)
                    if v is not None:break
            if v is None:
                rec.append({**f,"episode":r["video_ref"],"status":"rejected"});continue
            assert f["sha256"]==expected[r["id"]]["sha256"]
            x.append(v[0]);m.append(v[1]);d.append(r["duration"]);good.append(r)
            rec.append({**f,"episode":r["video_ref"],"status":"admitted"})
        if i%512==0 or i+64>=len(rs):
            dump("fit_acquisition.json",rec)
            print("T34_FIT_ACQ",len(rec),len(good),len(rs),"seconds",round(time.monotonic()-begin),flush=True)
    assert len(good)>=.98*len(rs), "fit acquisition below predeclared 98% coverage floor"
    return (torch.from_numpy(np.stack(x)),torch.from_numpy(np.stack(m)),torch.tensor(d,dtype=torch.float32)),good

def transform(x,m,kind,shared,mode):
    if shared and mode!="nuisance":
        cm=m[:,0]&m[:,1];m=cm[:,None].expand_as(m)
    if kind=="zero":x=torch.zeros_like(x)
    elif kind=="static":
        mu=(x*m[...,None]).sum(-3,keepdim=True)/m.sum(-2,keepdim=True)[...,None].clamp_min(1)
        x=mu.expand_as(x)*m[...,None]
    elif kind=="reverse":x=x.flip(-3);m=m.flip(-2)
    elif kind=="shuffle":
        x=x.clone();rng=np.random.default_rng(S+13)
        xx=x.reshape(-1,T,K,2);mm=m.reshape(-1,T,K)
        for i in range(len(xx)):
            g=collections.defaultdict(list)
            for t in range(T):g[mm[i,t].numpy().tobytes()].append(t)
            for ix in g.values():xx[i,ix]=xx[i,rng.permutation(ix).tolist()].clone()
    return x,m

def feature(x,m,d,mode):
    # Source anatomical normalization and explicit masks. Local shape and signed differences.
    x=torch.where(m[...,None],x,torch.zeros_like(x))
    if mode=="nuisance":x=torch.zeros_like(x)
    l=x.clone();lm=m.clone()
    for a0,b0 in ((33,54),(54,75),(75,K)):
        l[:,:,a0:b0]=x[:,:,a0:b0]-x[:,:,a0:a0+1]
        lm[:,:,a0:b0]=m[:,:,a0:b0]&m[:,:,a0:a0+1]
    l=l*lm[...,None];ds=[];ms=[]
    for lag in (1,4):
        q=torch.zeros_like(x);u=torch.zeros_like(m)
        if mode!="bag":
            u[:,lag:]=m[:,lag:]&m[:,:-lag]
            q[:,lag:]=(x[:,lag:]-x[:,:-lag])*u[:,lag:,:,None]
        ds.append(q);ms.append(u)
    dur=torch.log(d.clamp_min(.1))[:,None,None].expand(-1,T,1) if mode=="nuisance" else torch.zeros((len(x),T,1))
    return torch.cat([x.flatten(2),l.flatten(2),ds[0].flatten(2),ds[1].flatten(2),m.float(),lm.float(),ms[0].float(),ms[1].float(),dur],-1)

class Atlas(nn.Module):
    def __init__(self,nw,mode,prior):
        super().__init__();self.mode=mode;self.input=nn.Linear(12*K+1,D)
        self.conv=nn.ModuleList([nn.Conv1d(D,D,5,padding=2),nn.Conv1d(D,D,5,padding=4,dilation=2)])
        self.norm=nn.ModuleList([nn.GroupNorm(8,D) for _ in range(2)])
        # Four independent continuous subspaces per instant. No argmax, quantization or fixed sign mapping.
        self.factor=nn.Linear(D,H*R);self.factor_norm=nn.LayerNorm(R)
        self.compose=nn.Conv1d(H*R,H*R,3,padding=1,groups=H)
        self.mix=nn.Linear(H*R,H*R);self.mix_norm=nn.LayerNorm(H*R)
        self.queries=nn.Parameter(torch.randn(H,R)*.15)
        self.local=nn.Linear(H*R,nw)
        self.global_head=nn.Sequential(nn.Linear(3*H*R,160),nn.LayerNorm(160),nn.GELU(),nn.Dropout(.12),nn.Linear(160,nw))
        self.register_buffer("prior",prior)
    def forward(self,x,m,d):
        f=feature(x,m,d,self.mode)
        h=F.gelu(self.input(f)).transpose(1,2)
        for conv,norm in zip(self.conv,self.norm):
            q=F.conv1d(h,conv.weight.sum(-1,keepdim=True),conv.bias) if self.mode=="bag" else conv(h)
            h=h+F.gelu(norm(q))
        u=self.factor_norm(self.factor(h.transpose(1,2)).reshape(-1,T,H,R)).flatten(2)
        v=u.transpose(1,2)
        c=F.conv1d(v,self.compose.weight.sum(-1,keepdim=True),self.compose.bias,groups=H) if self.mode=="bag" else self.compose(v)
        u=self.mix_norm(u+F.gelu(self.mix(c.transpose(1,2))))
        factors=u.reshape(-1,T,H,R)
        att=(F.normalize(factors,dim=-1)*F.normalize(self.queries,dim=-1)[None,None]).sum(-1).softmax(1)
        slots=(factors*att[...,None]).sum(1).flatten(1)
        local=self.local(u)
        mil=torch.logsumexp(local,dim=1)-math.log(T)
        evidence=.55*mil+.45*self.global_head(torch.cat([u.mean(1),u.amax(1),slots],-1))
        return evidence,local
def pair(net,x,m,d,shared=True,kind="original"):
    x,m=transform(x,m,kind,shared,net.mode)
    w,h=net(x.reshape(-1,T,K,2),m.reshape(-1,T,K),d.reshape(-1))
    return w.reshape(len(x),2,-1),h.reshape(len(x),2,T,-1)
def matrix(w,z):
    return F.normalize(w-w.mean(-1,keepdim=True),dim=-1)@z.transpose(1,2)
@torch.inference_mode()
def infer(net,ds,shared=True,kind="original"):
    net.eval();x,m,d=ds[:3];out=[]
    for a0,b0,c0 in zip(x.split(24),m.split(24),d.split(24)):out.append(pair(net,a0,b0,c0,shared,kind)[0])
    return torch.cat(out)
def measure(ev,post,y,z,sup):
    s=matrix(ev,z);q=old.evaluate_matrix(s,ev,y,sup)
    # Contrast uses evidence; free top5 uses calibrated posterior. No answer candidates to the predictor.
    top=post.topk(5,dim=-1).indices;q["top5_hits"]=y.gather(-1,top).sum(-1)
    return s,q,old.totals(q,sup),top

def calibrate(net,ev,y,z,sup):
    # Posterior prior strength and evidence temperature selected on CAL by free top5 only.
    hist=[];best=None
    for g in (0.,.5,1.,1.5):
        for t in (.25,.5,1.,2.,4.):
            post=g*net.prior+t*ev
            val=float(y.gather(-1,post.topk(5,dim=-1).indices).sum(-1).mean())
            key=(val,-abs(g-1),-abs(t-1))
            hist.append({"prior_weight":g,"evidence_weight":t,"top5_hits":val})
            if best is None or key>best[0]:best=(key,g,t)
    return {"prior_weight":best[1],"evidence_weight":best[2],"history":hist}
def posterior(net,ev,cal):return cal["prior_weight"]*net.prior+cal["evidence_weight"]*ev
def fit(mode,tr,pp,cal,prior,pw,warm):
    x,m,d,y,z=tr;px,pm,pd,py,pz,ps=pp;torch.manual_seed(S);net=Atlas(len(prior),mode,prior)
    # Warm start exact T31 input and two temporal layers from the same FIT, then train all parameters.
    net.input.load_state_dict(warm.input.state_dict());net.conv.load_state_dict(warm.conv.state_dict());net.norm.load_state_dict(warm.norm.state_dict())
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.004)
    valid=torch.where(y.any(-1))[0];pid=torch.where(ps)[0];assert len(pid)>=100
    hist=[];best=None
    for ep in range(EP):
        net.train();pperm=pid[torch.randperm(len(pid))]
        for bi,i in enumerate(valid[torch.randperm(len(valid))].split(BS)):
            ev,local=net(x[i],m[i],d[i]);yy=y[i];tar=z[i]
            # Positive weighting offset cancels the analytical class-prior distortion.
            # Residual evidence should add to the empirical FIT logit, not learn the marginal again.
            logits=prior+ev+pw.log()
            loss=F.binary_cross_entropy_with_logits(logits,yy,pos_weight=pw)
            norm=F.normalize(ev-ev.mean(-1,keepdim=True),dim=-1)
            sim=norm@tar.T/.11;same=tar@tar.T>=.90
            ii=torch.arange(len(i));same[ii,ii]=True
            def multi(l,p):return (torch.logsumexp(l,-1)-torch.logsumexp(l.masked_fill(~p,-1e9),-1)).mean()
            loss=loss+.35*(multi(sim,same)+multi(sim.T,same.T))/2
            j=pperm[(torch.arange(16)+16*bi)%len(pperm)]
            ew,loc=pair(net,px[j],pm[j],pd[j],(bi+ep)%2==0)
            yd=py[j];diff=yd[:,0]-yd[:,1];mask=diff!=0
            rank=(F.softplus(-diff*(ew[:,0]-ew[:,1]))*mask).sum()/mask.sum().clamp_min(1)
            s=matrix(ew,pz[j]);aa,bb,cc,dd=s[:,0,0],s[:,0,1],s[:,1,0],s[:,1,1]
            margins=torch.stack([aa-bb,aa-cc,dd-bb,dd-cc],-1)
            loss=loss+.35*rank+.40*F.softplus((.025-margins)/.09).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        ev=infer(net,cal,True);es=infer(net,cal,False);c=calibrate(net,es,cal[3],cal[4],cal[5])
        _,__,r,___=measure(ev,posterior(net,ev,c),*cal[3:])
        _,__,rs,___=measure(es,posterior(net,es,c),*cal[3:])
        r["single_strict"]=rs["strict"];r["single_top5"]=rs["top5_hits_per_clip"];r["calibration"]={k:v for k,v in c.items() if k!="history"};hist.append(r)
        key=(r["strict"]+rs["strict"],r["strict"],r["lexical_both"],r["single_top5"])
        if best is None or key>best[0]:best=(key,{k:v.detach().clone() for k,v in net.state_dict().items()},ep+1,c)
        if (ep+1)%3==0:print("T34_TRAIN",mode,ep+1,r["strict"],rs["strict"],rs["top5_hits_per_clip"],flush=True)
    net.load_state_dict(best[1]);net.eval();calib=best[3];save_file(net.state_dict(),str(P/(mode+".safetensors")))
    print("T34_FROZEN",mode,best[2],hist[best[2]-1],flush=True)
    return net,calib,{"epoch":best[2],"history":hist,"calibration":calib,"sha256":sha(P/(mode+".safetensors"))}
def evaluate(stage,models,calibs,rows,ds,prior,warm):
    x,m,d,y,z,sup=ds;out={};base={}
    for mode,net in models.items():
        for label,shared,kind in [(mode,True,"original"),(mode+"_single",False,"original")]+([(mode+"_"+tr,True,tr) for tr in ("zero","static","shuffle","reverse")] if mode=="continuous" else []):
            ev=infer(net,ds,shared,kind);out[label]=(ev,posterior(net,ev,calibs[mode]))
    for mode,net in warm.items():
        for suffix,shared in (("",True),("_single",False)):
            s,w,_=b.infer(net,ds,shared)
            # Preserve published T31 retrieval head, not a new surrogate.
            base["T31_"+mode+suffix]=(s,w,old.evaluate_matrix(s,w,y,sup))
    zeros=torch.zeros_like(y);out["frequency"]=(zeros,prior[None,None].expand_as(y))
    results={};det=[{"receipt":r["receipt"],"support":bool(sup[i]),"reference_indices":[torch.where(y[i,j].bool())[0].tolist() for j in (0,1)],"metrics":{}} for i,r in enumerate(rows)]
    for name,(ev,post) in out.items():
        s,me,tot,top=measure(ev,post,y,z,sup);results[name]=tot
        for i,r in enumerate(rows):
            rr={"matrix":s[i].tolist(),"strict":bool(me["strict"][i]),"assigned":bool(me["assigned"][i]),"lexical_accuracy":float(me["lexical_accuracy"][i]),"lexical_both":bool(me["lexical_both"][i]),"top5":top[i].tolist(),"top5_hits":me["top5_hits"][i].tolist()}
            if "target" in r["receipt"]:
                t=VOCAB.index(r["receipt"]["target"]);rr["target_margin"]=float(ev[i,0,t]-ev[i,1,t])
            det[i]["metrics"][name]=rr
    for name,(s,w,me) in base.items():
        results[name]=old.totals(me,sup);top=w.topk(5,dim=-1).indices
        for i,r in enumerate(rows):
            rr={"matrix":s[i].tolist(),"strict":bool(me["strict"][i]),"assigned":bool(me["assigned"][i]),"lexical_accuracy":float(me["lexical_accuracy"][i]),"lexical_both":bool(me["lexical_both"][i]),"top5":top[i].tolist(),"top5_hits":me["top5_hits"][i].tolist()}
            if "target" in r["receipt"]:
                t=VOCAB.index(r["receipt"]["target"]);rr["target_margin"]=float(w[i,0,t]-w[i,1,t])
            det[i]["metrics"][name]=rr
    assert torch.allclose(out["continuous_zero"][0][:,0],out["continuous_zero"][0][:,1],atol=EPS,rtol=0)
    with torch.inference_mode():
        q,_=pair(models["bag"],x[:8],m[:8],d[:8],True);r,_=pair(models["bag"],x[:8],m[:8],d[:8],True,"reverse")
        assert torch.allclose(q,r,atol=3e-5,rtol=1e-5)
        xx=x[:8].clone();mm=m[:8];xx[~mm]=999.;q,_=pair(models["continuous"],x[:8],mm,d[:8],True);r,_=pair(models["continuous"],xx,mm,d[:8],True)
        assert torch.equal(q,r)
    if stage=="recurrence":
        terms=collections.defaultdict(list)
        for i,r in enumerate(rows):terms[r["receipt"]["target"]].append(i)
        for k,v in results.items():
            vals=[r["metrics"][k]["target_margin"] for r in det];complete=[ls for ls in terms.values() if len(ls)==2]
            v.update(target_pairs_correct=sum(x>EPS for x in vals),complete_terms=len(complete),target_both_recordings=sum(all(vals[i]>EPS for i in ls) for ls in complete))
    report={"stage":stage,"admitted_pairs":len(rows),"episodes":len({r["receipt"]["episode"] for r in rows}),"metrics":results,"checks":3,"rows":det}
    dump(stage+"_report.json",report);print("T34_RESULTS",stage,json.dumps({k:v for k,v in report.items() if k!="rows"}),flush=True)
    return report
def main():
    global VOCAB,IDF
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    p=read(PRE/"protocol.json");f=read(PRE/"frozen.json");q=read(P32/"protocol.json")
    assert sha(PRE/"protocol.json")==f["protocol_sha256"] and sha(PRE/"vocab.json")==f["vocabulary_sha256"] and sha(PRE/"frozen.json")==q["T31_frozen_sha256"]
    v=read(PRE/"vocab.json");VOCAB=v["words"];IDF=np.array(v["idf"],np.float32)
    warm={}
    for mode in ("units","bag","nuisance"):
        w=PRE/(mode+".safetensors");assert sha(w)==f["weights"][mode];n=b.UnitNet(len(VOCAB),mode);n.load_state_dict(load_file(str(w)),strict=True);warm[mode]=n.eval()
    # Verify the warm-start and forward/backward tensor contract before any bulk acquisition.
    for mode in MODES:
        src=warm["units" if mode=="continuous" else mode];probe=Atlas(len(VOCAB),mode,torch.zeros(len(VOCAB)))
        probe.input.load_state_dict(src.input.state_dict());probe.conv.load_state_dict(src.conv.state_dict());probe.norm.load_state_dict(src.norm.state_dict())
        xx=torch.zeros(2,T,K,2);mm=torch.ones(2,T,K,dtype=torch.bool);dd=torch.ones(2)
        ev,local=probe(xx,mm,dd);assert ev.shape==(2,len(VOCAB)) and local.shape==(2,T,len(VOCAB)) and torch.isfinite(ev).all()
        ev.square().mean().backward();assert probe.factor.weight.grad is not None
    print("T34_SMOKE passed all three warm starts and gradient contracts",flush=True)
    raw=data.get(data.SOURCE["lsat"]["annotations"],24*1024*1024);assert hashlib.sha256(raw).hexdigest()==old.ANNOT_SHA
    rows=data.read_t(raw);by={r["id"]:entry for r in rows if r["split"] in ("train","dev") and (entry:=old.eligible(r)) is not None}
    fit_recs={r["id"]:r for r in read(PRE/"fit_acquisition.json") if r["status"]=="admitted"};assert len(fit_recs)==f["fit_admitted"]
    train=[by[i] for i in sorted(fit_recs)];assert all(r["split"]=="train" and r["video_ref"] not in p["calibration_episodes"] for r in train)
    cp=a.plans_from(p["cal_plans"],by);dp=a.plans_from(p["dev_plans"],by);rp=a.plans_from(q["recurrence_plans"],by)
    fp=b.original_plans(list(by.values()))[1]["fit"]
    proto={"revision":old.REV,"annotation_sha256":old.ANNOT_SHA,"T31_frozen_sha256":sha(PRE/"frozen.json"),"seed":S,"epochs":EP,"fit_count":len(train),"cal_plans":p["cal_plans"],"dev_plans":p["dev_plans"],"recurrence_plans":q["recurrence_plans"],"modes":list(MODES),"architecture":"four continuous 24d factors each instant, contextual composition, local MIL, explicit FIT log-odds prior, balanced positive-weight offset; no hard codes","selection":"CAL only: shared+single strict sum, shared strict, lexical both, single top5; posterior weights selected by CAL single top5","scope":"attempt every admitted T31 FIT; no substitution; retry missing poses twice, reject unresolved and require >=98% original FIT. All retained SHA-256 must match. T31 warm start then fine-tune all weights. No TEST acquisition or evaluation; previously used DEV and recurrence are diagnostics, weak subtitle lexical occurrence not verified meaning."}
    dump("protocol.json",proto)
    ft,good=acquire_fit(train,fit_recs);y,z=b.targets(good,VOCAB,IDF);prior=torch.logit(y.mean(0).clamp(.001,.999));pw=torch.sqrt((len(y)-y.sum(0))/y.sum(0).clamp_min(1)).clamp(1,10)
    assert np.all(y.sum(0).numpy()<=np.array(v["df"],np.float32))
    if len(good)==len(train):assert np.array_equal(y.sum(0).numpy(),np.array(v["df"],np.float32))
    pp,n=b.fit_pairs(fp,*ft,good,VOCAB,IDF);assert n>=350
    ca,_=old.acquire(cp,"cal");cd=old.pack(ca,VOCAB,IDF);assert len(ca)==72
    tr=(*ft,y,z);models={};calibs={};hist={}
    print("T34_TRAIN_COUNTS",len(good),n,len(ca),len(VOCAB),flush=True)
    for mode in MODES:models[mode],calibs[mode],hist[mode]=fit(mode,tr,pp,cd,prior,pw,warm["units" if mode=="continuous" else mode])
    freeze={"protocol_sha256":sha(P/"protocol.json"),"T31_vocabulary_sha256":f["vocabulary_sha256"],"fit_count":len(good),"fit_pairs":n,"models":hist}
    dump("frozen.json",freeze);dump("vocab.json",v)
    evaluate("cal",models,calibs,ca,cd,prior,warm)
    for stage,pl,source in (("dev",dp,PRE),("recurrence",rp,P32)):
        rr,_=old.acquire(pl,stage)
        ref={tuple(x["id"] for x in r["members"]):r for r in read(source/(stage+"_acquisition.json")) if r["status"]=="admitted"}
        assert len(rr)==len(ref)
        for r in rr:
            a0=r["receipt"];assert a0["files"]==ref[tuple(x["id"] for x in a0["members"])]["files"]
        evaluate(stage,models,calibs,rr,old.pack(rr,VOCAB,IDF),prior,warm)
    assert all(sha(P/(k+".safetensors"))==r["sha256"] for k,r in hist.items());print("T34_COMPLETE",flush=True)
if __name__=="__main__":main()
