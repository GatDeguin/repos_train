"""T33: jointly learned discrete visual units with weak inter-recording recurrence.
Train on the exact T32 subset of T31 TRAIN (1024 clips), identical calibration
and DEV panels, plus a new metadata-selected recurrence panel if available.
No bypass around hard codes. No TEST use. No sign/word equivalence presumed.
"""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections,hashlib,json,math,pathlib,time,random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import t32_bottleneck as a
from t32_bottleneck import old,b,data
P=pathlib.Path("audit_t33");P.mkdir(exist_ok=True);old.P=P;a.P=P
P31=pathlib.Path("t31_frozen");P32=pathlib.Path("t32_frozen")
T,K=b.T,b.K
D=48;C=96;SEED=331202;EPOCHS=18;BATCH=48
MODES=("recur","no_recur","bag","nuisance")
EPS=old.EPS
def dump(n,o):(P/n).write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding="utf-8")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def feature(x,m,d,mode,shared=False,transform="original"):
    if shared and x.ndim==5 and mode!="nuisance":
        c=m[:,0]&m[:,1];m=c[:,None].expand_as(m)
    shape=x.shape[:-3];x=x.reshape(-1,T,K,2);m=m.reshape(-1,T,K);d=d.reshape(-1)
    x=torch.where(m[...,None],x,torch.zeros_like(x))
    if transform=="zero" or mode=="nuisance":x=torch.zeros_like(x)
    if transform=="static":
        mu=x.sum(1,keepdim=True)/m.sum(1,keepdim=True)[...,None].clamp_min(1)
        x=mu.expand_as(x)*m[...,None]
    if transform=="reverse":x=x.flip(1);m=m.flip(1)
    if transform=="shuffle":
        x=x.clone();rng=np.random.default_rng(SEED+17)
        for i in range(len(x)):
            g=collections.defaultdict(list)
            for j in range(T):g[m[i,j].numpy().tobytes()].append(j)
            for ids in g.values():x[i,ids]=x[i,rng.permutation(ids).tolist()].clone()
    # Wrist-relative hand geometry and local face geometry. No absolute z.
    l=x.clone();lm=m.clone()
    for i,j in ((33,54),(54,75),(75,K)):
        l[:,:,i:j]=x[:,:,i:j]-x[:,:,i:i+1];lm[:,:,i:j]=m[:,:,i:j]&m[:,:,i:i+1]
    l=l*lm[...,None];v=[];vm=[]
    for lag in (1,4):
        dx=torch.zeros_like(x);dm=torch.zeros_like(m)
        if mode!="bag":
            dm[:,lag:]=m[:,lag:]&m[:,:-lag]
            dx[:,lag:]=(x[:,lag:]-x[:,:-lag])*dm[:,lag:,:,None]
        v.append(dx);vm.append(dm)
    dur=torch.log(d.clamp_min(.1))[:,None,None].expand(-1,T,1) if mode=="nuisance" else torch.zeros((len(x),T,1))
    f=torch.cat([x.flatten(2),l.flatten(2),v[0].flatten(2),v[1].flatten(2),m.float(),lm.float(),vm[0].float(),vm[1].float(),dur],-1)
    return f.reshape(*shape,T,-1)

class Net(nn.Module):
    def __init__(self,nw,mode):
        super().__init__();self.mode=mode
        self.inp=nn.Linear(12*K+1,D)
        self.pre=nn.ModuleList([nn.Conv1d(D,D,5,padding=2),nn.Conv1d(D,D,3,padding=2,dilation=2)])
        self.norm=nn.ModuleList([nn.LayerNorm(D),nn.LayerNorm(D)])
        self.codes=nn.Parameter(torch.randn(C,D)*.15)
        self.post=nn.Conv1d(D,D,3,padding=1);self.post_norm=nn.LayerNorm(D)
        self.prototypes=nn.Parameter(torch.randn(nw,2,D)*.15)
        self.global_word=nn.Sequential(nn.Linear(2*D+C,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,nw))
        self.bias=nn.Parameter(torch.zeros(nw))
        self.nw=nw
    def conv(self,c,x):
        z=x.transpose(1,2)
        return (F.conv1d(z,c.weight.sum(-1,keepdim=True),c.bias) if self.mode=="bag" else c(z)).transpose(1,2)
    def encode(self,f):
        h=F.gelu(self.inp(f))
        for c,n in zip(self.pre,self.norm):h=n(h+F.gelu(self.conv(c,h)))
        return F.normalize(h,dim=-1)
    def discrete(self,f):
        z=self.encode(f);book=F.normalize(self.codes,dim=-1)
        sim=z@book.T;p=(sim/.12).softmax(-1);ids=p.argmax(-1);hard=F.one_hot(ids,C).float()
        # Numerically exactly one-hot on forward pass; soft gradient on backward pass.
        q=hard+(p-p.detach())
        u=q@book
        h=self.post_norm(u+F.gelu(self.conv(self.post,u)))
        return h,q,p,z,u
    def forward(self,f,term=None):
        h,q,p,z,u=self.discrete(f);h=F.dropout(h,.08,training=self.training);hh=F.normalize(h,dim=-1);proto=F.normalize(self.prototypes,dim=-1)
        g=self.global_word(torch.cat([h.mean(1),h.amax(1),q.mean(1)],-1))
        if term is not None:
            v=torch.logsumexp(torch.einsum("btd,bkd->btk",hh,proto[term])*8,dim=-1)-math.log(2)
            w=(torch.logsumexp(v,dim=1)-math.log(T))*.6+.4*g.gather(1,term[:,None]).squeeze(1)+self.bias[term]
            # Evidence code distribution, not a word-specific rule or alignment.
            attention=(v/.7).softmax(-1)
            ev=F.normalize((attention[...,None]*q).sum(1),dim=-1)
            return w,ev
        v=torch.logsumexp(torch.einsum("btd,wkd->btwk",hh,proto)*8,dim=-1)-math.log(2)
        w=.6*(torch.logsumexp(v,dim=1)-math.log(T))+.4*g+self.bias
        # Entropy of the mean hard assignments has ST gradient.
        mass=q.mean((0,1)).clamp_min(1e-6);bal=(mass*(mass.log()+math.log(C))).sum()
        conf=-(p*p.clamp_min(1e-8).log()).sum(-1).mean()
        commit=(z-u.detach()).square().sum(-1).mean()
        cover=(z.detach()-u).square().sum(-1).mean()
        return w,q,.12*bal+.012*conf+.035*(commit+cover)
    @torch.no_grad()
    def initialize_book(self,f):
        z=self.encode(f).reshape(-1,D)
        rng=torch.Generator().manual_seed(SEED+1);ix=torch.randperm(len(z),generator=rng)[:min(8000,len(z))];z=z[ix]
        cent=z[torch.randperm(len(z),generator=rng)[:C]].clone()
        for i in range(8):
            q=F.one_hot((z@cent.T).argmax(-1),C).float();mass=q.sum(0);new=F.normalize(q.T@z,dim=-1);cent=torch.where((mass>0)[:,None],new,cent)
        self.codes.copy_(cent)

def quads(pairs,rows,y):
    # Index positive/negative caption occurrences of the same term across recordings.
    by=collections.defaultdict(lambda:collections.defaultdict(list))
    for k,r in enumerate(rows):
        ep=r["receipt"]["episode"]
        for side in (0,1):
            for w in torch.where((y[k,side]>0)&(y[k,1-side]==0))[0].tolist():
                by[w][ep].append((k,side))
    rng=random.Random(SEED+2);out=[]
    for w,g in sorted(by.items()):
        ep=sorted(g)
        if len(ep)<2:continue
        seen=set()
        for _ in range(min(12,3*len(ep))):
            a,bb=sorted(rng.sample(ep,2));u,s=rng.choice(g[a]);v,t=rng.choice(g[bb]);seen.add((u,s,v,t,w))
        out.extend(sorted(seen))
    return torch.tensor(out,dtype=torch.long).reshape(-1,5)
def score(w,z):return F.normalize(w-w.mean(-1,keepdim=True),dim=-1)@z.transpose(1,2)
@torch.inference_mode()
def pred(net,f):
    net.eval();shape=f.shape[:-2];ff=f.reshape(-1,*f.shape[-2:]);w=[];hist=[]
    for a0 in ff.split(48):
        a1,q,_=net(a0);w.append(a1);hist.append(q.argmax(-1))
    return torch.cat(w).reshape(*shape,-1),torch.cat(hist).reshape(*shape,T)
def measure(w,y,z,sup):
    s=score(w,z);me=old.evaluate_matrix(s,w,y,sup);return s,me,old.totals(me,sup)
def quad_flags(w,qt):
    if len(qt)==0:return torch.zeros(0,dtype=torch.bool)
    a,sa,b0,sb,t=qt.T
    return (w[a,sa,t]-w[a,1-sa,t]>EPS)&(w[b0,sb,t]-w[b0,1-sb,t]>EPS)

def train(mode,xf,px,cf0,y,py,cy,cz,sup,qt,cqt,pw):
    torch.manual_seed(SEED);net=Net(y.shape[-1],mode)
    net.initialize_book(xf[:min(192,len(xf))])
    # Calibrate output prior initially from FIT; learned end-to-end thereafter.
    with torch.no_grad():net.bias.copy_(torch.logit(y.mean(0).clamp(.005,.995)))
    opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.003)
    hist=[];best=None
    for ep in range(EPOCHS):
        net.train();pi=torch.randperm(len(px));qi=torch.randperm(len(qt))
        for bi,ids in enumerate(torch.randperm(len(xf)).split(BATCH)):
            w,q,reg=net(xf[ids]);yy=y[ids]
            loss=F.binary_cross_entropy_with_logits(w,yy,pos_weight=pw)+reg
            j=pi[(torch.arange(12)+12*bi)%len(pi)]
            v,qq,reg2=net(px[j].flatten(0,1));v=v.reshape(len(j),2,-1)
            yy=py[j];diff=yy[:,0]-yy[:,1];mask=diff!=0
            p_loss=(F.softplus(-diff*(v[:,0]-v[:,1]))*mask).sum()/mask.sum().clamp_min(1)
            # Direct text retrieval using the same learned output. No separate bypass head.
            zz=F.normalize(yy*IDF,dim=-1);S=score(v,zz);aa,bb,cc,dd=S[:,0,0],S[:,0,1],S[:,1,0],S[:,1,1]
            margins=torch.stack([aa-bb,aa-cc,dd-bb,dd-cc],-1)
            loss=loss+.35*p_loss+.25*F.softplus((.025-margins)/.10).mean()+.3*reg2
            # Same number of forwards and sampled quads in both visual arms.
            rr=qt[qi[(torch.arange(16)+16*bi)%len(qi)]]
            u,us,vv,vs,t=rr.T
            xx=torch.stack([px[u,us],px[u,1-us],px[vv,vs],px[vv,1-vs]],1)
            ww,ev=net(xx.flatten(0,1),t[:,None].expand(-1,4).flatten());ww=ww.reshape(-1,4);ev=ev.reshape(-1,4,C)
            e0,e1,e2,e3=ev.unbind(1)
            ac=(e0*e2).sum(-1);ad=(e0*e3).sum(-1);bc=(e1*e2).sum(-1)
            rec=(F.softplus((ad-ac+.08)/.20)+F.softplus((bc-ac+.08)/.20)).mean()
            rec=rec+.5*(F.softplus(ww[:,1]-ww[:,0])+F.softplus(ww[:,3]-ww[:,2])).mean()
            if mode!="no_recur":loss=loss+.20*rec
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        cw,ids=pred(net,cf0);_,_,s=measure(cw,cy,cz,sup);s["recurrence_both"]=int(quad_flags(cw,cqt).sum());s["recurrence_total"]=len(cqt)
        cnt=torch.bincount(ids.flatten(),minlength=C).float();prob=cnt[cnt>0]/cnt.sum();s["active_codes"]=int((cnt>0).sum());s["effective_codes"]=float(torch.exp(-(prob*prob.log()).sum()))
        hist.append(s)
        # Choose solely on CAL, penalizing neither class-specific words nor codes.
        key=(s["strict"],s["recurrence_both"],s["assigned"],s["top5_hits_per_clip"])
        if best is None or key>best[0]:best=(key,{k:v.detach().clone() for k,v in net.state_dict().items()},ep+1)
        if (ep+1)%3==0:print("T33 FIT",mode,ep+1,s["strict"],s["recurrence_both"],s["active_codes"],flush=True)
    net.load_state_dict(best[1]);net.eval();save_file(net.state_dict(),str(P/(mode+".safetensors")))
    print("T33 FROZEN",mode,best[2],hist[best[2]-1],flush=True)
    return net,{"epoch":best[2],"history":hist,"sha256":sha(P/(mode+".safetensors"))}

def evaluate(stage,models,rows,ds,prior):
    x,m,d,y,z,sup=ds;outs={};usage={}
    for name,n in models.items():
        f=feature(x,m,d,name,True);w,ids=pred(n,f);outs[name]=w
        cnt=torch.bincount(ids.flatten(),minlength=C).float();p=cnt[cnt>0]/cnt.sum()
        usage[name]={"active":int((cnt>0).sum()),"effective":float(torch.exp(-(p*p.log()).sum())),"counts":cnt.int().tolist()}
        if name!="nuisance":outs[name+"_single"]=pred(n,feature(x,m,d,name,False))[0]
    for tr in ("zero","shuffle","static","reverse"):
        outs["recur_"+tr]=pred(models["recur"],feature(x,m,d,"recur",True,tr))[0]
    outs["frequency"]=prior[None,None].expand_as(y)
    # Identical support must tie after erasing geometry. Bag must be invariant to reversal.
    assert torch.allclose(outs["recur_zero"][:,0],outs["recur_zero"][:,1],atol=EPS,rtol=0)
    ww,_=pred(models["bag"],feature(x[:8],m[:8],d[:8],"bag",True,"reverse"))
    assert torch.allclose(ww,outs["bag"][:8],atol=2e-5,rtol=1e-5)
    q=quads(None,rows,y);metrics={};details=[{"receipt":r["receipt"],"support":bool(sup[i]),"reference_indices":[torch.where(y[i,j].bool())[0].tolist() for j in (0,1)],"metrics":{}} for i,r in enumerate(rows)]
    terms=collections.defaultdict(list)
    for i,r in enumerate(rows):
        if "target" in r["receipt"]:terms[r["receipt"]["target"]].append(i)
    for k,w in outs.items():
        s,me,z0=measure(w,y,z,sup);z0["recurrence_quads"]=len(q);z0["recurrence_both"]=int(quad_flags(w,q).sum())
        target={}
        for i,r in enumerate(rows):
            p={"matrix":s[i].tolist(),"strict":bool(me["strict"][i]),"assigned":bool(me["assigned"][i]),"lexical_accuracy":float(me["lexical_accuracy"][i]),"lexical_both":bool(me["lexical_both"][i]),"top5":w[i].topk(5,dim=-1).indices.tolist(),"top5_hits":me["top5_hits"][i].tolist()}
            if "target" in r["receipt"]:
                j=VOCAB.index(r["receipt"]["target"]);p["target_margin"]=float(w[i,0,j]-w[i,1,j]);target[i]=p["target_margin"]
            details[i]["metrics"][k]=p
        if target:
            complete=[v for v in terms.values() if len(v)==2]
            z0["target_correct"]=sum(v>EPS for v in target.values());z0["complete_terms"]=len(complete);z0["target_both_recordings"]=sum(all(target[i]>EPS for i in v) for v in complete)
        metrics[k]=z0
    obj={"stage":stage,"admitted_pairs":len(rows),"episodes":len({r["receipt"]["episode"] for r in rows}),"metrics":metrics,"codebook_usage":usage,"rows":details}
    dump(stage+"_report.json",obj);print("T33_RESULTS",stage,json.dumps({k:v for k,v in obj.items() if k not in ("rows","codebook_usage")}),flush=True)
    return obj
VOCAB=[];IDF=None
def main():
    global VOCAB,IDF
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    f31=read(P31/"frozen.json");p31=read(P31/"protocol.json");p32=read(P32/"protocol.json");f32=read(P32/"frozen.json")
    assert sha(P31/"protocol.json")==f31["protocol_sha256"] and sha(P31/"vocab.json")==f31["vocabulary_sha256"]
    assert sha(P32/"protocol.json")==f32["protocol_sha256"] and sha(P31/"frozen.json")==p32["T31_frozen_sha256"]
    vocab=read(P31/"vocab.json");VOCAB=vocab["words"];IDF=torch.tensor(vocab["idf"],dtype=torch.float32)
    raw=data.get(data.SOURCE["lsat"]["annotations"],24*1024*1024);assert hashlib.sha256(raw).hexdigest()==old.ANNOT_SHA
    rs=data.read_t(raw);by={r["id"]:q for r in rs if r["split"] in ("train","dev") and (q:=old.eligible(r)) is not None}
    cp=a.plans_from(p32["cal_plans"],by);dp=a.plans_from(p32["dev_plans"],by);rp=a.plans_from(p32["recurrence_plans"],by);hp=a.plans_from(p31["hard_plans"],by)
    full={r["id"]:r for r in read(P31/"fit_acquisition.json") if r["status"]=="admitted"}
    sample=[by[i] for i in p32["fit_ids"]];assert len(sample)==1024 and len(set(p32["fit_ids"]))==1024
    assert all(r["id"] in full and r["split"]=="train" and r["video_ref"] not in p31["calibration_episodes"] for r in sample)
    # Additional prospective recurrence panel excludes all earlier planned DEV intervals.
    newp,newmeta=a.make_recur([r for r in by.values() if r["split"]=="dev"],dp+hp+rp,[by[i] for i in full],VOCAB)
    proto={"revision":old.REV,"annotation_sha256":old.ANNOT_SHA,"T31_frozen_sha256":sha(P31/"frozen.json"),"T32_frozen_sha256":sha(P32/"frozen.json"),"seed":SEED,"epochs":EPOCHS,"codes":C,"width":D,"fit_ids":p32["fit_ids"],"cal_plans":p32["cal_plans"],"dev_plans":p32["dev_plans"],"recurrence_plans":p32["recurrence_plans"],"new_recurrence_plans":[old.plan(p) for p in newp],"new_recurrence_meta":newmeta,"modes":list(MODES),"scope":"joint hard quantization of 104 anatomical points; no original geometry or source captions exported; weak lexical occurrence only; no TEST; previous DEV panels diagnostic","selection":"CAL strict then recurrence both then assignment then top5; freeze before any DEV geometry","fit_budget":"exact same 1024 TRAIN clip IDs as T32; no_recur identical architecture and initial state, no recurrence loss; bag removes time deltas and temporal convolution; nuisance no geometry"}
    dump("protocol.json",proto);print("T33_PLAN",len(sample),newmeta,flush=True)
    ft,good=a.acquire_fit(sample,full);assert len(good)==len(sample)
    # Same pair seed as T32; build all training pair receipts with common support.
    tp=old.pair_select(good,220,a.SEED+10,set());ix={r["id"]:i for i,r in enumerate(good)};tr=[]
    for pp in tp:
        ii=[ix[r["id"]] for r in pp["members"]];cm=ft[1][ii[0]]&ft[1][ii[1]]
        if cm[:,33:75].float().mean()<.18 or cm[:,33:75].any(-1).float().mean()<.5:continue
        tr.append({"x":ft[0][ii].numpy(),"m":ft[1][ii].numpy(),"d":ft[2][ii].numpy(),"words":[r["words"] for r in pp["members"]],"receipt":old.plan(pp)})
    pd=old.pack(tr,VOCAB,IDF.numpy());qt=quads(None,tr,pd[3]);assert len(qt)>=100
    ca,_=old.acquire(cp,"cal");cd=old.pack(ca,VOCAB,IDF.numpy());cqt=quads(None,ca,cd[3]);assert len(ca)>=60
    y,z=b.targets(good,VOCAB,IDF.numpy());prior=y.mean(0);pw=torch.sqrt((len(y)-y.sum(0))/y.sum(0).clamp_min(1)).clamp(1,10)
    dump("training_pairs.json",{"pairs":[r["receipt"] for r in tr],"train_quads":qt.tolist(),"cal_quads":cqt.tolist()})
    print("T33 TRAIN",len(good),len(tr),len(qt),len(cqt),flush=True)
    models={};hist={}
    for name in MODES:
        ff=feature(*ft,name);pf=feature(*pd[:3],name,True);cf0=feature(*cd[:3],name,True)
        models[name],hist[name]=train(name,ff,pf,cf0,y,pd[3],cd[3],cd[4],cd[5],qt,cqt,pw)
        del ff,pf,cf0
    frozen={"protocol_sha256":sha(P/"protocol.json"),"training_pairs_sha256":sha(P/"training_pairs.json"),"fit_admitted":len(good),"fit_pairs":len(tr),"train_quads":len(qt),"cal_quads":len(cqt),"models":hist}
    dump("frozen.json",frozen)
    # Direct proof that all prediction paths depend exclusively on hard code IDs:
    # zero gradients are not enough; verify the forward one-hot contract and no raw-state tensor enters post-quantization heads.
    with torch.inference_mode():
        h,q,p,z,u=models["recur"].discrete(feature(*[a0[:8] for a0 in ft],"recur"))
        assert torch.equal(q,F.one_hot(q.argmax(-1),C).float())
        assert torch.equal(u,q@F.normalize(models["recur"].codes,dim=-1))
    evaluate("cal",models,ca,cd,prior)
    for stage,plan0,prevfile in (("dev",dp,"dev_acquisition.json"),("recurrence",rp,"recurrence_acquisition.json"),("new_recurrence",newp,None)):
        if not plan0:continue
        rr,_=old.acquire(plan0,stage)
        if prevfile:
            oldr={tuple(x["id"] for x in r["members"]):r for r in read(P32/prevfile) if r["status"]=="admitted"}
            assert len(rr)==len(oldr)
            for r in rr:
                q=r["receipt"];assert q["files"]==oldr[tuple(x["id"] for x in q["members"])]["files"]
        if rr:evaluate(stage,models,rr,old.pack(rr,VOCAB,IDF.numpy()),prior)
    assert all(sha(P/(k+".safetensors"))==v["sha256"] for k,v in hist.items())
    print("T33_COMPLETE",flush=True)
if __name__=="__main__":main()
