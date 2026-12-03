"""T42 compact, independent monolingual pose-to-text Transformer reference.
Inspired by the published pose Transformer and public experimental configuration,
not a claimed exact reproduction. Only pinned natural LSA-T; no TEST acquisition.
Source poses and captions remain in private runner storage, never in audit.
"""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections,hashlib,io,json,math,pathlib,random,time,unicodedata
import numpy as np
import torch
import sentencepiece as spm
import sacrebleu
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
import t41_temporal_resolution as prev
from t41_temporal_resolution import old,data
P=pathlib.Path("audit_t42");P.mkdir(exist_ok=True)
prev.OUT=P;prev.CACHE=pathlib.Path("_t42_private_cache");prev.CACHE.mkdir(exist_ok=True)
P41=pathlib.Path("t41_frozen");P32=pathlib.Path("t32_frozen")
S=421202;EP=8;BS=24;D=128;K=104;FD=3*K+1;PAD=0;BOS=1;EOS=2;EPS=1e-6
MODES=("visual","bag","nuisance","language")
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def dump(n,o):(P/n).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clean(s):return " ".join(unicodedata.normalize("NFC",s.casefold()).split())
def pos(n,d):
    t=torch.arange(n,dtype=torch.float32)[:,None];f=torch.exp(-math.log(10000)*torch.arange(0,d,2)/d)
    x=torch.empty(n,d);x[:,0::2]=torch.sin(t*f);x[:,1::2]=torch.cos(t*f);return x
class Net(nn.Module):
    def __init__(self,v,mode):
        super().__init__();self.mode=mode
        self.src=nn.Sequential(nn.Linear(FD,128),nn.ReLU(),nn.Linear(128,D))
        self.emb=nn.Embedding(v,D,padding_idx=PAD)
        self.register_buffer("position",pos(2048,D),persistent=False)
        self.drop=nn.Dropout(.2)
        enc=nn.TransformerEncoderLayer(D,8,512,.2,batch_first=True,activation="relu")
        dec=nn.TransformerDecoderLayer(D,8,512,.2,batch_first=True,activation="relu")
        self.encoder=nn.TransformerEncoder(enc,4,enable_nested_tensor=False)
        self.decoder=nn.TransformerDecoder(dec,2);self.out=nn.Linear(D,v)
    def encode(self,x,valid):
        x=torch.where(valid[...,None],x,torch.zeros_like(x))
        h=self.src(x)
        if self.mode!="bag":h=h+self.position[None,:h.shape[1]]
        h=self.drop(h);return self.encoder(h,src_key_padding_mask=~valid)
    def decode(self,mem,valid,t):
        u=self.drop(self.emb(t)*math.sqrt(D)+self.position[None,:t.shape[1]])
        mask=torch.ones(len(t[0]),len(t[0]),dtype=torch.bool,device=t.device).triu(1)
        return self.out(self.decoder(u,mem,tgt_mask=mask,tgt_key_padding_mask=t==PAD,memory_key_padding_mask=~valid))
    def forward(self,x,valid,t):return self.decode(self.encode(x,valid),valid,t)
def smoke():
    torch.manual_seed(S);x=torch.randn(2,9,FD);valid=torch.tensor([[1]*9,[1]*5+[0]*4],dtype=torch.bool);t=torch.tensor([[1,4,5,6],[1,7,8,0]])
    net=Net(32,"visual").eval();y=net(x,valid,t)
    xp=x.clone();xp[~valid]=999.;assert torch.equal(y,net(xp,valid,t))
    tp=t.clone();tp[:,3]=9;assert torch.allclose(y[:,:3],net(x,valid,tp)[:,:3],atol=1e-6,rtol=1e-5)
    bag=Net(32,"bag").eval();assert torch.allclose(bag(x,valid,t),bag(x.flip(1),valid.flip(1),t),atol=5e-6,rtol=1e-5)
    net.train();loss=net(x,valid,t).square().mean();loss.backward();assert torch.isfinite(net.src[0].weight.grad).all()
    print("T42_PREFLIGHT_OK padding, future-token isolation, bag invariance, gradient",flush=True)
def make_tokenizer(texts):
    out=io.BytesIO()
    spm.SentencePieceTrainer.train(sentence_iterator=iter(texts),model_writer=out,model_type="bpe",vocab_size=1024,hard_vocab_limit=False,pad_id=PAD,bos_id=BOS,eos_id=EOS,unk_id=3,split_digits=True,normalization_rule_name="identity",shuffle_input_sentence=False,num_threads=1,max_sentence_length=16384)
    (P/"text.model").write_bytes(out.getvalue());return spm.SentencePieceProcessor(model_proto=out.getvalue())
def tokens(sp,text):return torch.tensor([BOS]+sp.encode(text,out_type=int)+[EOS],dtype=torch.long)
def view(receipts,kind):
    out={}
    for i,r in receipts.items():
        with np.load(prev.CACHE/(r["sha256"]+".npz"),allow_pickle=False) as q:x,m,fps,d=q["x"],q["mask"],float(q["fps"]),float(q["duration"])
        rng=411602+int(hashlib.sha256(i.encode()).hexdigest()[:8],16)
        # T41 interventions before feature construction, native physical sampling.
        f=prev.features(x,m,fps,d,kind=kind,seed=rng)
        ix=prev.sample_indices(len(x),fps,"physical16")
        # Reference point-wise pose embedding: xy, visibility, explicit duration.
        u=f[ix];v=np.concatenate([u[:,:2*K],u[:,8*K:9*K],u[:,-1:]],-1)
        assert v.shape==(len(ix),FD) and np.isfinite(v).all()
        out[i]=torch.from_numpy(v.copy())
    return out
def batch(src,ys,ids,targets=None,mode="visual"):
    q=[src[i] for i in ids] if mode!="language" else [torch.zeros(1,FD) for _ in ids]
    x=nn.utils.rnn.pad_sequence(q,batch_first=True);length=torch.tensor([len(a) for a in q]);valid=torch.arange(x.shape[1])[None]<length[:,None]
    y=nn.utils.rnn.pad_sequence([ys[i] for i in (targets if targets is not None else ids)],batch_first=True,padding_value=PAD)
    return x,valid,y
def nll_per(logits,y):
    tgt=y[:,1:];n=(tgt!=PAD).sum(1);v=logits.log_softmax(-1).gather(-1,tgt[...,None]).squeeze(-1)
    return -(v*(tgt!=PAD)).sum(1)/n.clamp_min(1),n
@torch.inference_mode()
def val_loss(net,src,ys,ids):
    net.eval();a=0.;n=0
    for i in range(0,len(ids),BS):
        x,m,y=batch(src,ys,ids[i:i+BS],mode=net.mode);loss,count=nll_per(net(x,m,y[:,:-1]),y);a+=float((loss*count).sum());n+=int(count.sum())
    return a/n
def schedules(ids,src):
    rng=np.random.default_rng(S);out=[]
    # Bucket within a randomly permuted chunk to avoid wasting CPU on padding.
    for ep in range(EP):
        sh=[ids[i] for i in rng.permutation(len(ids))];groups=[]
        for j in range(0,len(sh),BS*8):
            block=sorted(sh[j:j+BS*8],key=lambda i:len(src[i]))
            groups.extend(block[k:k+BS] for k in range(0,len(block),BS))
        out.append([groups[i] for i in rng.permutation(len(groups))])
    return out
def train(mode,src,cal,ys,cy,agenda,cids,vocab):
    torch.manual_seed(S);net=Net(vocab,mode);opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.004);best=None;hist=[]
    for ep,groups in enumerate(agenda,1):
        net.train();losses=[]
        for ids in groups:
            x,m,y=batch(src,ys,ids,mode=mode);lg=net(x,m,y[:,:-1])
            loss=F.cross_entropy(lg.flatten(0,1),y[:,1:].flatten(),ignore_index=PAD,label_smoothing=.05)
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        nll=val_loss(net,cal,cy,cids);hist.append({"epoch":ep,"train":float(np.mean(losses)),"cal_nll":nll})
        if best is None or nll<best[0]:best=(nll,{k:t.detach().clone() for k,t in net.state_dict().items()},ep)
        print("T42_EPOCH",mode,ep,hist[-1],flush=True)
    net.load_state_dict(best[1]);net.eval();save_file(net.state_dict(),str(P/(mode+".safetensors")))
    return net,{"epoch":best[2],"history":hist,"sha256":sha(P/(mode+".safetensors"))}
@torch.inference_mode()
def matrices(net,src,ys,pairs):
    net.eval();out=[]
    for j in range(0,len(pairs),8):
        vv=[];tt=[]
        for a,b in pairs[j:j+8]:vv.extend([a,a,b,b]);tt.extend([a,b,a,b])
        x,m,y=batch(src,ys,vv,tt,net.mode);nll,_=nll_per(net(x,m,y[:,:-1]),y);out.extend((-nll.reshape(-1,2,2)).tolist())
    return np.array(out)
def metric(mat):
    a,b,c,d=mat[:,0,0],mat[:,0,1],mat[:,1,0],mat[:,1,1];j=a+d-b-c
    return {"strict":int((np.minimum(a,d)>np.maximum(b,c)+EPS).sum()),"assigned":int((j>EPS).sum()),"ties":int((np.abs(j)<=EPS).sum()),"correct_diagonal_nll":float(-(a+d).mean()/2),"mean_joint":float(j.mean())}
@torch.inference_mode()
def generate(net,src,ys,ids,sp,maxlen,beam):
    net.eval();out={}
    for i in range(0,len(ids),12):
        ii=ids[i:i+12];x,valid,_=batch(src,ys,ii,mode=net.mode);mem=net.encode(x,valid)
        n,L,dd=mem.shape;v=sp.vocab_size()
        mem=mem[:,None].expand(-1,beam,-1,-1).reshape(n*beam,L,dd);valid=valid[:,None].expand(-1,beam,-1).reshape(n*beam,L)
        t=torch.full((n,beam,1),BOS,dtype=torch.long);score=torch.full((n,beam),-1e9);score[:,0]=0
        done=torch.zeros((n,beam),dtype=torch.bool);lens=torch.zeros((n,beam),dtype=torch.long)
        for step in range(maxlen):
            logits=net.decode(mem,valid,t.flatten(0,1))[:,-1];lp=logits.log_softmax(-1).reshape(n,beam,v);lp[:,:,PAD]=-1e9;lp[:,:,BOS]=-1e9
            lp=lp.masked_fill(done[...,None],-1e9);lp[:,:,EOS]=torch.where(done,torch.zeros_like(lp[:,:,EOS]),lp[:,:,EOS])
            nxt=score[:,:,None]+lp;ll=lens+(~done).long();normalized=nxt/(((5+ll.float())/6)**.6)[:,:,None]
            _,ix=normalized.flatten(1).topk(beam);p=ix//v;tok=ix%v;score=nxt.flatten(1).gather(1,ix);lens=ll.gather(1,p);done=done.gather(1,p)|(tok==EOS)
            t=torch.cat([t.gather(1,p[...,None].expand(-1,-1,t.shape[-1])),tok[...,None]],-1)
            if done.all():break
        best=(score/(((5+lens.float())/6)**.6)).argmax(1)
        for k,seq in zip(ii,t[torch.arange(n),best,1:].tolist()):
            ended=EOS in seq;seq=seq[:seq.index(EOS)] if ended else seq
            out[k]=(sp.decode(seq),ended)
    return out
def edit(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]+[0]*len(b)
        for j,y in enumerate(b,1):q[j]=min(q[j-1]+1,p[j]+1,p[j-1]+(x!=y))
        p=q
    return p[-1]
def eval_generation(g,refs):
    hyp=[g[i][0] for i in refs];ref=list(refs.values());rows=[]
    for i,s,r in zip(refs,hyp,ref):rows.append({"id":i,"pred_sha256":hashlib.sha256(s.encode()).hexdigest(),"ref_sha256":hashlib.sha256(r.encode()).hexdigest(),"edit":edit(s.split(),r.split()),"ref_words":len(r.split()),"generated_words":len(s.split()),"eos":g[i][1],"exact":s==r})
    m=sacrebleu.corpus_bleu(hyp,[ref],lowercase=True)
    return {"clips":len(rows),"wer":sum(r["edit"] for r in rows)/max(1,sum(r["ref_words"] for r in rows)),"bleu4":m.score,"bleu_counts":m.counts,"bleu_totals":m.totals,"ref_len":m.ref_len,"sys_len":m.sys_len,"distinct_predictions":len(set(hyp)),"exact":sum(r["exact"] for r in rows),"eos":sum(r["eos"] for r in rows),"rows":rows}
def main():
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True);smoke()
    fr=read(P41/"frozen.json");co=read(P41/"cohort.json");pr=read(P41/"protocol.json");p32=read(P32/"protocol.json")
    assert sha(P41/"cohort.json")==fr["cohort_sha256"] and sha(P41/"protocol.json")==fr["protocol_sha256"]
    raw=prev.DOWNLOADS.get(data.SOURCE["lsat"]["annotations"],24*1024*1024);assert hashlib.sha256(raw).hexdigest()==old.ANNOT_SHA
    rr=data.read_t(raw);by={r["id"]:q for r in rr if r["split"] in ("train","dev") and (q:=old.eligible(r)) is not None}
    expected={stage:{r["id"]:r for r in read(P41/(stage+"_acquisition.json")) if r["status"]=="admitted"} for stage in ("fit","cal","dev")}
    fit={i:expected["fit"][i] for i in p32["fit_ids"] if i in expected["fit"]};assert len(fit)>=1000
    cal=expected["cal"];dev=expected["dev"];assert len(cal)==144 and len(dev)==238
    assert not(set(fit)&set(cal) or set(fit)&set(dev) or set(cal)&set(dev))
    assert all(by[i]["split"]=="train" and by[i]["video_ref"] not in co["cal_episodes"] for i in fit)
    cp=[tuple(co["cal_ids"][i:i+2]) for i in range(0,144,2)];dp=[tuple(co["dev_ids"][i:i+2]) for i in range(0,238,2)]
    dump("protocol.json",{"name":"T42 independent monolingual pose Transformer reference, bounded direct pilot","paper":"10.18653/v1/2025.wslp-main.5","public_config_reference":"pedroodb/slt_models_tryout@f34b97b0d1a0ff8c88bad4a4c996dbc4c2b9bb3f:src/config/LSAT.json","deviations":"Independent implementation, 16Hz variable length, 104 xy landmarks with masks/duration, 128d, four encoder layers, two decoder layers, FF512, BPE1024, eight epochs, CAL token NLL rather than published schedule. Not an exact Signformer reproduction.","parent_T41":sha(P41/"frozen.json"),"fit_planned":sorted(fit),"cal_ids":co["cal_ids"],"dev_ids":co["dev_ids"],"annotation_sha256":old.ANNOT_SHA,"source_revision":old.REV,"seed":S,"epochs":EP,"batch":BS,"selection":"CAL NLL only; generation max from FIT quantile; greedy and beam 3 fixed","modes":MODES,"scope":"same T32 FIT subset intersected with T41 admitted FIT, no TEST use, direct original LSA-T, no source coordinates/full captions exported, historic DEV not blind"})
    ff=prev.acquire("fit",by,fit,False);cc=prev.acquire("cal",by,cal,True)
    src=view(ff,"original");cal_src=view(cc,"original");zero=view(ff,"zero");cal_zero=view(cc,"zero")
    fit_ids=sorted(ff);cids=co["cal_ids"];texts={i:clean(by[i]["text"]) for i in fit_ids};ct={i:clean(by[i]["text"]) for i in cids};sp=make_tokenizer(list(texts.values()))
    ys={i:tokens(sp,t) for i,t in texts.items()};cy={i:tokens(sp,t) for i,t in ct.items()}
    maxlen=min(192,max(24,int(np.quantile([len(t) for t in ys.values()],.995))+8));agenda=schedules(fit_ids,src);dump("schedules.json",agenda)
    models={};hist={}
    print("T42_COUNTS",len(ff),len(cc),sp.vocab_size(),maxlen,flush=True)
    for mode in MODES:
        s,c=(zero,cal_zero) if mode=="nuisance" else (src,cal_src)
        models[mode],hist[mode]=train(mode,s,c,ys,cy,agenda,cids,sp.vocab_size())
    frozen={"protocol_sha256":sha(P/"protocol.json"),"schedule_sha256":sha(P/"schedules.json"),"tokenizer_sha256":sha(P/"text.model"),"models":hist,"fit_admitted":len(ff),"max_generation_tokens":maxlen,"DEV_opened":False,"TEST_opened":False}
    dump("frozen.json",frozen);del src,zero,cal_src,cal_zero
    dd=prev.acquire("dev",by,dev,True);dsrc=view(dd,"original");dz=view(dd,"zero");refs={i:clean(by[i]["text"]) for i in co["dev_ids"]};dy={i:tokens(sp,t) for i,t in refs.items()}
    scores={};generations={}
    for mode,net in models.items():
        v=dz if mode=="nuisance" else dsrc;mat=matrices(net,v,dy,dp);scores[mode]={"summary":metric(mat),"matrices":mat.tolist()}
        for beam in (1,3):
            generations[f"{mode}_beam{beam}"]=eval_generation(generate(net,v,dy,co["dev_ids"],sp,maxlen,beam),refs)
            print("T42_GEN",mode,beam,{k:v for k,v in generations[f"{mode}_beam{beam}"].items() if k!="rows"},flush=True)
        if mode=="visual":
            null=matrices(net,dz,dy,dp);scores["visual_zero"]={"summary":metric(null),"matrices":null.tolist()}
            gain=mat-null;scores["visual_gain"]={"summary":metric(gain),"matrices":gain.tolist()}
            for kind in ("static","shuffle","reverse"):
                z=view(dd,kind);r=matrices(net,z,dy,dp);scores["visual_"+kind]={"summary":metric(r),"matrices":r.tolist()};del z
    dump("dev_report.json",{"pairs":dp,"scores":scores,"generations":generations})
    assert all(sha(P/(k+".safetensors"))==v["sha256"] for k,v in hist.items())
    dump("SHA256SUMS.json",{p.name:sha(p) for p in sorted(P.iterdir()) if p.is_file() and p.name!="SHA256SUMS.json"})
    print("T42_COMPLETE",{k:v["summary"] for k,v in scores.items()},flush=True)
if __name__=="__main__":
    import sys
    if "--smoke" in sys.argv:
        torch.set_num_threads(3);torch.use_deterministic_algorithms(True);smoke()
    else:main()
