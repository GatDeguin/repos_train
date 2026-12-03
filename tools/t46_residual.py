"""T46: bounded real LSA-T pilot, frozen T42 language model + visual residual.
Only historical FIT/CAL/DEV, no TEST, no source data or text exported."""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections, hashlib, json, math, pathlib, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
import sentencepiece as spm
import sacrebleu
import t42_reference as ref
from t42_reference import prev,old,data
P=pathlib.Path("t42_frozen")
OUT=pathlib.Path("audit_t46");OUT.mkdir(exist_ok=True)
prev.OUT=OUT;prev.CACHE=pathlib.Path("_t46_private_cache");prev.CACHE.mkdir(exist_ok=True)
SEED=461202; BATCH=24; EPOCHS=4; WIDTH=96; LAMBDA=.25
ARMS=("visual_ce","visual_contrast","nuisance_contrast")
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def emit(tag,obj):print(tag,json.dumps(obj,allow_nan=False,ensure_ascii=False),flush=True)
def lm_hidden(lm,t):
    with torch.no_grad():
        b=len(t); x=torch.zeros(b,1,ref.FD); v=torch.ones(b,1,dtype=torch.bool)
        mem=lm.encode(x,v)
        u=lm.emb(t)*math.sqrt(ref.D)+lm.position[None,:t.shape[1]]
        mask=torch.ones(t.shape[1],t.shape[1],dtype=torch.bool).triu(1)
        h=lm.decoder(u,mem,tgt_mask=mask,tgt_key_padding_mask=t==ref.PAD,memory_key_padding_mask=~v)
        return h,lm.out(h)
class Residual(nn.Module):
    def __init__(self,lm,vocab):
        super().__init__(); self.lm=lm; self.mode="visual"
        self.src=nn.Linear(ref.FD,WIDTH);self.temporal=nn.Conv1d(WIDTH,WIDTH,5,padding=2)
        self.norm=nn.LayerNorm(WIDTH);self.q=nn.Linear(ref.D,WIDTH)
        self.k=nn.Linear(WIDTH,WIDTH);self.v=nn.Linear(WIDTH,WIDTH)
        self.out=nn.Linear(WIDTH,vocab,bias=False);nn.init.zeros_(self.out.weight)
        self.lm.requires_grad_(False);self.lm.eval()
    def train(self,mode=True):
        super().train(mode);self.lm.eval();return self
    def encode(self,x,valid):
        h=F.gelu(self.src(torch.where(valid[...,None],x,torch.zeros_like(x))))
        h=h.masked_fill(~valid[...,None],0)
        h=self.norm(h+F.gelu(self.temporal(h.transpose(1,2)).transpose(1,2)))
        return h.masked_fill(~valid[...,None],0)
    def decode(self,mem,valid,t):
        h,prior=lm_hidden(self.lm,t)
        logits=(self.q(h)@self.k(mem).transpose(1,2))/math.sqrt(WIDTH)
        a=logits.masked_fill(~valid[:,None,:],-torch.inf).softmax(-1)
        delta=2*torch.tanh(self.out(a@self.v(mem)))
        return prior+delta
    def forward(self,x,valid,t):return self.decode(self.encode(x,valid),valid,t)
def smoke(lm,vocab):
    torch.manual_seed(SEED);net=Residual(lm,vocab)
    x=torch.randn(2,9,ref.FD);mask=torch.tensor([[1]*9,[1]*5+[0]*4],dtype=torch.bool)
    t=torch.tensor([[1,4,5,6],[1,7,8,0]])
    net.eval();a=net(x,mask,t);_,base=lm_hidden(lm,t);assert torch.equal(a,base)
    with torch.no_grad():net.out.weight.normal_(0,.02)
    a=net(x,mask,t);xx=x.clone();xx[~mask]=1e4;assert torch.allclose(a,net(xx,mask,t),atol=1e-6,rtol=1e-5)
    t2=t.clone();t2[:,3]=9;assert torch.allclose(a[:,:3],net(x,mask,t2)[:,:3],atol=2e-6,rtol=1e-5)
    assert not torch.allclose(a,net(torch.zeros_like(x),mask,t))
    net.train();net(x,mask,t).square().mean().backward();assert all(p.grad is None for p in lm.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    emit("T46_SMOKE",{"zero_initial_residual":True,"padding_invariance":True,"target_causality":True,"geometry_sensitivity_fixture":True,"frozen_language":True})
def partners(ids,rows,src,text):
    groups=collections.defaultdict(list)
    for i in ids:groups[rows[i]["video_ref"]].append(i)
    words={i:set(w for w in text[i].split() if len(w)>2) for i in ids}
    result={}
    for i in ids:
        candidates=[]
        for j in groups[rows[i]["video_ref"]]:
            if i==j or not words[i] or not words[j] or text[i]==text[j]:continue
            ratio=len(src[j])/len(src[i])
            overlap=len(words[i]&words[j])/max(1,len(words[i]|words[j]))
            if .75<=ratio<=1.33334 and overlap<=.2:candidates.append((abs(math.log(ratio)),j))
        if candidates:result[i]=min(candidates)[1]
    return result
def train(arm,lm,src,cal,ys,cy,agenda,cids,vocab,neg):
    torch.manual_seed(SEED);net=Residual(lm,vocab)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.001,weight_decay=.004)
    best=None;hist=[]
    for epoch,groups in enumerate(agenda,1):
        net.train();losses=[]
        for ids in groups:
            x,v,y=ref.batch(src,ys,ids)
            pos,_=ref.nll_per(net(x,v,y[:,:-1]),y)
            ii=[k for k,i in enumerate(ids) if i in neg]
            loss=pos.mean()
            if ii:
                anchors=[ids[k] for k in ii]; wrong=[neg[i] for i in anchors]
                nx,nv,ny=ref.batch(src,ys,wrong,targets=anchors)
                bad,_=ref.nll_per(net(nx,nv,ny[:,:-1]),ny)
                contrast=F.softplus((pos[ii]-bad+.1)/.1).mean()
                if arm!="visual_ce":loss=loss+LAMBDA*contrast
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1.);opt.step();losses.append(float(loss.detach()))
        nll=ref.val_loss(net,cal,cy,cids)
        hist.append({"epoch":epoch,"train_loss":float(np.mean(losses)),"cal_nll":nll})
        emit("T46_EPOCH",{"arm":arm,**hist[-1]})
        if best is None or nll<best[0]:best=(nll,{k:v.detach().clone() for k,v in net.state_dict().items() if not k.startswith("lm.")},epoch)
    missing,unexpected=net.load_state_dict(best[1],strict=False);assert not unexpected and all(k.startswith("lm.") for k in missing)
    path=OUT/(arm+".safetensors");save_file(best[1],str(path))
    return net.eval(),{"epoch":best[2],"history":hist,"sha256":sha(path)}
@torch.inference_mode()
def greedy(net,src,ids,sp,limit):
    result={}
    for start in range(0,len(ids),12):
        ii=ids[start:start+12]
        q=[src[i] for i in ii] if net.mode!="language" else [torch.zeros(1,ref.FD) for i in ii]
        x=nn.utils.rnn.pad_sequence(q,batch_first=True);v=torch.arange(x.shape[1])[None,:]<torch.tensor([len(a) for a in q])[:,None]
        mem=net.encode(x,v);t=torch.full((len(ii),1),ref.BOS,dtype=torch.long);done=torch.zeros(len(ii),dtype=torch.bool)
        for _ in range(limit):
            logits=net.decode(mem,v,t)[:,-1].clone();logits[:,ref.PAD]=-torch.inf;logits[:,ref.BOS]=-torch.inf
            nxt=logits.argmax(-1);nxt=torch.where(done,torch.full_like(nxt,ref.EOS),nxt);t=torch.cat((t,nxt[:,None]),1);done|=nxt==ref.EOS
            if done.all():break
        for i,seq in zip(ii,t[:,1:].tolist()):
            ended=ref.EOS in seq;result[i]=(sp.decode(seq[:seq.index(ref.EOS)] if ended else seq),ended)
    return result
def metrics(g,refs):
    a=ref.eval_generation(g,refs);hyp=[g[i][0] for i in refs];rr=list(refs.values())
    a["chrfpp"]=sacrebleu.corpus_chrf(hyp,[rr],word_order=2).score
    a["cer"]=sum(ref.edit(list(h),list(r)) for h,r in zip(hyp,rr))/max(1,sum(len(r) for r in rr))
    return {k:v for k,v in a.items() if k!="rows"}
def main():
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    manifest=read(P/"SHA256SUMS.json")
    assert all(sha(P/k)==v for k,v in manifest.items())
    pr=read(P/"protocol.json"); frozen=read(P/"frozen.json")
    assert sha(P/"protocol.json")==frozen["protocol_sha256"] and sha(P/"text.model")==frozen["tokenizer_sha256"]
    sp=spm.SentencePieceProcessor(model_file=str(P/"text.model"));lm=ref.Net(sp.vocab_size(),"language")
    lm.load_state_dict(load_file(str(P/"language.safetensors")),strict=True);lm.eval().requires_grad_(False)
    smoke(lm,sp.vocab_size())
    expected={s:{r["id"]:r for r in read(P/(s+"_acquisition.json")) if r["status"]=="admitted"} for s in ("fit","cal","dev")}
    assert list(map(len,(expected["fit"],expected["cal"],expected["dev"])))==[1023,144,238]
    assert not(set(expected["fit"])&set(expected["cal"]) or set(expected["fit"])&set(expected["dev"]) or set(expected["cal"])&set(expected["dev"]))
    eps={s:{v["episode"] for v in expected[s].values()} for s in expected}
    assert not(eps["fit"]&eps["cal"] or eps["fit"]&eps["dev"] or eps["cal"]&eps["dev"])
    raw=prev.DOWNLOADS.get(data.SOURCE["lsat"]["annotations"],24*1024*1024)
    assert hashlib.sha256(raw).hexdigest()==old.ANNOT_SHA==pr["annotation_sha256"]
    rows={r["id"]:q for r in data.read_t(raw) if r["split"] in ("train","dev") and (q:=old.eligible(r)) is not None}
    ff=prev.acquire("fit",rows,expected["fit"],True);cc=prev.acquire("cal",rows,expected["cal"],True)
    src=ref.view(ff,"original");cal=ref.view(cc,"original");zero=ref.view(ff,"zero");cz=ref.view(cc,"zero")
    ids=sorted(ff);cids=pr["cal_ids"];txt={i:ref.clean(rows[i]["text"]) for i in ids};ct={i:ref.clean(rows[i]["text"]) for i in cids}
    ys={i:ref.tokens(sp,t) for i,t in txt.items()};cy={i:ref.tokens(sp,t) for i,t in ct.items()}
    neg=partners(ids,rows,src,txt);assert len(neg)>=len(ids)//2
    rng=np.random.default_rng(SEED);agenda=[]
    for _ in range(EPOCHS):
        a=[ids[k] for k in rng.permutation(len(ids))];agenda.append([a[j:j+BATCH] for j in range(0,len(a),BATCH)])
    emit("T46_PROTOCOL",{"fit":len(ff),"cal":len(cc),"negative_anchors":len(neg),"episodes":{s:len(v) for s,v in eps.items()},"epochs":EPOCHS,"batch":BATCH,"seed":SEED,"lambda":LAMBDA,"negative_policy":"same recording, similar source length, low lexical overlap; not certified contrary meanings","selection":"minimum CAL token NLL independently per arm","source_revision":pr["source_revision"],"annotation_sha256":pr["annotation_sha256"],"frozen_language_sha256":sha(P/"language.safetensors"),"agenda_sha256":hashlib.sha256(json.dumps(agenda).encode()).hexdigest(),"negative_sha256":hashlib.sha256(json.dumps(neg,sort_keys=True).encode()).hexdigest(),"test_opened":False,"dev_reused":True})
    models={};history={}
    for arm in ARMS:
        s,c=(zero,cz) if arm.startswith("nuisance") else (src,cal)
        models[arm],history[arm]=train(arm,lm,s,c,ys,cy,agenda,cids,sp.vocab_size(),neg)
    emit("T46_FROZEN",history)
    del src,cal,zero,cz
    dd=prev.acquire("dev",rows,expected["dev"],True);dids=pr["dev_ids"];pairs=[tuple(dids[i:i+2]) for i in range(0,len(dids),2)]
    refs={i:ref.clean(rows[i]["text"]) for i in dids};dy={i:ref.tokens(sp,t) for i,t in refs.items()}
    original=ref.view(dd,"original");dz=ref.view(dd,"zero")
    base=ref.Net(sp.vocab_size(),"visual");base.load_state_dict(load_file(str(P/"visual.safetensors")),strict=True);base.eval()
    models.update(t42_visual=base,t42_language=lm)
    for arm,net in models.items():
        s=dz if arm.startswith("nuisance") else original
        mat=ref.matrices(net,s,dy,pairs)
        g=greedy(net,s,dids,sp,frozen["max_generation_tokens"])
        emit("T46_DEV",{"arm":arm,"view":"original","association":ref.metric(mat),"generation":metrics(g,refs)})
        if arm=="visual_contrast":
            for kind in ("zero","static","shuffle","reverse"):
                zz=dz if kind=="zero" else ref.view(dd,kind)
                mm=ref.matrices(net,zz,dy,pairs)
                emit("T46_DEV",{"arm":arm,"view":kind,"association":ref.metric(mm),"generation":metrics(greedy(net,zz,dids,sp,frozen["max_generation_tokens"]),refs)})
                if kind=="zero":emit("T46_RESIDUAL_MATRIX",ref.metric(mat-mm))
    assert sha(P/"language.safetensors")==manifest["language.safetensors"]
    emit("T46_COMPLETE",{"fit":len(ff),"cal":len(cc),"dev":len(dd),"models_trained":3,"test_opened":False,"scope":"historical natural LSA-T pilot, not independent semantic validation","empty_stream":"abstain before invocation","weights":"hashes logged; no artifact upload"})
if __name__=="__main__":main()
