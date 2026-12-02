"""T27: weak visual-to-sentence alignment, natural ASL -> English, frozen multilingual text space.
Source train/dev/test separated by recording. LSA-T is NEVER downloaded or fitted by this job.
Historical LSA diagnostic prompts are generic Spanish propositions, encoded after model freeze.
Outputs: metrics, source IDs/hashes, weights and prompt vectors only; no media, source texts or poses.
"""
import collections, csv, io, json, pathlib, re, random, hashlib, concurrent.futures as cf, os, time
os.environ.update(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",TOKENIZERS_PARALLELISM="false",HF_HUB_DISABLE_XET="1")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from transformers import AutoTokenizer,AutoModel
import t25_motion as source
import lsat_pose_bridge as bridge

P=pathlib.Path("audit");P.mkdir(exist_ok=True)
REV="d714db758d7b542e7b5552e5c6cb34703d7d5ee0"
ANNOTATION_SHA="f9822bae99eaf3b1e53ebd4c7bcf29d3452eac2a7bd95a7349316f004c5a1867"
TEXT_REPO="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SEED=271202; T=64; K=51; E=384
SPLITS={"train":320,"dev":64,"test":64}
MODES=("dynamic","static","bag","mask","nuisance")
IX=[0,11,12,13,14,15,16,23,24]+list(range(33,75))
# Public generic propositions, without sample IDs; target audit only, never used for source fitting.
PROMPTS_ES=["el agua es muy valiosa para la vida","el agua no es valiosa para la vida",
"millones de personas no tienen acceso al agua potable","millones de personas tienen acceso al agua potable",
"ríos, lagos, lagunas, arroyos, mar y océano","nieve, glaciares y cubitos de la heladera",
"sólido, como la nieve, glaciares y cubitos de la heladera","líquido, como la nieve, glaciares y cubitos de la heladera"]
PROMPTS_EN=["water is very valuable for life","water is not valuable for life",
"millions of people have no access to drinking water","millions of people have access to drinking water",
"rivers, lakes, lagoons, streams, sea and ocean","snow, glaciers and ice cubes from the refrigerator",
"solid, like snow, glaciers and ice cubes from the refrigerator","liquid, like snow, glaciers and ice cubes from the refrigerator"]

def sha(b):return hashlib.sha256(b).hexdigest()
def text_key(s):return " ".join(re.findall(r"\w+",s.casefold()))
def text_hash(s):return sha(text_key(s).encode("utf-8"))
def normalize(x,m,wh):
    x=np.asarray(x,np.float32)*np.asarray(wh,np.float32)
    m=np.asarray(m,bool)&np.isfinite(x).all(-1)
    shoulder=np.linalg.norm(x[:,11]-x[:,12],axis=-1)
    ok=m[:,11]&m[:,12]&(shoulder>1e-5)&np.isfinite(shoulder)
    y=(x[:,IX]-(x[:,11]+x[:,12])[:,None]/2)/np.maximum(shoulder[:,None,None],1e-5)
    v=m[:,IX]&ok[:,None]&np.isfinite(y).all(-1)
    return np.where(v[:,:,None],np.clip(y,-8,8),0).astype(np.float32),v
def resample(x,m):
    if len(x)<2:raise ValueError("insufficient frames")
    ii=np.rint(np.linspace(0,len(x)-1,T)).astype(int)
    return x[ii],m[ii]
def eligible(r):
    try:
        n=int(r["n_frames"]);fps=float(r["fps"]);d=n/fps
        tokens=text_key(r["text"]).split()
        if not (r["video_ref"] and 2<=d<=12 and 5<=len(tokens)<=32):return None
        start=float(r["start"]);end=float(r["end"])
        interval=(start,end) if np.isfinite([start,end]).all() and end>start else None
        return dict(r,duration=d,tokens=tokens,interval=interval)
    except (ValueError,TypeError,ZeroDivisionError,KeyError):return None
def join_original_clocks(rows):
    """Original (not manually re-aligned) public timestamps for the original RGB clips.
    Reject unknown/ambiguous joins. No inference from sentence order or clip-local clock."""
    merged=[];details={}
    for sp,fn in (("train","train"),("dev","val"),("test","test")):
        raw=pathlib.Path("/tmp/how2sign_"+fn+".csv").read_bytes()
        table=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")),delimiter="\t"))
        assert table and {"VIDEO_ID","SENTENCE_ID","START","END","SENTENCE"}<=set(table[0]),list(table[0]) if table else None
        idx=collections.defaultdict(list)
        for a in table:idx[a["SENTENCE_ID"]].append(a)
        stats=collections.Counter()
        for r in rows:
            if r["split"]!=sp:continue
            stats["glosl_rows"]+=1
            z=idx.get(r["id"],[])
            if len(z)!=1:stats["missing_or_ambiguous"]+=1;continue
            a=z[0]
            if a["VIDEO_ID"]!=r["video_ref"]:stats["recording_mismatch"]+=1;continue
            if text_key(a["SENTENCE"])!=text_key(r["text"]):stats["text_mismatch"]+=1;continue
            try:
                t0,t1=float(a["START"]),float(a["END"])
                dur=int(r["n_frames"])/float(r["fps"])
                if not np.isfinite([t0,t1,dur]).all() or t1<=t0 or dur<=0:raise ValueError()
                if abs(t1-t0-dur)>max(.5,.12*dur):stats["clock_duration_mismatch"]+=1;continue
            except (ValueError,ZeroDivisionError,TypeError):stats["bad_clock"]+=1;continue
            merged.append(dict(r,start=str(t0),end=str(t1)));stats["joined"]+=1
        details[sp]={"sha256":sha(raw),"source_rows":len(table),"counts":dict(stats)}
    print("Original clock join",json.dumps(details),flush=True)
    (P/"clock_join.json").write_text(json.dumps(details,indent=2),encoding="utf-8")
    return merged,details

def pair_select(rows,split,count,excluded_text):
    grouped=collections.defaultdict(list)
    for r in rows:
        if r["split"]!=split or text_hash(r["text"]) in excluded_text:continue
        e=eligible(r)
        if e is not None:grouped[e["video_ref"]].append(e)
    rng=random.Random(SEED+{"train":1,"dev":2,"test":3}[split])
    keys=sorted(grouped);rng.shuffle(keys)
    edges={}
    for key in keys:
        g=sorted(grouped[key],key=lambda r:r["id"])
        candidates=[]
        for i,a in enumerate(g):
            for b in g[i+1:]:
                dur=abs(a["duration"]-b["duration"])/max(a["duration"],b["duration"])
                td=abs(len(a["tokens"])-len(b["tokens"]))/max(len(a["tokens"]),len(b["tokens"]))
                if dur>.15 or td>.25:continue
                ta,tb=set(a["tokens"]),set(b["tokens"]);j=len(ta&tb)/max(1,len(ta|tb))
                if j>.35 or text_hash(a["text"])==text_hash(b["text"]):continue
                # Both original annotation intervals must be non-overlapping. No inferred timestamps.
                if a["interval"] is None or b["interval"] is None:continue
                a0,a1=a["interval"];b0,b1=b["interval"]
                if max(a0,b0)-min(a1,b1)<.10:continue
                candidates.append((dur,td,j,a["id"],b["id"],a,b))
        # Independent of the model or any retrieval score. Near-matched nuisance variables first.
        edges[key]=sorted(candidates,key=lambda z:(z[0]+z[1],z[2],z[3],z[4]))
    out=[];used=set();used_text=set(excluded_text)
    # Up to 4 pairs per recording, round robin for maximal recording diversity.
    for _ in range(4):
        for k in keys:
            for dur,td,j,_,__,a,b in edges[k]:
                t1,t2=text_hash(a["text"]),text_hash(b["text"])
                if a["id"] in used or b["id"] in used or t1 in used_text or t2 in used_text:continue
                # Ensure no pair of selected intervals overlaps within the same recording.
                chosen=[r for p in out if p["recording"]==k for r in p["members"]]
                if any(max(c["interval"][0],d["interval"][0])<min(c["interval"][1],d["interval"][1]) for c in chosen for d in (a,b)):continue
                members=[a,b]
                if rng.random()<.5:members.reverse()
                out.append({"recording":k,"split":split,"members":members,"duration_delta":dur,"token_delta":td,"jaccard":j})
                used.update([a["id"],b["id"]]);used_text.update([t1,t2]);break
            if len(out)==count:return out
    return out
def plan_record(p):
    return {k:v for k,v in p.items() if k!="members"}|{"members":[{"id":r["id"],"duration":r["duration"],"interval":r["interval"],"n_frames":int(r["n_frames"]),"text_sha256":text_hash(r["text"]),"token_count":len(r["tokens"])} for r in p["members"]]}
def download(r,base):
    try:
        from urllib.parse import quote
        path=r["pose_file"]
        if not re.fullmatch(r"poses/\d+/[^/\\]+\.pose",path) or ".." in path:raise ValueError("bad path")
        raw=source.fetch(base+quote(path,safe="/"),32_000_000)
        d=bridge.decode(raw)
        if len(d["xy"])!=int(r["n_frames"]) or abs(d["fps"]-float(r["fps"]))>.05:raise ValueError("annotation/pose mismatch")
        x,m=resample(*normalize(d["xy"],d["mask"],d["source_dimensions"]))
        return (x,m),{"id":r["id"],"sha256":sha(raw),"source_frames":len(d["xy"]),"source_fps":d["fps"],"hand_fraction":float(m[:,9:].mean())}
    except Exception as e:return None,{"id":r["id"],"error":f"{type(e).__name__}: {e}"}
def acquire(pairs,base,split):
    members=[r for p in pairs for r in p["members"]]
    with cf.ThreadPoolExecutor(max_workers=12) as ex:ret=list(ex.map(lambda r:download(r,base),members))
    result=[];rows=[]
    for i,p in enumerate(pairs):
        r=plan_record(p);r["acquisition"]=[ret[2*i][1],ret[2*i+1][1]]
        if any(ret[2*i+j][0] is None for j in range(2)):
            r["status"]="retrieval_failure";rows.append(r);continue
        x=np.stack([ret[2*i+j][0][0] for j in range(2)])
        m=np.stack([ret[2*i+j][0][1] for j in range(2)])
        common=m[0]&m[1]
        # Fixed before acquisition; both hands need not be present, but common manual support is required.
        if common[:,9:].mean()<.25 or common[:,9:].any(-1).mean()<.60:
            r["status"]="insufficient_common_support";rows.append(r);continue
        r["status"]="admitted";r["common_hand_fraction"]=float(common[:,9:].mean());rows.append(r)
        result.append(dict(x=x,m=m,duration=np.array([a["duration"] for a in p["members"]],np.float32),texts=[a["text"] for a in p["members"]],metadata=r))
    (P/(split+"_acquisition.json")).write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print("Acquired",split,len(result),"/",len(pairs),"pairs",flush=True)
    if len(result)<int(.80*len(pairs)):raise ValueError("insufficient acquisition coverage")
    return result

class TextSpace:
    def __init__(self):
        info=json.loads(source.fetch("https://huggingface.co/api/models/"+TEXT_REPO,8_000_000))
        self.rev=info["sha"];assert re.fullmatch("[a-f0-9]{40}",self.rev)
        self.tokenizer=AutoTokenizer.from_pretrained(TEXT_REPO,revision=self.rev,use_fast=True,trust_remote_code=False)
        self.model=AutoModel.from_pretrained(TEXT_REPO,revision=self.rev,use_safetensors=True,trust_remote_code=False).eval()
        assert self.model.config.hidden_size==E
    @torch.inference_mode()
    def encode(self,texts):
        out=[]
        for i in range(0,len(texts),32):
            t=self.tokenizer(texts[i:i+32],padding=True,truncation=True,max_length=128,return_tensors="pt")
            y=self.model(**t).last_hidden_state
            m=t["attention_mask"][...,None]
            out.append(F.normalize((y*m).sum(1)/m.sum(1).clamp_min(1),dim=-1))
        return torch.cat(out).float()
def batch(rows,text):
    x=torch.from_numpy(np.stack([r["x"] for r in rows]));m=torch.from_numpy(np.stack([r["m"] for r in rows]))
    d=torch.from_numpy(np.stack([r["duration"] for r in rows]))
    y=text.encode([s for r in rows for s in r["texts"]]).reshape(-1,2,E)
    return x,m,d,y

class Visual(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.proj=nn.Linear(9*K+1,96)
        self.tcn=nn.Sequential(nn.Conv1d(96,96,5,padding=2),nn.GELU(),nn.Conv1d(96,96,5,padding=4,dilation=2),nn.GELU())
        self.head=nn.Sequential(nn.Linear(192,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,E))
    def forward(self,x,m,duration):
        # A pair is only used to intersect masks. No subtitle or other geometry enters a clip encoder.
        n=len(x);mode=self.mode
        if mode!="nuisance":
            cm=m[:,0]&m[:,1];m=cm[:,None].expand(-1,2,-1,-1)
        x=torch.where(m[...,None],x,torch.zeros_like(x))
        if mode=="static":
            avg=x.sum(2,keepdim=True)/m.sum(2,keepdim=True)[...,None].clamp_min(1)
            x=avg.expand_as(x)*m[...,None]
        if mode in ("mask","nuisance"):x=torch.zeros_like(x)
        dm=m.clone();dm[:,:,0]=False;dm[:,:,1:]=m[:,:,1:]&m[:,:,:-1]
        delta=torch.zeros_like(x);delta[:,:,1:]=(x[:,:,1:]-x[:,:,:-1])*dm[:,:,1:,...,None]
        lm=m.clone();local=x.clone()
        for a in (9,30):
            local[:,:,:,a:a+21]=x[:,:,:,a:a+21]-x[:,:,:,a:a+1]
            lm[:,:,:,a:a+21]=m[:,:,:,a:a+21]&m[:,:,:,a:a+1]
        local=local*lm[...,None]
        # Raw duration is explicitly available only to the learned nuisance comparator.
        dur=torch.log(duration.clamp_min(.1))[:,:,None,None].expand(n,2,T,1) if mode=="nuisance" else torch.zeros((n,2,T,1),dtype=x.dtype,device=x.device)
        feat=torch.cat([x.flatten(3),local.flatten(3),delta.flatten(3),m.float(),lm.float(),dm.float(),dur],-1)
        z=F.gelu(self.proj(feat.reshape(-1,T,9*K+1))).transpose(1,2)
        if mode=="bag":
            # Bag of per-frame poses and local finite differences: no contextual temporal convolution.
            # First differences retain adjacent motion; this is not a fully order-free input.
            w1=self.tcn[0].weight.sum(-1,keepdim=True);w2=self.tcn[2].weight.sum(-1,keepdim=True)
            h=F.gelu(F.conv1d(z,w1,self.tcn[0].bias));h=F.gelu(F.conv1d(h,w2,self.tcn[2].bias))+z
        else:h=self.tcn(z)+z
        return F.normalize(self.head(torch.cat([h.mean(-1),h.amax(-1)],-1)),dim=-1).reshape(n,2,E)
def score(net,x,m,d,y):
    return net(x,m,d)@y.transpose(1,2)
def criteria(S):
    a,b,c,d=S[:,0,0],S[:,0,1],S[:,1,0],S[:,1,1]
    margins=torch.stack([a-b,a-c,d-b,d-c],-1)
    z=a+d-b-c
    return {"pairs":len(S),"assigned":int((z>1e-7).sum()),"ties":int((z.abs()<=1e-7).sum()),
            "strict":int((margins>1e-7).all(-1).sum()),"rows_correct":int((a>b+1e-7).sum()+(d>c+1e-7).sum()),
            "margin":float(z.mean())}
def fit(tr,dv,mode):
    torch.manual_seed(SEED)
    net=Visual(mode);opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.003)
    x,m,d,y=tr;xd,md,dd,yd=dv
    hist=[];best=None
    for ep in range(22):
        net.train()
        for ids in torch.randperm(len(x)).split(24):
            z=net(x[ids],m[ids],d[ids]);t=y[ids]
            S=z@t.transpose(1,2)
            a,b,c,d0=S[:,0,0],S[:,0,1],S[:,1,0],S[:,1,1]
            margins=torch.stack([a-b,a-c,d0-b,d0-c],-1)
            local=F.softplus((.025-margins)/.06).mean()
            logits=z.reshape(-1,E)@t.reshape(-1,E).T/.075
            ii=torch.arange(len(logits))
            cross=(F.cross_entropy(logits,ii)+F.cross_entropy(logits.T,ii))/2
            loss=local+.35*cross+.25*(1-(z*t).sum(-1)).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        net.eval()
        with torch.inference_mode():
            pred=torch.cat([score(net,a,b,c,d0) for a,b,c,d0 in zip(xd.split(32),md.split(32),dd.split(32),yd.split(32))]);s=criteria(pred)
        hist.append(s)
        key=(s["strict"],s["assigned"],s["rows_correct"],s["margin"])
        if best is None or key>best[0]:best=(key,{k:v.detach().clone() for k,v in net.state_dict().items()},ep+1)
    net.load_state_dict(best[1]);return net.eval(),hist,best[2]
def transformed(x,m,mode,seed=2712):
    if mode=="zero":return torch.zeros_like(x),m
    if mode=="static":
        cm=m[:,0]&m[:,1];v=cm[:,None].expand(-1,2,-1,-1)
        xx=x*v[...,None];mean=xx.sum(2,keepdim=True)/v.sum(2,keepdim=True)[...,None].clamp_min(1)
        return mean.expand_as(x)*v[...,None],m
    if mode=="reverse":return x.flip(2),m.flip(2)
    if mode=="shuffle":
        # Shared mask remains identical on both sides; same frame permutation within a pair.
        rng=np.random.default_rng(seed);xx=x.clone();mm=m.clone()
        for i in range(len(x)):
            ix=rng.permutation(T).tolist();xx[i]=x[i,:,ix];mm[i]=m[i,:,ix]
        return xx,mm
    raise ValueError(mode)
@torch.inference_mode()
def evaluate(models,ds,rows,split,requested):
    x,m,d,y=ds
    matrices={k:torch.cat([score(net,a,b,c,d0) for a,b,c,d0 in zip(x.split(32),m.split(32),d.split(32),y.split(32))]) for k,net in models.items()}
    for k in ("zero","static","reverse","shuffle"):
        a,b=transformed(x,m,k);matrices["dynamic_"+k]=torch.cat([score(models["dynamic"],a0,b0,c0,d0) for a0,b0,c0,d0 in zip(a.split(32),b.split(32),d.split(32),y.split(32))])
    # Per-pair source scores with no caption content. Clip-level scores are not independent across episode.
    result={"split":split,"requested_pairs":requested,"admitted_pairs":len(rows),"metrics":{k:criteria(v) for k,v in matrices.items()},
            "rows":[{"metadata":r["metadata"],"scores":{k:v[i].tolist() for k,v in matrices.items()},"text_pair_cosine":float((y[i,0]*y[i,1]).sum())} for i,r in enumerate(rows)]}
    (P/(split+"_report.json")).write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(split,json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
    return result
def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    base="https://huggingface.co/datasets/"+source.REPO+"/resolve/"+REV+"/"
    raw=source.fetch(base+"annotations.csv",40_000_000);assert sha(raw)==ANNOTATION_SHA
    rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    eps={sp:{r["video_ref"] for r in rows if r["split"]==sp} for sp in SPLITS}
    assert all(not (eps[a]&eps[b]) for i,a in enumerate(eps) for b in list(eps)[i+1:])
    rows,clock_join=join_original_clocks(rows)
    pairs={};texts=set()
    for sp,n in SPLITS.items():
        pairs[sp]=pair_select(rows,sp,n,texts)
        texts.update(text_hash(r["text"]) for p in pairs[sp] for r in p["members"])
        print("Planned",sp,len(pairs[sp]),"recordings",len({p["recording"] for p in pairs[sp]}),flush=True)
    protocol={"schema":1,"source_revision":REV,"annotation_sha256":ANNOTATION_SHA,"seed":SEED,"frames":T,"points":IX,
              "original_clock_join":clock_join,"limits":SPLITS,"actual_planned":{k:len(v) for k,v in pairs.items()},"episode_counts":{k:len(v) for k,v in eps.items()},
              "pairs":{k:[plan_record(p) for p in v] for k,v in pairs.items()},
              "scope":"Natural ASL paired caption retrieval, text weak supervision; no LSA-T opened; no translation or factual comprehension claim",
              "selection":"source dev strict four margins, assignment, row correct, mean margin. Test geometry loaded only after weights frozen. Text encoder pinned by current SHA before training."}
    (P/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    if len(pairs["train"])<200 or min(len(pairs["dev"]),len(pairs["test"]))<40:raise ValueError("insufficient predeclared source pairs")
    tr=acquire(pairs["train"],base,"train");dv=acquire(pairs["dev"],base,"dev")
    text=TextSpace();protocol["text_model"]=TEXT_REPO;protocol["text_revision"]=text.rev
    (P/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    tb=batch(tr,text);db=batch(dv,text)
    models={};hist={}
    for name in MODES:
        net,trace,ep=fit(tb,db,name);models[name]=net;hist[name]={"trace":trace,"selected_epoch":ep}
        save_file(net.state_dict(),str(P/(name+".safetensors")))
        print("Frozen",name,ep,trace[ep-1],flush=True)
    frozen={"protocol_sha256":sha((P/"protocol.json").read_bytes()),"weights":{k:sha((P/(k+".safetensors")).read_bytes()) for k in models},"selection_history":hist}
    (P/"frozen.json").write_text(json.dumps(frozen,indent=2),encoding="utf-8")
    evaluate(models,db,dv,"dev",len(pairs["dev"]))
    ts=acquire(pairs["test"],base,"test");test=evaluate(models,batch(ts,text),ts,"test",len(pairs["test"]))
    # Frozen text teacher sanity: generic Spanish hypotheses and English paraphrases. No target visual data here.
    ee=text.encode(PROMPTS_ES);en=text.encode(PROMPTS_EN)
    np.savez_compressed(P/"diagnostic_text_vectors.npz",es=ee.numpy(),en=en.numpy())
    meta={"text_model":TEXT_REPO,"text_revision":text.rev,"prompts_es":PROMPTS_ES,"prompts_en":PROMPTS_EN,
          "vectors_sha256":sha((P/"diagnostic_text_vectors.npz").read_bytes()),
          "es_pair_cosine":[float((ee[i]*ee[i+1]).sum()) for i in range(0,len(ee),2)],
          "bilingual_cosine":[float((a*b).sum()) for a,b in zip(ee,en)]}
    (P/"diagnostic_text_contract.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Text-space diagnostic",meta["es_pair_cosine"],flush=True)
if __name__=="__main__":main()
