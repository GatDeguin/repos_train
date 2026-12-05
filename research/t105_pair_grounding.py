"""T105: same-recording paired difference grounding, research-only.
No test geometry or labels used for fitting; no media, text or weights published.
The pinned annotation CSV is read transiently by the catalog client.
"""
import sys, pathlib, json, hashlib, math, random, time, urllib.request, re, unicodedata, collections, concurrent.futures, resource
import numpy as np
from pose_format import Pose
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
import train_data as cat
SEED=105; T=32; D=256; RIDGE=1.0
CONDITIONS=("original","static","shuffle","reverse","zero","blank","duration_mask")
def H(s):return hashlib.sha256(s.encode()).hexdigest()
def out(kind,d):print("T105 "+json.dumps({"stage":kind,**d},sort_keys=True,allow_nan=False),flush=True)
def textvec(text):
    s=" ".join(re.findall(r"\w+",unicodedata.normalize("NFC",text.casefold())))
    v=np.zeros(D,np.float32)
    for n in (3,4,5):
        for i in range(len(s)-n+1):
            b=hashlib.blake2s(s[i:i+n].encode(),digest_size=4).digest()
            k=int.from_bytes(b,"little");v[k%D]+=1 if k&256 else -1
    norm=np.linalg.norm(v)
    return v/max(1.,norm)
def duration(r):return float(r["end"])-float(r["start"])
def pair_rows(rows,split,maxgroups):
    groups=collections.defaultdict(list)
    for r in rows:
        if r["split"]!=split or not r["video_ref"] or not r["text"].strip():continue
        try:
            if 1.5<=duration(r)<=15:groups[r["video_ref"]].append(r)
        except (ValueError,TypeError):pass
    result=[]
    for g,rr in sorted(groups.items(),key=lambda p:H(str(SEED)+p[0])):
        if len(rr)<8:continue
        rr=sorted(rr,key=lambda r:(duration(r),H(r["id"])))
        pairs=[]; used=set()
        for i,a in enumerate(rr):
            if a["id"] in used:continue
            for b in rr[i+1:]:
                if b["id"] in used:continue
                if duration(b)>duration(a)*1.22:break
                if not (float(a["end"])+1<=float(b["start"]) or float(b["end"])+1<=float(a["start"])):continue
                if np.linalg.norm(textvec(a["text"])-textvec(b["text"]))<.45:continue
                used.update((a["id"],b["id"]));pairs.append((a,b));break
        if len(pairs)>=6:
            result.append((g,sorted(pairs,key=lambda p:H(p[0]["id"]+"|"+p[1]["id"]))[:6]))
        if len(result)>=maxgroups:break
    return result
def acquire(r):
    try:
        req=urllib.request.Request(r["pose_url"],headers={"User-Agent":"SLT-LSA-research/T105"})
        with urllib.request.urlopen(req,timeout=14) as f:b=f.read(12_000_001)
        if len(b)>12_000_000 or not b:raise ValueError("bytes")
        pose=Pose.read(b); raw=np.ma.asarray(pose.body.data); conf=np.asarray(pose.body.confidence)
        if raw.ndim!=4 or conf.shape!=raw.shape[:3] or raw.shape[1]!=1 or raw.shape[-1]<2:raise ValueError("shape")
        components={};offset=0
        for c in pose.header.components:
            components[c.name.upper()]=(offset,len(c.points));offset+=len(c.points)
        if offset!=raw.shape[2]:raise ValueError("header")
        def comp(key,n):
            matches=[v for k,v in components.items() if key in k and v[1]==n]
            if len(matches)!=1:raise ValueError("component:"+key)
            return matches[0][0]
        p=comp("POSE",33); l=comp("LEFT",21); rr=comp("RIGHT",21)
        ff=[v for k,v in components.items() if "FACE" in k and v[1]>=468]
        if len(ff)!=1:raise ValueError("face")
        f=ff[0][0]
        ids=[p+i for i in (0,11,12,13,14,15,16)]+[l+i for i in range(21)]+[rr+i for i in range(21)]+[f+i for i in (1,33,263,61,291,13,14,152)]
        idx=np.rint(np.linspace(0,raw.shape[0]-1,T)).astype(int)
        xy=np.asarray(raw.filled(np.nan)[idx,0][:,ids,:2],dtype=np.float32)
        vis=(conf[idx,0][:,ids]>.2)&np.isfinite(xy).all(-1)
        anchor=(xy[:,1]+xy[:,2])/2; scale=np.linalg.norm(xy[:,1]-xy[:,2],axis=-1)
        ok=vis[:,1]&vis[:,2]&(scale>1e-5); vis &= ok[:,None]
        xy=np.where(vis[...,None],(xy-anchor[:,None])/np.maximum(scale[:,None,None],1e-5),0.)
        xy=np.clip(xy,-8,8)
        return (xy,vis,hashlib.sha256(b).hexdigest(),len(b),None)
    except Exception as e:return (None,None,None,0,type(e).__name__+(":"+str(e) if isinstance(e,ValueError) and str(e).startswith("component:") else ""))
# hand intra-pair relations include all five tips, wrist and MCPs.
hand=[0,4,5,8,9,12,13,16,17,20]
edges=[]
for base in (7,28):
    edges += [(base+i,base+j) for a,i in enumerate(hand) for j in hand[a+1:]]
edges += [(7,28),(15,36),(19,40),(7,0),(28,0),(15,49),(36,49),(15,52),(36,52)]
ei,ej=np.array(edges).T
def transform(x,m,mode,rng):
    x=x.copy()
    if mode in ("zero","blank","duration_mask"):return np.zeros_like(x)
    if mode=="original":return x
    for j in range(x.shape[1]):
        k=np.flatnonzero(m[:,j])
        if len(k)==0:continue
        if mode=="static":x[k,j]=x[k,j].mean(axis=0)
        elif mode=="reverse":x[k,j]=x[k[::-1],j]
        else:x[k,j]=x[rng.permutation(k),j]
    return x
def summary(v,m,bins):
    z=[]
    for ids in np.array_split(np.arange(len(v)),bins):
        a=v[ids];b=m[ids]
        count=b.sum(0)
        avg=(a*b).sum(0)/np.maximum(1,count)
        z.extend([avg, np.sqrt(((a-avg)**2*b).sum(0)/np.maximum(1,count))])
    return np.concatenate(z)
def features(x,m,kind):
    mm=m[:,ei]&m[:,ej]
    dist=np.linalg.norm(x[:,ei]-x[:,ej],axis=-1)
    v=np.concatenate((x.reshape(T,-1),dist),axis=1)
    mask=np.concatenate((np.repeat(m,2,axis=1),mm),axis=1)
    if kind=="bag":return summary(v,mask,1)
    delta=v[1:]-v[:-1]; dm=mask[1:]&mask[:-1]
    return np.concatenate((summary(v,mask,4),summary(delta,dm,4)))
def vector_pair(a,b,aa,bb,kind,mode):
    x,m=aa[:2]; y,n=bb[:2]; common=m&n
    if np.count_nonzero(common[:,7:49])<T*6:return None
    rng1=np.random.default_rng(SEED);rng2=np.random.default_rng(SEED)
    if kind=="nuisance":
        # Common mask identical; raw duration difference is deliberately allowed as an additional control.
        return np.array([math.log(duration(a)/duration(b))],dtype=np.float32)
    z=transform(x,common,mode,rng1); w=transform(y,common,mode,rng2)
    if mode in ("zero","blank","duration_mask"):return features(z,common,kind)-features(w,common,kind)
    return features(z,common,kind)-features(w,common,kind)
def build(groups,bank,kind,mode):
    xx=[]; yy=[]; gg=[]
    for g,pairs in groups:
        for a,b in pairs:
            aa,bb=bank[a["id"]],bank[b["id"]]
            if aa[0] is None or bb[0] is None:continue
            if np.count_nonzero((aa[1]&bb[1])[:,7:49])<T*6:continue
            v=vector_pair(a,b,aa,bb,kind,mode)
            if v is None:continue
            xx.append(v); yy.append(textvec(a["text"])-textvec(b["text"]));gg.append(H(g)[:16])
    return np.array(xx),np.array(yy),gg
def fit(x,y):
    scale=np.maximum(np.sqrt(np.mean(x*x,axis=0)),.02)
    x=x/scale/np.sqrt(x.shape[1])
    w=x.T @ np.linalg.solve(x@x.T+RIDGE*np.eye(len(x)),y)
    return scale,w
def eval_pair(x,y,g,scale,w):
    st=time.perf_counter();scores=np.sum(((x/scale/np.sqrt(x.shape[1]))@w)*y,axis=1)
    elapsed=(time.perf_counter()-st)*1000
    def count(s):return {"n":len(s),"win":int(np.sum(s>1e-8)),"tie":int(np.sum(np.abs(s)<=1e-8)),"loss":int(np.sum(s< -1e-8)),"margin":float(s.mean())}
    result=count(scores); result["groups"]={k:count(scores[np.array(g)==k]) for k in sorted(set(g))}
    result["ms_batch_scoring"]=elapsed; return result
def main():
    start=time.perf_counter()
    rows=cat.read_t(); train=pair_rows(rows,"train",20); dev=pair_rows(rows,"dev",8)
    tr={g for g,_ in train}; va={g for g,_ in dev}; assert not tr&va
    selected=[r for _,pp in train+dev for p in pp for r in p]; assert len(selected)==len({r["id"] for r in selected})
    out("selection",{"train_groups":len(train),"dev_groups":len(dev),"train_pairs":sum(len(p) for _,p in train),"dev_pairs":sum(len(p) for _,p in dev),"selected":len(selected),"selection_sha256":H("\n".join(r["id"] for r in selected)),"split_revision":cat.SOURCE["lsat"]["revision"],"test_acquired":0,"signer_certified":False})
    bank={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(acquire,r):r["id"] for r in selected}
        for f in concurrent.futures.as_completed(futures):bank[futures[f]]=f.result()
    out("acquisition",{"n":len(bank),"ok":sum(a[0] is not None for a in bank.values()),"errors":dict(collections.Counter(a[4] for a in bank.values() if a[4])),"bytes":sum(a[3] for a in bank.values()),"receipt_sha256":H("\n".join(k+":"+str(v[2]) for k,v in sorted(bank.items())))})
    for kind in ("bag","temporal","nuisance"):
        x,y,g=build(train,bank,kind,"original")
        if len(x)<24 or len(set(g))<4:raise RuntimeError("insufficient train pairs")
        scale,w=fit(x,y)
        results={}
        for mode in CONDITIONS:
            v,t,h=build(dev,bank,kind,mode)
            if len(v)<12 or len(set(h))<3:raise RuntimeError("insufficient dev pairs")
            results[mode]=eval_pair(v,t,h,scale,w)
        out("model",{"kind":kind,"train_n":len(x),"train_groups":len(set(g)),"parameters":int(w.size),"weights_sha256":hashlib.sha256(w.tobytes()).hexdigest(),"dev":results})
    out("done",{"seconds":time.perf_counter()-start,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"numpy":np.__version__,"promotion":False,"translation_measured":False,"test_acquired":0})
if __name__=="__main__":main()
