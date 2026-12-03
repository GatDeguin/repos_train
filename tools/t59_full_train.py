"""T59 fixed full historical TRAIN pose screening, not translation."""
import hashlib, io, json, math, os, pathlib, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

REV="3d96957e4931dede612558a0712c47e7f507357a"
CAT="4aca68834c65b1d3af953eaa575353e6ad5eca68"
BASE="https://raw.githubusercontent.com/Iann7/LSA64DNN/"+REV+"/data/poses/real/"
CONDITIONS=("original","static","reverse","shuffle","zero","empty","static_keep_mask")
MODES=("shape","dynamic","joint","nuisance")
lock=threading.Lock()
next_request=0.
def gitsha(b): return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def emit(tag,x): print(tag,json.dumps(x,allow_nan=False,separators=(",",":")),flush=True)
def download(row):
    global next_request
    ident,c,s,r,n,size,digest=row
    for attempt in range(3):
        with lock:
            delay=max(0.,next_request-time.monotonic())
            if delay: time.sleep(delay)
            next_request=time.monotonic()+.5
        try:
            with urllib.request.urlopen(BASE+ident+".npy",timeout=30) as f: raw=f.read(size+1)
            if len(raw)!=size or gitsha(raw)!=digest: raise ValueError("integrity")
            a=np.load(io.BytesIO(raw),allow_pickle=False)
            if a.shape!=(n,225) or a.dtype!=np.dtype("<f8") or not np.isfinite(a).all(): raise ValueError("layout")
            return a.reshape(n,75,3)
        except Exception:
            if attempt==2: raise RuntimeError("acquisition_failed:"+ident) from None
            time.sleep(2**attempt)
def represent(a):
    valid=np.any(a!=0,axis=-1)
    xy=a[:,:,:2]
    shoulder=np.linalg.norm(xy[:,11]-xy[:,12],axis=-1)
    ok=valid[:,11]&valid[:,12]&(shoulder>1e-6)
    scale=np.where(ok,shoulder,1.)
    center=(xy[:,11]+xy[:,12])*.5
    vals=[]; masks=[]
    for w in (33,54):
        m=valid[:,w:w+21]&valid[:,w,None]&ok[:,None]
        z=(xy[:,w:w+21]-xy[:,w:w+1])/scale[:,None,None]
        z[:,0]=(xy[:,w]-center)/scale[:,None]
        vals.append(np.where(m[:,:,None],np.clip(z,-8,8),0))
        masks.append(m)
    return np.concatenate(vals,axis=1),np.concatenate(masks,axis=1)
def features(a,ident,ctrl):
    z,m=represent(a); n=len(z)
    if ctrl=="static":
        z=np.repeat(z[n//2:n//2+1],n,axis=0);m=np.repeat(m[n//2:n//2+1],n,axis=0)
    elif ctrl=="static_keep_mask":
        z=np.where(m[:,:,None]&m[n//2][None,:,None],z[n//2][None],0)
    elif ctrl=="reverse": z=z[::-1];m=m[::-1]
    elif ctrl=="shuffle":
        p=np.random.default_rng(int(hashlib.sha256(ident.encode()).hexdigest()[:8],16)).permutation(n);z=z[p];m=m[p]
    elif ctrl in ("zero","empty"):
        z=np.zeros_like(z)
        if ctrl=="empty":m=np.zeros_like(m)
    count=m.sum(axis=0)
    shape=(z.sum(axis=0)/np.maximum(count[:,None],1)).ravel()
    dyn=[]
    for l,h in ((0,n//2+1),(n//2,n)):
        d=np.diff(z[l:h],axis=0);v=m[l+1:h]&m[l:h-1]
        den=np.maximum(v.sum(axis=0)[:,None],1)
        pos=(np.maximum(d,0)*v[:,:,None]).sum(axis=0)/den
        neg=(np.maximum(-d,0)*v[:,:,None]).sum(axis=0)/den
        dyn.extend((pos-neg).ravel());dyn.extend(pos.ravel());dyn.extend(neg.ravel())
    dyn=np.asarray(dyn)
    nuisance=np.r_[m.mean(axis=0),0. if ctrl=="empty" else math.log1p(n)]
    return {"shape":shape,"dynamic":dyn,"joint":np.r_[shape,dyn],"nuisance":nuisance}
def fit(x,y):
    mu=x.mean(axis=0); sd=x.std(axis=0); sd=np.where(sd>1e-6,sd,1.)
    z=(x-mu)/sd
    z=np.c_[z,np.ones(len(z))]
    reg=np.eye(z.shape[1])*10.;reg[-1,-1]=0
    w=np.linalg.solve(z.T@z+reg,z.T@np.eye(64)[y-1])
    return mu,sd,w
def infer(x,model):
    mu,sd,w=model;return np.c_[(x-mu)/sd,np.ones(len(x))]@w
def metrics(scores,rows,ctrl):
    labels=np.array([r[1] for r in rows]);signers=np.array([r[2] for r in rows])
    ranks=np.argsort(-scores,axis=1,kind="stable")+1
    ties=np.isclose(np.take_along_axis(scores,ranks[:,:1]-1,1)[:,0],np.take_along_axis(scores,ranks[:,1:2]-1,1)[:,0],atol=1e-12,rtol=1e-12)
    emitmask=(~ties)&(ctrl!="empty")
    pred=np.where(emitmask,ranks[:,0],0)
    def block(ix):
        y=labels[ix];p=pred[ix];e=emitmask[ix];rr=ranks[ix]
        f=[]
        for c in range(1,65):
            tp=int(np.sum((y==c)&(p==c)));fp=int(np.sum((y!=c)&(p==c)));fn=int(np.sum((y==c)&(p!=c)))
            f.append(2*tp/max(1,2*tp+fp+fn))
        return {"n":len(y),"top1":int(np.sum(y==p)),"top3":int(np.sum(e&np.any(rr[:,:3]==y[:,None],axis=1))),"top5":int(np.sum(e&np.any(rr[:,:5]==y[:,None],axis=1))),"emitted":int(e.sum()),"abstained":int((~e).sum()),"precision_conditional":float(np.sum(y==p)/e.sum()) if e.any() else None,"macro_f1":float(np.mean(f))}
    return {"global":block(np.ones(len(rows),bool)),"by_signer":{str(s):block(signers==s) for s in (5,6)},"by_class":{str(c):{"n":int((labels==c).sum()),"correct":int(((labels==c)&(pred==c)).sum()),"emitted":int(((labels==c)&emitmask).sum())} for c in range(1,65)}}
def main():
    started=time.monotonic()
    catalog=pathlib.Path("docs/catalog/lsa64.json").read_bytes()
    assert gitsha(catalog)==CAT
    doc=json.loads(catalog);assert doc["revision"]==REV
    rows=[r for r in doc["rows"] if r[2] in range(1,7)]
    assert len(rows)==1920 and {(r[1],r[2],r[3]) for r in rows}=={(c,s,r) for c in range(1,65) for s in range(1,7) for r in range(1,6)}
    train=[r for r in rows if r[2]<=4];val=[r for r in rows if r[2]>=5]
    emit("T59_PROTOCOL",{"fit":len(train),"validation":len(val),"fit_signers":[1,2,3,4],"validation_signers":[5,6],"historical_train_only":True,"source_revision":REV,"catalog_gitsha":CAT,"script_sha256":hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),"numpy":np.__version__,"modes":MODES,"conditions":CONDITIONS,"ridge_lambda":10,"no_selection":True,"no_weights_or_corpus_export":True})
    def one(row):
        a=download(row)
        conditions=("original",) if row[2]<=4 else CONDITIONS
        return {ctrl:features(a,row[0],ctrl) for ctrl in conditions}
    data=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,item in enumerate(pool.map(one,train+val),1):
            data.append(item)
            if i%128==0:emit("T59_PROGRESS",{"verified":i,"planned":1920})
    assert len(data)==1920
    labels=np.array([r[1] for r in train])
    for mode in MODES:
        x=np.stack([v["original"][mode] for v in data[:len(train)]])
        model=fit(x,labels)
        emit("T59_MODEL",{"mode":mode,"fit_shape":list(x.shape),"weight_sha256":hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in model)).hexdigest()})
        for ctrl in CONDITIONS:
            q=np.stack([v[ctrl][mode] for v in data[len(train):]])
            t=time.perf_counter();scores=infer(q,model);elapsed=time.perf_counter()-t
            emit("T59_RESULT",{"mode":mode,"condition":ctrl,"classifier_batch_ms":1000*elapsed,**metrics(scores,val,ctrl)})
    emit("T59_COMPLETE",{"verified":1920,"seconds":time.monotonic()-started,"test_opened":False,"promotion":False})
if __name__=="__main__":main()
