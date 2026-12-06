"""Learn person and number from TRAIN caption labels and sequences of fixed multilingual visual states."""
import argparse, collections, hashlib, json, resource, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from evaluate import session

MODES=('original','static','shuffle','reverse','blank','mask_only','donor')
def transformed(a,mode,key):
    x=a.copy();n=len(x)
    if mode=='static':x[:]=x[n//2].copy()
    elif mode=='shuffle':x=x[np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8],16)).permutation(n)]
    elif mode=='reverse':x=x[::-1].copy()
    elif mode=='blank':x[:]=0
    elif mode=='mask_only':x[:,:352]=0
    return x

def visual(x,net,node):
    usable=(np.any(x[:,354:]>0,axis=1)&np.any(np.abs(x[:,268:352])>1e-7,axis=1))
    if np.count_nonzero(usable)<2:return None
    z=net.run([node],{'feats':x[None].astype('f')})[0][0]
    seen=usable[np.linspace(0,len(x)-1,len(z)).round().astype(int)]
    if not seen.any():return None
    return z[seen].astype(float)

def train(data,target,classes,local):
    scale=np.maximum(np.std(np.concatenate(data),axis=0),.10)
    center=np.mean(np.stack([v.mean(0) for v in data]),axis=0)
    def transform(z):return np.clip((z-center)/scale,-6,6)
    groups=[transform(x) if local else transform(x).mean(0,keepdims=True) for x in data]
    # Pool local evidence with a soft maximum; subtracting log count removes the duration prior.
    dim=len(scale);y=np.array(target);freq=np.bincount(y,minlength=classes)
    if (freq==0).any():raise ValueError('empty training class')
    mass=1/(classes*freq[y]);L=.25
    def objective(w):
        w=w.reshape(dim,classes)
        loss=.5*L*np.sum(w*w);dw=L*w
        for z,truth,a in zip(groups,y,mass):
            local_score=z@w
            pooled=logsumexp(local_score,axis=0)-np.log(len(z))
            prob=softmax(pooled);loss+=a*(logsumexp(pooled)-pooled[truth]);prob[truth]-=1
            dw+=a*z.T@(softmax(local_score,axis=0)*prob)
        return loss,dw.ravel()
    sol=minimize(objective,np.zeros(dim*classes),jac=True,method='L-BFGS-B',options={'maxiter':120})
    if not sol.success:raise RuntimeError(sol.message)
    w=sol.x.reshape(dim,classes)
    def score(z):
        if z is None:return None
        h=transform(z);h=h if local else h.mean(0,keepdims=True)
        return logsumexp(h@w,axis=0)-np.log(len(h))
    return score,hashlib.sha256(w.tobytes()).hexdigest()

def nuisance(x):return np.r_[np.log1p(len(x)/15),x[:,-4:].mean(0)][None]
def report(records,scores):
    cov=0;hit=[0,0,0];pers=num=0;pred=collections.Counter();by=collections.defaultdict(lambda:[0,0]);pergrp=collections.defaultdict(lambda:[0,0]);quantity=np.zeros((2,3),int)
    for r,s in zip(records,scores):
        y=r['y'];by[y][1]+=1;g=hashlib.sha256(r['group'].encode()).hexdigest()[:12];pergrp[g][1]+=1
        if s is None:quantity[y%2,2]+=1;continue
        cov+=1;rank=np.argsort(-s,kind='stable');first=int(rank[0]);pred[first]+=1
        for j,k in enumerate((1,3,5)):hit[j]+=int(y in rank[:k])
        by[y][0]+=int(first==y);pergrp[g][0]+=int(first==y)
        pers+=int(first//2==y//2);num+=int(first%2==y%2);quantity[y%2,first%2]+=1
    return dict(n=len(records),top1=hit[0],top3=hit[1],top5=hit[2],person=pers,number=num,macro_f1=float(np.mean([2*v[0]/(v[1]+pred[y]) for y,v in by.items()])),covered=cov,abstentions=len(records)-cov,conditional_accuracy=hit[0]/cov if cov else None,by_class=dict(by),by_recording=dict(pergrp),number_confusion=quantity.tolist())

def run(args):
    start=time.perf_counter();net,_,node=session(args.weights)
    data=json.loads(args.split.read_text());sources=json.loads(args.dictionary.read_text())
    external=[dict(id=r['id'],group=r['source'],y=(r['person']-1)*2+r['plural']) for r in sources]
    def load(part):
        output={}
        for r in part:
            path=args.cache/(hashlib.sha256(r['id'].encode()).hexdigest()+'.npz') if r not in external else args.dict_pose/(r['id']+'.npz')
            if path.is_file():
                with np.load(path) as f:output[r['id']]=f['sf']
        return output
    train_raw=load(data['fit']);X=[];N=[];Y=[]
    for r in data['fit']:
        x=train_raw.get(r['id']);z=visual(x,net,node) if x is not None else None
        if z is not None:X.append(z);N.append(nuisance(x));Y.append(r['y'])
    models={};params={}
    for mode,source,local in [('MIL',X,True),('average',X,False),('duration_visibility',N,False)]:
        person,p1=train(source,[k//2 for k in Y],3,local)
        number,p2=train(source,[k%2 for k in Y],2,local)
        models[mode]=(person,number);params[mode]=[p1,p2]
    out=dict(fit_clips=len(X),fit_support=dict(collections.Counter(Y)),weights=params,onnx_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest())
    for part,records in [('dev_weak',data['dev']),('dictionary',external)]:
        inputs=load(records);panel={};out[part]=panel
        for mode in MODES:
            packed={m:[] for m in models}
            for ix,r in enumerate(records):
                # Deterministic donor with opposite grammatical number; stays in the same evaluation split.
                o=next((records[(ix+j)%len(records)] for j in range(1,len(records)) if records[(ix+j)%len(records)]['y']%2!=r['y']%2),r) if mode=='donor' else r
                x=inputs.get(o['id'])
                if x is not None:x=transformed(x,mode,r['id'])
                z=visual(x,net,node) if x is not None else None
                for name,(pm,nm) in models.items():
                    f=nuisance(x) if name=='duration_visibility' and x is not None else z
                    result=None if f is None else (pm(f)[:,None]+nm(f)[None,:]).ravel()
                    packed[name].append(result)
            for name,v in packed.items():panel.setdefault(name,{})[mode]=report(records,v)
    out['elapsed_seconds']=time.perf_counter()-start
    out['peak_rss_KiB_linux']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    args.output.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('weights','split','cache','dictionary','dict_pose','output'):p.add_argument(k,type=Path)
    run(p.parse_args())
