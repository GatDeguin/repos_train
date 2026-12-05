"""Train a nonnegative visual distance on different concepts from those evaluated."""
import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from score import MODES, PAIR, distances, observation

VIEWS=(1.,.60,.30)

def raw_control(v,mode):
    x=v['coords'].copy()
    if mode=='shuffled':
        x=x[np.random.default_rng(240601).permutation(len(x))]
    elif mode=='static':
        x[:]=x[len(x)//2].copy()
    elif mode=='reversed':
        x=x[::-1]
    elif mode=='blank':
        x[:]=np.nan
    elif mode=='mask_only':
        x[np.isfinite(x)]=0
    return x

def represent(v,mode):
    raw=raw_control(v,mode)
    feats=[]
    valid=False
    for frac in VIEWS:
        lo=int(len(raw)*(1-frac)/2);hi=len(raw)-lo
        vectors=[]
        for frame in raw[lo:hi]:
            ok=frame[np.isfinite(frame).all(axis=(1,2))]
            if not len(ok): continue
            ok=ok[np.argsort(ok[:,0,1],kind='stable')]
            p=ok[0,:,:2].astype(float)
            p[:,0]*=v['hw'][1]/v['hw'][0]
            radius=np.linalg.norm(p[9]-p[0])
            if radius<1e-5: continue
            norm=(p-p[0])/radius
            # Mirror-canonical axes are determined by the palm itself.
            orientation=1 if norm[5,0]>=norm[17,0] else -1
            norm[:,0]*=orientation
            form=np.linalg.norm(norm[PAIR[0]]-norm[PAIR[1]],axis=1)
            rel=np.nan if len(ok)<2 else np.linalg.norm(ok[0,0,:2]-ok[1,0,:2])
            vectors.append((norm,form,p[0],rel))
        if not vectors:
            feats.append(None)
            continue
        valid=True
        shape=np.stack([z[1] for z in vectors])
        layout=np.stack([z[0] for z in vectors])
        wrist=np.stack([z[2] for z in vectors])
        # Compare equal-duration bins containing detections. Keep dynamics distinct from posture.
        ind=np.linspace(0,len(shape)-1,7).round().astype(int)
        path=wrist[ind]
        path=path-path.mean(axis=0)
        extent=np.quantile(wrist,.90,axis=0)-np.quantile(wrist,.10,axis=0)
        hands=np.array([z[3] for z in vectors])
        rel=np.median(hands[np.isfinite(hands)]) if np.isfinite(hands).any() else 0.
        feats.append((np.median(shape,axis=0),np.median(layout,axis=0),
                      shape[ind],np.diff(shape[ind],axis=0),
                      layout[ind],np.abs(path),extent,np.array([rel])))
    return feats if valid else None

def local_cost(a,b):
    costs=[]
    for A,B in zip(a,b):
        if A is None or B is None:
            costs.extend([np.nan]*8)
        else:
            costs.extend(float(np.mean(np.abs(x-y))) for x,y in zip(A,B))
    return np.array(costs)

def read(manifest,pose,split,exclude):
    rows=[r for r in manifest if r['split']==split and r['id'] not in exclude]
    return {s:{r['id']:dict(np.load(pose/split/s/(r['id']+'.npz'))) for r in rows} for s in ('A','B')}

def fit(data):
    refs={k:represent(v,'real') for k,v in data['A'].items()}
    queries={k:represent(v,'real') for k,v in data['B'].items()}
    pairs=[(local_cost(a,b),i==j) for i,a in refs.items() for j,b in queries.items() if a is not None and b is not None]
    X,y=map(np.array,zip(*pairs))
    fill=np.nanmedian(X,axis=0)
    fill=np.nan_to_num(fill,nan=1.)
    X=np.where(np.isfinite(X),X,fill)
    scale=np.maximum(X.std(axis=0),.001)
    X=(X-fill)/scale
    y=y.astype(float)
    mass=np.where(y==1,.5/y.sum(),.5/(len(y)-y.sum()))
    def loss(beta):
        z=beta[0]-X@beta[1:]
        penalty=.06
        value=np.sum(mass*(np.logaddexp(0,z)-y*z))+penalty*(beta[1:]@beta[1:])/2
        dz=mass*(expit(z)-y)
        return value,np.r_[dz.sum(),-X.T@dz+penalty*beta[1:]]
    model=minimize(loss,np.zeros(1+X.shape[1]),jac=True,bounds=[(None,None)]+[(0,None)]*X.shape[1],method='L-BFGS-B')
    if not model.success:raise RuntimeError(model.message)
    return fill,scale,model.x[1:],dict(positive=int(y.sum()),negative=int((1-y).sum()),fit_complete=bool(model.success))

def metrics(ranks,labels):
    n=len(ranks); covered=sum(bool(v) for v in ranks.values())
    t=[sum(k in v[:m] for k,v in ranks.items()) for m in (1,3,5)]
    by={labels[k]:dict(n=1,top1=int(bool(v) and v[0]==k),predicted=labels[v[0]] if v else None) for k,v in ranks.items()}
    macro=np.mean([2*z['top1']/(1+sum(bool(v) and labels[v[0]]==word for v in ranks.values())) for word,z in by.items()])
    return dict(n=n,top1=t[0],top3=t[1],top5=t[2],coverage=covered/n,abstentions=n-covered,conditional_accuracy=t[0]/covered if covered else None,macro_f1=macro,by_class=by)

def summarize_controls(data,labels,model):
    fill,scale,w,_=model
    base={k:observation(v,'real') for k,v in data['A'].items()}
    ref={k:represent(v,'real') for k,v in data['A'].items()}
    out={}
    for method in ('full_sequence_dtw','learned_distance'):
        out[method]={}
        for mode in MODES:
            ranks={}
            start=time.perf_counter()
            for k,v in data['B'].items():
                if method=='learned_distance':
                    q=represent(v,mode)
                    cost={}
                    for j,a in ref.items():
                        if a is None or q is None:continue
                        d=local_cost(a,q)
                        cost[j]=float(w@((np.where(np.isfinite(d),d,fill)-fill)/scale))
                else:
                    q=observation(v,mode)
                    cost={j:distances(a,q,'sequence_dtw') for j,a in base.items() if a is not None and q is not None}
                ranks[k]=sorted(cost,key=lambda j:(cost[j],j))
            out[method][mode]=metrics(ranks,labels)
            out[method][mode]['seconds']=time.perf_counter()-start
    def nuisance(v):
        return [len(v['time'])/12.,np.isfinite(v['coords'][:,:,0,0]).any(axis=1).mean()]
    A={k:np.array(nuisance(v)) for k,v in data['A'].items()}
    sd=np.maximum(np.std(list(A.values()),axis=0),.001)
    ranks={k:sorted(A,key=lambda j:(np.linalg.norm((A[j]-nuisance(v))/sd),j)) for k,v in data['B'].items()}
    out['duration_visibility_only']=metrics(ranks,labels)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('manifest','pose','out'):p.add_argument(arg,type=Path)
    p.add_argument('--split',choices=('development','reserved'),required=True)
    p.add_argument('--exclude',nargs='*',default=[])
    a=p.parse_args()
    manifest=json.loads(a.manifest.read_text())
    labels={r['id']:r['label'] for r in manifest}
    train=read(manifest,a.pose,'alignment',a.exclude)
    split=read(manifest,a.pose,a.split,a.exclude)
    start=time.perf_counter()
    model=fit(train)
    elapsed=time.perf_counter()-start
    out=summarize_controls(split,labels,model)
    out['training']={**model[3],'seconds':elapsed,'weight':model[2].tolist(),'scale':model[1].tolist(),'fill':model[0].tolist()}
    out['inputs']={key:{side:{k:str(v['sha256']) for k,v in by.items()} for side,by in grp.items()} for key,grp in [('alignment',train),(a.split,split)]}
    out['peak_rss_KiB_linux']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out['excluded']=a.exclude
    a.out.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
