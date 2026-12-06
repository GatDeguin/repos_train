"""Leave-one-predicate-out diagnostic of contrastive lexical polarity."""
import argparse, hashlib, json, resource, time, warnings
from pathlib import Path
import numpy as np
from evaluar import transformed

ROWS=[('UNCuyo',0,'entender',0),('HandUp',0,'entender',1),('HandUp',1,'gustar',0),('UNCuyo',1,'gustar',1)]
TRAIN={'entender':[0,1,4,5],'gustar':[0,1,2,3]}
MODES=['real','static','reverse','shuffle','blank','mask_only','wrong_clip']

def keypoints(pose, mode, seed):
    x,mask=transformed(pose,mode,seed)
    x=np.where(mask[:,:,None],x,np.nan)
    # Facial distances use local rather than camera scale. Preserve signed nose motion.
    left,right=x[:,81],x[:,85]
    facewidth=np.linalg.norm(left-right,axis=1)
    ref=(left+right)*.5
    vectors=[(x[:,75]-ref)/np.maximum(facewidth[:,None],1e-4),x[:,0]]
    for a,b in [(78,79),(89,90),(83,84),(87,88),(91,83),(96,87),(75,103)]:
        vectors.append((np.linalg.norm(x[:,a]-x[:,b],axis=1)/np.maximum(facewidth,1e-4))[:,None])
    # Sort by elevation for comparability under changes of handedness.
    v=[]
    for h in (33,54):
        hand=x[:,h:h+21]
        wrist=hand[:,0]
        scale=np.maximum(np.linalg.norm(hand[:,9]-wrist,axis=1),1e-4)
        tip=hand[:,[4,8,12,16,20]]
        v.append(np.column_stack((wrist,x[:,0]-wrist,np.linalg.norm(tip-wrist[:,None],axis=2)/scale[:,None],
                np.linalg.norm(tip[:,1:]-tip[:,:-1],axis=2)/scale[:,None])))
    order=np.nan_to_num(v[0][:,1],nan=100.)<=np.nan_to_num(v[1][:,1],nan=100.)
    vectors.extend([np.where(order[:,None],v[0],v[1]),np.where(order[:,None],v[1],v[0]),
                    np.linalg.norm(x[:,15]-x[:,16],axis=1)[:,None]])
    all_features=np.column_stack(vectors)
    for j in (11,13,24,26):
        all_features[:,j]=np.abs(all_features[:,j])
    return all_features

def summarize(features):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanquantile(features,[.1,.5,.9],axis=0).ravel()

def describe(pose,mode,seed,name):
    x,mask=transformed(pose,mode,seed)
    t=pose['t']
    if name=='reloj_mascaras':
        return np.array([t[-1]-t[0]]+[float(mask[:,r].any(axis=1).mean()) for r in [slice(0,33),slice(33,54),slice(54,75),slice(75,104)]])
    if not np.any(x) or len(t)<3:return None
    features=keypoints(pose,mode,seed)
    static=summarize(features)
    if name=='geometria_estatica':return static
    parts=[static]
    for lag in [.15,.35,.60]:
        starts=np.flatnonzero(t<=t[-1]-lag)
        if not len(starts):
            parts.extend([np.full_like(static,np.nan)]*2)
            continue
        # Nearest actual sample to each offset.
        end=np.abs(t[:,None]-(t[starts]+lag)[None,:]).argmin(axis=0)
        delta=features[end]-features[starts]
        parts.extend((summarize(delta),summarize(abs(delta))))
    return np.concatenate(parts)

def fit(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        mu=np.nanmean(x,axis=0)
        scale=np.nanstd(x,axis=0)
    valid=np.isfinite(scale)&(scale>.015)
    center=np.nan_to_num(mu)
    scale=np.where(valid,scale,1.)
    norm=np.clip(np.nan_to_num((x-center)/scale),-4,4)[:,valid]
    differences=norm[1::2]-norm[::2]
    # Paired ridge minimizing squared errors to a unit difference, with L2 regularization.
    weights=differences.T@np.linalg.solve(differences@differences.T+np.eye(2),np.ones(2))
    return center,scale,valid,weights

def predict(model,row):
    if row is None:return None,None
    c,s,valid,w=model
    score=float(np.clip(np.nan_to_num((row-c)/s),-4,4)[valid]@w)
    return int(score>0) if abs(score)>1e-8 else None, score

def metrics(pred):
    truth=[r[3] for r in ROWS];n=len(truth);covered=sum(p is not None for p in pred)
    right=[p==y for p,y in zip(pred,truth)]
    f1=[2*sum(a==b==c for a,b in zip(pred,truth))/(pred.count(c)+truth.count(c)) for c in (0,1)]
    return dict(top1=sum(right),n=n,top3=covered,top5=covered,binary_alternatives=2,macro_f1=np.mean(f1),coverage=covered/n,abstentions=n-covered,conditional_accuracy=sum(right)/covered if covered else None,
            correct_pairs=sum(all(right[2*i:2*i+2]) for i in (0,1)),correct_by_source={s:sum(a and r[0]==s for r,a in zip(ROWS,right)) for s in ('HandUp','UNCuyo')},
            correct_by_predicate={s:sum(a and r[2]==s for r,a in zip(ROWS,right)) for s in ('entender','gustar')},
            correct_by_polarity={str(c):sum(a and r[3]==c for r,a in zip(ROWS,right)) for c in (0,1)},predictions=pred)

def load(folder,a,i):
    with np.load(folder/a/f'{i}.npz',allow_pickle=False) as z:return dict(z)

def main():
    p=argparse.ArgumentParser();p.add_argument('poses',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    train=[load(a.poses,'Cuaderno',i) for i in range(6)]
    dev=[load(a.poses,s,i) for s,i,*_ in ROWS]
    out=dict(rows=ROWS,dev_geometry=[dict(samples=len(q['t']),extract_seconds=float(q['seconds']),shoulders_frames=int(q['mask'][:,11:13].all(axis=1).sum()),face_frames=int(q['mask'][:,75:].any(axis=1).sum()),hands_frames=int(q['mask'][:,33:75].any(axis=1).sum())) for q in dev])
    for name in ['reloj_mascaras','geometria_estatica','geometria_temporal']:
        features=[describe(z,'real',i,name) for i,z in enumerate(train)]
        models={v:fit(np.stack([features[i] for i in ii])) for v,ii in TRAIN.items()}
        out[name]=dict(fit_digest={v:hashlib.sha256(b''.join(z.tobytes() for z in m)).hexdigest() for v,m in models.items()})
        for mode in MODES:
            times=[];scores=[];pred=[]
            for i,(_,_,v,_) in enumerate(ROWS):
                q=dev[i^1 if mode=='wrong_clip' else i]
                start=time.perf_counter()
                f=describe(q,mode,i,name)
                value,score=predict(models[v],f)
                times.append(1e3*(time.perf_counter()-start));pred.append(value);scores.append(score)
            out[name][mode]=dict(**metrics(pred),scores=scores,latency_median_ms=float(np.median(times)))
    out['process_peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    a.out.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':main()
