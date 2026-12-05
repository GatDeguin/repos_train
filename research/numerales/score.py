"""One template per concept. No word-specific thresholds or frame-level train/validation split."""
import argparse
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np

CLASSES = list(range(1, 11))
MODES = ('real','static','shuffled','reversed','blank','mask_only')
PAIR = np.triu_indices(21, 1)

def read(folder):
    return {label:dict(np.load(folder / f'{label}.npz',allow_pickle=False)) for label in CLASSES}

def observation(video, mode):
    raw = video['coords'].copy()
    if mode == 'shuffled':
        raw = raw[np.random.default_rng(240601).permutation(len(raw))]
    elif mode == 'reversed':
        raw = raw[::-1]
    elif mode == 'blank':
        raw[:] = np.nan
    elif mode == 'mask_only':
        raw[np.isfinite(raw)] = 0
    elif mode == 'static':
        raw[:] = raw[len(raw)//2].copy()
    result = []
    for frame in raw:
        found = frame[np.isfinite(frame).all(axis=(1,2))]
        if len(found) == 0:
            continue
        hand = found[np.argmin(found[:,0,1]),:,:2].astype(float)
        hand[:,0] *= video['hw'][1] / video['hw'][0]
        scale = np.linalg.norm(hand[9]-hand[0])
        if scale < 1e-5:
            continue
        result.append((hand-hand[0])/scale)
    if not result:
        return None
    poses = np.stack(result)
    # Pool contiguous observations, leaving missing frames out of geometry comparisons.
    bins = np.concatenate([np.median(x,axis=0)[None] for x in np.array_split(poses,min(8,len(poses)))])
    delta = np.diff(bins,axis=0,prepend=bins[:1])
    lengths = np.linalg.norm(bins[:,PAIR[0],:]-bins[:,PAIR[1],:],axis=2)
    return bins,delta,lengths

def distances(a,b,method):
    if method == 'static_median':
        return float(np.mean(np.abs(np.median(a[2],axis=0)-np.median(b[2],axis=0))))
    P,D,L = a
    Q,E,M = b
    shape = np.mean(np.abs(L[:,None]-M[None,:]),axis=-1)
    best = []
    for flip in (1,-1):
        axes = np.array([flip,1])
        point = np.mean(np.abs(P[:,None]*axes-Q[None,:]),axis=(2,3))
        delta = np.mean(np.abs(D[:,None]*axes-E[None,:]),axis=(2,3))
        cost = shape + .35*point + .20*delta
        n,m = cost.shape
        table = np.full((n+1,m+1),np.inf)
        table[0,0] = 0
        for i in range(n):
            for j in range(m):
                table[i+1,j+1] = cost[i,j]+min(table[i,j+1],table[i+1,j],table[i,j])
        best.append(table[-1,-1]/max(n,m))
    return float(min(best))

def metrics(rankings):
    by = {str(i):{'n':int(i in rankings),'top1':int(bool(rankings.get(i)) and rankings[i][0]==i)} for i in CLASSES}
    tp = sum(s['top1'] for s in by.values())
    n = len(rankings)
    n_pred = sum(bool(v) for v in rankings.values())
    macro = []
    for i in rankings:
        hits = by[str(i)]['top1']
        fp = sum(bool(v) and v[0]==i and k!=i for k,v in rankings.items())
        macro.append(2*hits/(1+hits+fp))
    return dict(n=n,top1=tp,top3=sum(k in v[:3] for k,v in rankings.items()),top5=sum(k in v[:5] for k,v in rankings.items()),macro_f1=float(np.mean(macro)) if n else None,coverage=n_pred/n if n else None,abstentions=n-n_pred,conditional_accuracy=tp/n_pred if n_pred else None,by_class=by,rankings=rankings)

def nuisance(video):
    visible=np.isfinite(video['coords'][:,:,0,0]).any(axis=1)
    return [video['total_frames']/float(video['fps']), visible.mean()]

def run(fit_dir,dev_dir,exclude):
    fit,dev=read(fit_dir),read(dev_dir)
    proto={i:observation(x,'real') for i,x in fit.items()}
    results={}
    for method in ('static_median','sequence_dtw'):
        controls={}
        for mode in MODES:
            start=time.perf_counter()
            rankings={}
            for label, video in dev.items():
                if label in exclude:
                    continue
                a=observation(video,mode)
                rankings[label]=[] if a is None else sorted((k for k,v in proto.items() if v is not None),key=lambda k:(distances(a,proto[k],method),k))
            controls[mode] = metrics(rankings)
            controls[mode]['total_scoring_seconds']=time.perf_counter()-start
        results[method]=controls
    features=np.array([nuisance(fit[k]) for k in CLASSES])
    scale=np.maximum(features.std(axis=0),1e-7)
    ranks={k:(np.argsort(np.linalg.norm((features-nuisance(v))/scale,axis=1),kind='stable')+1).tolist() for k,v in dev.items() if k not in exclude}
    results['duration_visibility_only']=metrics(ranks)
    results['input']={subset:{k:dict(sha256=str(v['sha256']),sampled_frames=len(v['coords']),hand_frames=int(np.isfinite(v['coords'][:,:,0,0]).any(axis=1).sum()),extract_seconds=float(v['seconds'])) for k,v in vs.items()} for subset,vs in [('fit',fit),('validation',dev)]}
    results['resource']={'score_peak_rss_KiB_linux':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'numpy':np.__version__,'python':platform.python_version(),'platform':platform.system()}
    results['excluded_validation']=exclude
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('fit',type=Path)
    p.add_argument('development',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--exclude',type=int,nargs='*',default=[])
    args=p.parse_args()
    args.output.write_text(json.dumps(run(args.fit,args.development,args.exclude),indent=2,ensure_ascii=False)+'\n')
