"""Weak number agreement in a continuous TRAIN-derived catalog; pair-balanced conditional learning."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import re
import resource
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binomtest
import t116_causal_relational as native

MODES=('original','static','shuffle','reverse','blank','mask_only')
HANDS=[(7,11,15,19,23,27),(28,32,36,40,44,48)]

def digest(s): return hashlib.sha256(s.encode()).hexdigest()

def read_pose(cache,row):
    p=cache/(digest(row['id'])+'.npz')
    if not p.is_file():return None
    with np.load(p) as d:
        obs=(d['xy'],d['mask'],str(d['sha']),int(d['nbytes']),None,float(d['fps']))
    return obs if native.old.valid(native.n.fixed(obs)) else None

def features(data,mode,key):
    x,m,fps=native.n.transformed(data,mode,key)
    # Visible wrist/fingertip trajectories with shoulder-centred coordinates. Missing points never give a velocity.
    frames=len(x)
    nuisance=np.array([np.log1p(frames/fps),m[:,7:28].mean(),m[:,28:49].mean(),m[:,49:].mean()])
    usable=(m[:,:7].any(axis=1)&m[:,7:49].any(axis=1))
    if np.count_nonzero(usable)<3 or np.max(np.abs(x[:,7:49]))<1e-6:
        return None,None,nuisance
    motion=[]
    posture=[]
    for points in HANDS:
        for axis in (0,1):
            cols=x[:,points,axis]; ok=m[:,points]
            for lag in (.10,.25,.50,.75):
                step=min(frames-1,max(1,round(fps*lag)))
                d=cols[step:]-cols[:-step]
                good=ok[step:] & ok[:-step]
                valid=d[good]
                moments=np.quantile(np.abs(valid),[.5,.85]) if len(valid) else (0.,0.)
                # Opposite signs at consecutive lags measure back-and-forth articulation.
                if len(d)>step:
                    g=good[step:]&good[:-step]
                    reversal=float(np.mean(np.maximum(-d[step:][g]*d[:-step][g],0))) if g.any() else 0.
                else: reversal=0.
                motion.extend([*moments,np.sqrt(reversal)])
            for col in (0,1,2,3,4,5):
                val=cols[ok[:,col],col]
                posture.extend(np.quantile(val,[.25,.5,.75]) if len(val) else [0.]*3)
    return np.array(motion),np.array(posture),nuisance

def fit(rows,X):
    data=np.array([X[r[t]['id']] for r in rows for t in ('sg','pl')])
    scale=np.maximum(data.std(axis=0),.02);center=data.mean(axis=0)
    delta=np.clip((data[1::2]-center)/scale,-6,6)-np.clip((data[::2]-center)/scale,-6,6)
    def objective(w):
        score=delta@w
        return np.logaddexp(0,-score).mean()+.25*(w@w), -(delta.T@expit(-score))/len(score)+.5*w
    sol=minimize(objective,np.zeros(delta.shape[1]),jac=True,method='L-BFGS-B')
    if not sol.success:raise ValueError(sol.message)
    w=sol.x
    return lambda v: None if v is None else float(np.clip((v-center)/scale,-6,6)@w),dict(weight_sha256=hashlib.sha256(w.tobytes()).hexdigest(),dimensions=len(w))

def report(rows,scores):
    hits=[];tp=collections.Counter();pred=collections.Counter(); truth=collections.Counter();groups=collections.defaultdict(lambda:[0,0]);ties=0
    for r in rows:
        a,b=(scores.get(r[t]['id']) for t in ('sg','pl'))
        if a is not None and b is not None:
            hits.append(int(b>a));ties+=int(abs(b-a)<1e-10)
        for t,s,y in [('sg',a,0),('pl',b,1)]:
            truth[y]+=1
            if s is None or abs(s)<1e-10:continue
            c=int(s>0);pred[c]+=1;tp[y]+=int(c==y)
            g=digest(r[t]['group'])[:12];groups[g][0]+=int(c==y);groups[g][1]+=1
    n=len(rows)*2;cov=sum(pred.values())
    return dict(pairs=len(rows),pairs_scored=len(hits),plural_above_singular=sum(hits),pair_ties=ties,binomial_p_one_sided_descriptive=float(binomtest(sum(hits),len(hits),.5,alternative='greater').pvalue) if hits and not ties else None,
                clips=n,top1=sum(tp.values()),coverage=cov/n,abstentions=n-cov,conditional_accuracy=sum(tp.values())/cov if cov else None,
                macro_f1=float(np.mean([2*tp[y]/(truth[y]+pred[y]) for y in (0,1)])),by_label={str(y):dict(n=truth[y],correct=tp[y],predicted=pred[y]) for y in (0,1)},by_recording_hash=dict(groups))

def main():
    p=argparse.ArgumentParser()
    for arg in ('manifest','cache','annotations','checkpoint','out'):p.add_argument(arg,type=Path)
    a=p.parse_args()
    bank=json.loads(a.manifest.read_text()); started=time.perf_counter()
    raw={}
    for label in ('fit','development'):
        for row in bank[label]:
            for t in ('sg','pl'):
                r=row[t];raw[r['id']]=read_pose(a.cache,r)
    rows={k:[r for r in bank[k] if all(raw[r[t]['id']] is not None for t in ('sg','pl'))] for k in ('fit','development')}
    fit_ids=[r[t]['id'] for r in rows['fit'] for t in ('sg','pl')]
    dev_ids=[r[t]['id'] for r in rows['development'] for t in ('sg','pl')]
    data={k:features(raw[k],'original',k) for k in fit_ids}
    rows['fit']=[r for r in rows['fit'] if all(data[r[t]['id']][0] is not None for t in ('sg','pl'))]
    out={'fit_pairs':len(rows['fit']),'admitted_dev_pairs':len(rows['development']),'models':{}}
    out['admitted_recordings']={k:len({r[t]['group'] for r in v for t in ('sg','pl')}) for k,v in rows.items()}
    out['dev_lemmas']=len({r['lemma'] for r in rows['development']})
    feat={mode:{k:features(raw[k],mode,k) for k in dev_ids} for mode in MODES}
    for f,name in enumerate(('motion','posture','duration_visibility')):
        model,meta=fit(rows['fit'],{k:v[f] for k,v in data.items()})
        out['models'][name]={'parameters':meta}
        for mode,values in feat.items():
            scores={k:model(q[f]) for k,q in values.items()}
            out['models'][name][mode]=report(rows['development'],scores)
    # Frozen native T116 readout with oracle noun alternatives. Deduced threshold is natural equality.
    with np.load(a.checkpoint,allow_pickle=False) as cp:
        vocab=[tuple(y) for y in json.loads(cp['vocab_json'].item())]
        S=(cp['scale'],cp['projection']);P,C,B=cp['P'],cp['C'],cp['B']
    with a.annotations.open() as stream:
        comments={r['id']:r['text'] for r in csv.DictReader(stream) if r['id'] in dev_ids}
    arts={'el','la','un','una','los','las','unos','unas'}
    def phrase(k):
        w=re.findall(r'[^\W\d_]+',comments[k].lower(),re.UNICODE)
        i=next(i for i,x in enumerate(w) if x in arts)
        return ' '.join(w[i:i+2])
    contrasts={}
    for row in rows['development']:
        i,j=[row[t]['id'] for t in ('sg','pl')]
        y=native.prev.targets([{'text':phrase(i)},{'text':phrase(j)}],vocab)
        contrasts[i]=contrasts[j]=y[1]-y[0]
    base=out['models']['T116_oracle_noun']={}
    for mode in MODES:
        scores={}
        for k in dev_ids:
            x,m,rate=native.n.transformed(raw[k],mode,k)
            z=native.n.encode_local(native.n.local(x,m,rate),S)
            logits=native.n.forward(*native.n.pad([z]),P,C)[0][0]+B
            scores[k]=float(logits@contrasts[k])
        base[mode]=report(rows['development'],scores)
    out['peak_rss_KiB_linux']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out['seconds']=time.perf_counter()-started
    a.out.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':main()
