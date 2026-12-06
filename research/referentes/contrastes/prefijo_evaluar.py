"""Classify the presence of a time-specific greeting on a distinct collection."""
import argparse,json,time
from pathlib import Path
import numpy as np
from evaluar import describe,dist,MODES

def segment(x,lower,upper):
    start=min(len(x)-3,max(0,round(len(x)*lower)))
    end=min(len(x),max(start+3,round(len(x)*upper)))
    return x[start:end]
def rank(t,q,localized):
    if not localized:return dist(t,q)
    T=segment(t,.20,.55)
    return min(dist(T,segment(q,a,a+.5)) for a in np.linspace(0,.5,6))

def report(pred):
    y=[0,0,0,1,1,1]
    hit=sum(a==b for a,b in zip(y,pred));n=sum(a is not None for a in pred)
    return dict(n=6,accurate=hit,predictions=pred,coverage=n/6,abstentions=6-n,conditional_accuracy=hit/n if n else None,macro_f1=np.mean([2*sum(a==b==c for a,b in zip(y,pred))/(3+pred.count(c)) for c in [0,1]]),by_class={str(c):{'correct':sum(a==b==c for a,b in zip(y,pred)),'n':3} for c in [0,1]})
def read(path,n):return [dict(np.load(path/(str(i)+'.npz'))) for i in range(n)]
def main():
    a=argparse.ArgumentParser();a.add_argument('poses',type=Path);a.add_argument('out',type=Path);args=a.parse_args()
    src,dev=read(args.poses/'Cuaderno',5),read(args.poses/'HandUp',6)
    y=np.array([0,0,0,1,1]);refs=[describe(v,'real',i,False) for i,v in enumerate(src)]
    metrics={};started=time.perf_counter()
    for key,local in [('whole',False),('localized',True)]:
        metrics[key]={}
        for mode in MODES:
            pred=[]
            for i in range(6):
                q=describe(dev[(i+3)%6 if mode=='wrong_clip' else i],mode,i,False)
                if q is None:pred.append(None);continue
                d=np.array([np.nan if ref is None else rank(ref,q,local) for ref in refs]);cost=[float(np.nanmean(d[y==c])) for c in [0,1]]
                pred.append(None if not np.isfinite(cost).all() or abs(cost[0]-cost[1])<1e-8 else int(np.argmin(cost)))
            metrics[key][mode]=report(pred)
    def nuisance(v):return np.array([v['t'][-1],v['mask'][:,33:75].any(axis=1).mean()])
    x=np.stack(list(map(nuisance,src)));s=np.maximum(np.std(x,axis=0),.01)
    pred=[int(np.argmin([np.mean(np.linalg.norm((x[y==c]-nuisance(v))/s,axis=1)) for c in [0,1]])) for v in dev]
    metrics['duration_visibility']=report(pred)
    metrics['qc']={k:[dict(source_sha256=str(v['sha']),frames=len(v['t']),hand_frames=int(v['mask'][:,33:75].any(axis=1).sum())) for v in arr] for k,arr in [('fit',src),('new_development',dev)]}
    metrics['elapsed_scoring_seconds']=time.perf_counter()-started
    args.out.write_text(json.dumps(metrics,indent=2)+'\n')
if __name__=='__main__':main()
