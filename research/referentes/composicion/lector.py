"""Cross-source prototypes of hand configuration; no inference input contains the source label."""
import argparse,hashlib,json,time,resource
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from score import observation,distances

CLASSES=tuple(range(1,11))
MODES=('original','static','shuffle','reverse','blank','mask_only','donor')
TIPS=[0,2,4,5,8,9,12,13,16,17,20]
TRI=np.triu_indices(len(TIPS),1)
def view(v,mode,key):
    x=v['coords'].copy()
    if mode=='static':x[:]=x[len(x)//2].copy()
    elif mode=='reverse':x=x[::-1]
    elif mode=='shuffle':x=x[np.random.default_rng(617).permutation(len(x))]
    elif mode=='blank':x[:]=np.nan
    elif mode=='mask_only':x[np.isfinite(x)]=0
    return x
def describe(raw,hw):
    out=[]
    for frame in raw:
        hands=frame[np.isfinite(frame).all(axis=(1,2))]
        if not len(hands):continue
        h=hands[np.argmin(hands[:,0,1])].astype(float)
        h[:,[0,2]]*=hw[1]/hw[0];h[:,2]*=.4
        sc=np.linalg.norm(h[9]-h[0]);h-=h[0].copy()
        if sc<1e-5:continue
        h/=sc
        d=np.linalg.norm(h[np.array(TIPS)[TRI[0]]]-h[np.array(TIPS)[TRI[1]]],axis=1)
        flex=[]
        for joints in [(0,1,2,3,4),(0,5,6,7,8),(0,9,10,11,12),(0,13,14,15,16),(0,17,18,19,20)]:
            bones=np.diff(h[list(joints)],axis=0)
            b=bones/np.maximum(np.linalg.norm(bones,axis=1,keepdims=True),1e-6)
            flex.extend(np.sum(b[:-1]*b[1:],axis=1))
            flex.append(np.linalg.norm(h[joints[-1]]-h[joints[1]])/max(1e-6,np.linalg.norm(bones[1:],axis=1).sum()))
        out.append(np.r_[d,flex])
    if not out:return None
    x=np.array(out)
    return x[np.linspace(0,len(x)-1,min(64,len(x))).round().astype(int)]
def dd(a,b):
    # Weight relative length and flexion blocks equally, independently of their dimensions.
    return .5*cdist(a[:,:55],b[:,:55],'cityblock')/55+.5*cdist(a[:,55:],b[:,55:],'cityblock')/20
def train(sources):
    sets=[{k:describe(v['coords'],v['hw']) for k,v in source.items()} for source in sources]
    prot={k:[] for k in CLASSES}
    for i,A in enumerate(sets):
        B=sets[1-i]
        for k,P in A.items():
            if P is None or B[k] is None:continue
            nearest=np.sort(dd(P,B[k]),axis=1)[:,:min(3,len(B[k]))].mean(1)
            competitor=np.stack([dd(P,Q).min(1) for j,Q in B.items() if j!=k and Q is not None]).min(0)
            margin=competitor-nearest
            order=np.argsort(-margin,kind='stable')
            kept=[]
            for j in order:
                if all(abs(j-old)>1 for old in kept):kept.append(int(j))
                if len(kept)==4:break
            prot[k].append(P[kept])
    if any(not v for v in prot.values()):raise ValueError('missing numeric template')
    return {k:np.concatenate(v) for k,v in prot.items()}
def evidence(x,proto):
    if x is None:return None
    # Uniform number of valid observations; the clock is never an input to this classifier.
    samples=x[np.linspace(0,len(x)-1,32).round().astype(int)]
    d=np.stack([dd(samples,proto[k]).min(1) for k in CLASSES],axis=1)
    scores=[]
    for k in range(10):
        margin=np.min(np.delete(d,k,axis=1),axis=1)-d[:,k]
        windows=np.convolve(margin,np.ones(4)/4,mode='valid')
        scores.append(float(windows.max()))
    return scores
def summarize(rows,rankings):
    metrics={}
    for labels,sub in [(CLASSES,'ten'),((2,3),'two')]:
        rr={name:[k for k in ranks if k in labels] for name,ranks in rankings.items()}
        y={r['name']:r['number'] for r in rows}
        emit=sum(bool(r) for r in rr.values());correct=sum(bool(r) and r[0]==y[k] for k,r in rr.items())
        macro=[]
        for c in sorted(set(y.values())):
            tp=sum(bool(r) and r[0]==y[k]==c for k,r in rr.items())
            macro.append(2*tp/(sum(v==c for v in y.values())+sum(bool(r) and r[0]==c for r in rr.values())))
        metrics[sub]=dict(n=len(rr),top1=correct,top3=sum(y[k] in r[:3] for k,r in rr.items()) if sub=='ten' else None,top5=sum(y[k] in r[:5] for k,r in rr.items()) if sub=='ten' else None,macro_f1_over_present_values=float(np.mean(macro)),coverage=emit/len(rr),abstentions=len(rr)-emit,conditional=correct/emit if emit else None,ranking=rr)
    return metrics
def main():
    p=argparse.ArgumentParser()
    for k in ('a','b','queries','output'):p.add_argument(k,type=Path)
    p.add_argument('--contexts',nargs='+',choices=['horas','nosotros','ellos','aislado'],required=True);a=p.parse_args()
    t=time.perf_counter()
    bank=[{k:dict(np.load(f/(str(k)+'.npz'),allow_pickle=False)) for k in CLASSES} for f in (a.a,a.b)]
    prot=train(bank);dtw={k:observation(v,'real') for k,v in bank[0].items()}
    nuisance=np.array([[len(v['time'])/12,np.isfinite(v['coords'][:,:,0,0]).any(1).mean()] for v in bank[0].values()])
    sd=np.maximum(nuisance.std(0),.001)
    rows=[dict(name=f'{c}_{d}',number=d,other=f'{c}_{5-d}') for c in a.contexts for d in (2,3)]
    Q={r['name']:dict(np.load(a.queries/(r['name']+'.npz'),allow_pickle=False)) for r in rows}; out={}
    for mode in MODES:
        ranks={m:{} for m in ('geometry','DTW','duration_mask')}
        for r in rows:
            name=r['name'];q=Q[r['other'] if mode=='donor' else name];x=view(q,mode,name)
            s=evidence(describe(x,q['hw']),prot)
            ranks['geometry'][name]=[] if s is None else [CLASSES[j] for j in np.argsort(-np.array(s),kind='stable')]
            frame=dict(q,coords=x)
            desc=observation(frame,'real')
            ranks['DTW'][name]=[] if desc is None else sorted(CLASSES,key=lambda k:distances(desc,dtw[k],'sequence_dtw'))
            n=np.array([float(q['duration']),np.isfinite(x[:,:,0,0]).any(1).mean()])
            ranks['duration_mask'][name]=[CLASSES[j] for j in np.argsort(np.linalg.norm((nuisance-n)/sd,axis=1),kind='stable')]
        for m,tbl in ranks.items():out.setdefault(m,{})[mode]=summarize(rows,tbl)
    out['elapsed_seconds']=time.perf_counter()-t
    out['peak_rss_KiB_linux']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out['fitted_templates_sha256']=hashlib.sha256(b''.join(prot[k].tobytes() for k in CLASSES)).hexdigest()
    out['inputs']={s:{str(k):str(v['sha256']) for k,v in bank[n].items()} for n,s in enumerate(('fit_cedeti','fit_handup'))}
    a.output.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
