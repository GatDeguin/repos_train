"""Cross-source isolated-to-greeting lookup; compare whole and bounded subintervals."""
import argparse,hashlib,json,resource,time
from pathlib import Path
import numpy as np

MODES=['real','static','shuffle','reverse','blank','mask_only','wrong_clip']
def transformed(item,mode,seed):
    x=item['xy'].copy();m=item['mask'].copy()
    if mode=='blank':
        x[:]=0;m[:]=False
    elif mode=='mask_only':x[:]=0
    elif mode=='static':
        i=len(x)//2;x[:]=x[i].copy();m[:]=m[i].copy()
    elif mode=='shuffle':
        order=np.random.default_rng(1206+seed).permutation(len(x));x=x[order];m=m[order]
    elif mode=='reverse':x=x[::-1];m=m[::-1]
    return x,m

def describe(item,mode,seed,template):
    x,m=transformed(item,mode,seed)
    feat=[]
    # Both wrists, face-relative hand position, and hand-internal geometry. Camera chirality is latent.
    for raw,mask in zip(x,m):
        if not mask[0] or not mask[33:75].any() or not np.any(raw[33:75]): continue
        handed=[]
        for start in (33,54):
            hand=raw[start:start+21];visible=mask[start:start+21]
            if not visible.all():continue
            radius=np.linalg.norm(hand[9]-hand[0])
            if radius<=1e-4:continue
            xy=(hand-hand[0])/radius
            pair=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)[np.triu_indices(21,1)]
            ref=np.r_[hand[0]-raw[0], hand[[4,8,12,16,20]].mean(axis=0)-raw[0]]
            # Remove horizontal mirror sign but keep vertical order and shape.
            ref[::2]=np.abs(ref[::2])
            handed.append((hand[0,1],np.r_[.60*ref, .40*pair]))
        if not handed:continue
        handed.sort(key=lambda h:h[0]);feat.append(handed[0][1])
    if len(feat)<3: return None
    feats=np.stack(feat)
    if template:
        k=len(feats)//10
        if k:feats=feats[k:-k]
    return feats

def grid(x):
    return x[np.linspace(0,len(x)-1,12).round().astype(int)]
def dist(a,b):
    # Equal weight within each geometric block independent of number of joint pairs.
    A,B=grid(a),grid(b)
    c=np.mean(np.abs(A[:,None,:4]-B[None,:,:4]),axis=2)+np.mean(np.abs(A[:,None,4:]-B[None,:,4:]),axis=2)
    n,m=c.shape; d=np.full((n+1,m+1),np.inf);d[0,0]=0
    for i in range(n):
        for j in range(m):d[i+1,j+1]=c[i,j]+min(d[i,j],d[i+1,j],d[i,j+1])
    return d[-1,-1]/n
def search(t,q,subset):
    ts=[]
    for f in ([.3,.45,.6,.75,1.] if subset else [1.]):
        n=max(3,round(len(q)*f))
        for start in np.unique(np.linspace(0,len(q)-n,7).round().astype(int)):
            ts.append((dist(t,q[start:start+n]),[int(start),int(start+n),len(q)]))
    return min(ts)
def read(folder):return {i:dict(np.load(folder/(str(i)+'.npz'),allow_pickle=False)) for i in range(3)}
def metrics(ranks):
    pred=[r[0] if r else None for r in ranks];c=sum(y==k for k,y in enumerate(pred));n=sum(y is not None for y in pred)
    return dict(top1=c,top3=sum(i in r for i,r in enumerate(ranks)),n=len(pred),coverage=n/len(pred),abstentions=len(pred)-n,macro_f1=float(np.mean([2*int(y==i)/(1+pred.count(i)) for i,y in enumerate(pred)])),conditional_accuracy=c/n if n else None,ranks=ranks)
def main():
    p=argparse.ArgumentParser();p.add_argument('poses',type=Path);p.add_argument('out',type=Path);p.add_argument('--dev',choices=['Cuaderno','Conecta'],required=True);a=p.parse_args()
    fit,dev=read(a.poses/'HandUp'),read(a.poses/a.dev);refs={i:describe(v,'real',i,True) for i,v in fit.items()};out={};start=time.perf_counter()
    for name,subset in [('whole',False),('subinterval',True)]:
        out[name]={}
        for mode in MODES:
            ranks=[];windows=[]
            for i in range(3):
                q=describe(dev[(i+1)%3 if mode=='wrong_clip' else i],mode,i,False)
                distances={k:search(t,q,subset) for k,t in refs.items() if t is not None and q is not None}
                ranks.append(sorted(distances,key=distances.get));windows.append({k:z[1] for k,z in distances.items()})
            out[name][mode]=metrics(ranks)
            if mode=='real':out[name][mode]['alternative_windows']=windows
    def duration(v):return [v['t'][-1],v['mask'][:,33:75].any(axis=1).mean()]
    geom=np.array(list(map(duration,fit.values())));scale=np.maximum(.01,geom.std(axis=0))
    out['duration_visibility']=metrics([np.argsort(np.linalg.norm((geom-duration(dev[i]))/scale,axis=1)).tolist() for i in range(3)])
    out['qc']={src:{i:dict(sha256=str(v['sha']),sampled_frames=len(v['t']),one_or_more_hands=int(v['mask'][:,33:75].any(axis=1).sum()),extraction_seconds=float(v['seconds'])) for i,v in d.items()} for src,d in [('HandUp',fit),(a.dev,dev)]}
    out['scoring_seconds']=time.perf_counter()-start;out['peak_rss_KiB_score_linux']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    a.out.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
