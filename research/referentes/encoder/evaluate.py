"""Frozen cross-lingual representation and source-alignment study. Requires onnx, onnxruntime and numpy."""
import argparse
import hashlib
import json
import resource
import time
import warnings
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto

MODES=('original','static','shuffle','reverse','blank','mask_only','no_face','no_body','no_contact','no_hands')
def session(weights):
    m=onnx.load(weights)
    head=next(x for x in m.graph.node if x.name=='/m/head/MatMul')
    hidden=head.input[0]
    m.graph.output.append(helper.make_tensor_value_info(hidden,TensorProto.FLOAT,[1,'T2',None]))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    s=ort.InferenceSession(m.SerializeToString(),opt,providers=['CPUExecutionProvider'])
    official=ort.InferenceSession(str(weights),opt,providers=['CPUExecutionProvider'])
    return s,official,hidden

def sig(v,mode,s,hidden,key):
    x=v['sf'].copy();c=v['contact'].copy();n=len(x)
    if mode in ('static','shuffle','reverse'):
        ids=np.full(n,n//2) if mode=='static' else np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],'big')).permutation(n) if mode=='shuffle' else np.arange(n)[::-1]
        x=x[ids];c=c[ids]
    elif mode=='blank':x[:]=0;c[:]=np.nan
    elif mode=='mask_only':x[:,:352]=0;c[:]=np.nan
    elif mode=='no_face':x[:,12:268]=0;x[:,353]=0;c[:,:,:7]=np.nan
    elif mode=='no_body':x[:,:12]=0;x[:,352]=0;c[:,:,7:11]=np.nan
    elif mode=='no_contact':c[:]=np.nan
    elif mode=='no_hands':x[:,268:352]=0;x[:,354:]=0;c[:]=np.nan
    visible=np.any(x[:,354:]>0,axis=1)
    quality=[n/15.,np.mean(visible)]
    # Presence of geometry is an explicit deployment gate. The no-hands control records this policy.
    if not visible.any() or not np.any(x[:,268:352]):
        return None,None,np.array(quality)
    z=s.run([hidden],{'feats':x[None].astype(np.float32)})[0][0]
    use=visible[np.linspace(0,n-1,len(z)).round().astype(int)]
    if not use.any():use[:]=True
    ix=np.arange(len(z))
    core=use&(ix>=len(z)*.25)&(ix<len(z)*.75)
    a=np.r_[z[use].mean(0),z[core if core.any() else use].mean(0)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        q=np.nanquantile(c,[.25,.50,.75],axis=0)
    return a, np.r_[q[1].ravel(),(q[2]-q[0]).ravel()],np.array(quality)

def fit_stats(a,b,i,center):
    rows=[[v[j][i] for j in v if v[j][i] is not None] for v in (a,b)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        ca,cb=(np.nanmedian(x,axis=0) for x in rows)
        ca=np.nan_to_num(ca);cb=np.nan_to_num(cb)
        united=np.vstack([np.array(r)-z for r,z in zip(rows,(ca,cb))])
        sd=np.nanstd(united,axis=0)
    sd=np.nan_to_num(sd,nan=1.)
    floor=.1 if i==1 else np.quantile(sd,.25)
    # Encoder feature magnitudes are learned and retained; contact geometry has independent native distances.
    scale=np.maximum(sd,max(floor,.01)) if i==1 else 1.
    return ca if center or i==1 else ca*0,cb if center or i==1 else cb*0,scale

def one_distance(u,v,st):
    if u is None or v is None:return np.nan
    ca,cb,scale=st
    mask=np.isfinite(u)&np.isfinite(v)
    if not mask.any():return np.nan
    a=((u-ca)/scale)[mask];b=((v-cb)/scale)[mask]
    if not np.linalg.norm(a) or not np.linalg.norm(b):return np.nan
    return float(1-a@b/(np.linalg.norm(a)*np.linalg.norm(b)))

def rankings(templates,queries,par,st):
    out={}
    w,_=par
    for q,v in queries.items():
        scores={}
        for j,u in templates.items():
            d=[one_distance(u[i],v[i],st[i]) for i in (0,1)]
            terms=[(weight,val) for weight,val in zip((w,1-w),d) if weight>0 and np.isfinite(val)]
            if terms:scores[j]=sum(a*b for a,b in terms)/sum(a for a,_ in terms)
        out[q]=sorted(scores,key=lambda k:(scores[k],k))
    return out

def metrics(r):
    Y=list(r);n=len(Y);cov=sum(bool(v) for v in r.values());top1=sum(bool(v) and k==v[0] for k,v in r.items())
    f1=[]
    for k in Y:
        hits=int(bool(r[k]) and r[k][0]==k)
        f1.append(2*hits/(1+sum(bool(v) and v[0]==k for v in r.values())))
    return dict(n=n,top1=top1,top3=sum(k in v[:3] for k,v in r.items()),top5=sum(k in v[:5] for k,v in r.items()),mrr=float(np.mean([0 if k not in v else 1/(v.index(k)+1) for k,v in r.items()])),coverage=cov/n,abstentions=n-cov,conditional_accuracy=top1/cov if cov else None,macro_f1=float(np.mean(f1)),by_class={k:{'n':1,'predicted':v[0] if v else None,'rank':1+v.index(k) if k in v else None} for k,v in r.items()})

def all_stats(a,b,center):return [fit_stats(a,b,i,center) for i in (0,1)]
def load_set(p,manifest,split):
    ids={r['id'] for r in manifest if r['split']==split}
    bank={}
    for side in ('A','B'):
        d={}
        for f in sorted((p/split/side).glob('*.npz')):
            if f.stem not in ids:continue
            with np.load(f,allow_pickle=False) as v:d[f.stem]=dict(v)
        bank[side]=d
    assert set(bank['A'])==set(bank['B'])
    return bank

def main():
    p=argparse.ArgumentParser()
    for k in ('weights','manifest','features','out'):p.add_argument(k,type=Path)
    p.add_argument('--split',default='development')
    a=p.parse_args()
    assert hashlib.sha256(a.weights.read_bytes()).hexdigest()=='59f47f5dc7ffc02f00df6b0563bead2eca0de15b4bd96851b0c690ab8f58e805'
    mf=json.loads(a.manifest.read_text())
    train=load_set(a.features,mf,'alignment');dev=load_set(a.features,mf,a.split)
    s,official,hidden=session(a.weights)
    first=next(iter(train['A'].values()))['sf'][None]
    assert np.array_equal(s.run(['logprobs'],{'feats':first})[0],official.run(None,{'feats':first})[0])
    def encode(data,mode):return {k:sig(v,mode,s,hidden,k) for k,v in data.items()}
    A=encode(train['A'],'original');B=encode(train['B'],'original')
    grid=[(w,c) for w in (1.,.75,.5,.25,0.) for c in (False,True)]
    training={}
    for h in grid:
        r={}
        for k in A:
            aa={j:v for j,v in A.items() if j!=k};bb={j:v for j,v in B.items() if j!=k}
            rr=rankings(A,{k:B[k]},h,all_stats(aa,bb,h[1]))
            r.update(rr)
        training[h]=metrics(r)
    best=max(grid,key=lambda h:tuple(training[h][k] for k in ('top1','top3','mrr')))
    stats=all_stats(A,B,best[1]);dA=encode(dev['A'],'original')
    res={'fit_n':len(A),'fit_pairs_with_hand':sum(A[k][0] is not None and B[k][0] is not None for k in A),'selected':best,'cv_candidates':[{'weight':k[0],'center':k[1],**{x:v[x] for x in ('n','top1','top3','top5','mrr')}} for k,v in training.items()]}
    for h in {'selected':best,'encoder_only':(1.,best[1]),'contact_only':(0.,best[1])}.items():
        name,par=h;res[name+'_scores']={}
        for mode in MODES:
            start=time.perf_counter()
            dB=encode(dev['B'],mode)
            rr=rankings(dA,dB,par,stats)
            res[name+'_scores'][mode]={**metrics(rr),'elapsed_sec':time.perf_counter()-start}
    dB=encode(dev['B'],'original')
    scaler=np.maximum(np.std([v[2] for v in A.values()],axis=0),.01)
    res['time_mask_only']=metrics({k:sorted(dA,key=lambda j:np.linalg.norm((v[2]-dA[j][2])/scaler)) for k,v in dB.items()})
    rr=rankings(dA,dB,best,stats);labels=sorted(rr)
    res['wrong_clip']=metrics({k:rr[labels[(idx+1)%len(labels)]] for idx,k in enumerate(labels)})
    res['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res['raw']={k:{side:{i:{'sha':str(w['sha256']),'n_frames':len(w['sf']),'geometry_seconds':float(w['seconds']),'frames_with_hand':int(np.any(w['sf'][:,354:]>0,axis=1).sum())} for i,w in v.items()} for side,v in group.items()} for k,group in [('fit',train),(a.split,dev)]}
    a.out.write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
