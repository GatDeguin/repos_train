"""Evaluate previously frozen Spanish generators and evidence ranker on predicate polarity."""
import argparse,hashlib,json,re,sys,time
from pathlib import Path
import numpy as np
from neg_evaluar import ROWS,load,metrics

OPTIONS={'entender':['entiendo','no entiendo'],'gustar':['me gusta','no me gusta']}
def regular(p,n=None):
    t=p['t'];step=float(np.median(np.diff(t)));grid=np.linspace(t[0],t[-1],n or max(2,round((t[-1]-t[0])/step)+1))
    sel=np.abs(t[:,None]-grid[None,:]).argmin(axis=0)
    return p['xy'][sel],p['mask'][sel],grid,t[-1]-t[0]+step
def winner(s):
    return int(np.argmax(s)) if abs(s[0]-s[1])>1e-7 else None
def fact(text,v):
    words=re.findall(r'[^\W\d_]+',text.casefold())
    stems=('entiend','entend','entiend') if v=='entender' else ('gust',)
    if not any(any(w.startswith(x) for x in stems) for w in words):return None
    return int(any(w in ('no','nunca','tampoco','jamás') for w in words))
def main():
    p=argparse.ArgumentParser()
    for arg in ('poses','t52_code','t52_weights','t116_project','t116_adapter','checkpoint','out'):p.add_argument(arg,type=Path)
    a=p.parse_args()
    sys.path[:0]=[str(a.t52_code),str(a.t116_project/'research'),str(a.t116_project/'tools'),str(a.t116_adapter)]
    from tokenizer import Tokenizer
    from net_numpy import NumpyNet
    from visual import change,features
    from run import pair_scores
    from external_scoring import from104
    import t116_causal_relational as model
    poses=[load(a.poses,source,i) for source,i,*_ in ROWS]
    qs=[regular(v,48) for v in poses]
    sp=Tokenizer((a.t52_weights/'text.model').read_bytes())
    out={}
    for ck in ('511203_ce_raw','511204_ce_raw'):
        weights=(a.t52_weights/(ck+'.safetensors')).read_bytes()
        assert hashlib.sha256(weights).hexdigest()==json.loads((a.t52_weights/'frozen.json').read_text())['models'][ck]['sha256']
        net=NumpyNet.from_bytes(weights);out[ck]={}
        for mode in ('original','static','shuffle','reverse','blank','zero','wrong_source'):
            forced=[];free=[];exact=[];times=[]
            for i,(_,_,v,y) in enumerate(ROWS):
                t=time.perf_counter();z=net.encode(features(change(qs[i],mode,'pol'+str(i),qs[i^1])))
                targets=[sp.encode(s)+[2] for s in OPTIONS[v]]
                forced.append(winner(pair_scores(net,z,targets)))
                text=sp.decode(net.greedy(z,limit=123)[0])
                free.append(fact(text,v));exact.append(text.casefold().strip(' .!?¡¿')==OPTIONS[v][y]);times.append((time.perf_counter()-t)*1e3)
            out[ck][mode]=dict(forced=metrics(forced),free=metrics(free),free_exact=sum(exact),median_joint_ms=float(np.median(times)))
    with np.load(a.checkpoint) as cp:
        vocab=[tuple(v) for v in json.loads(cp['vocab_json'].item())];S=(cp['scale'],cp['projection']);P,C,B=cp['P'],cp['C'],cp['B']
    choices={v:model.prev.targets([{'text':w} for w in options],vocab) for v,options in OPTIONS.items()}
    out['T116_target_diff']={v:np.count_nonzero(y[0]-y[1]) for v,y in choices.items()};out['T116']={}
    for mode in ('original','static','shuffle','reverse','blank','mask_only','wrong_video'):
        forced=[]
        for i,(_,_,v,_) in enumerate(ROWS):
            x,m,t,_=regular(poses[i^1 if mode=='wrong_video' else i]);hz=(len(t)-1)/(t[-1]-t[0])
            pose=from104(x,m,hz);x,m,hz=model.n.transformed(pose,mode,'pol'+str(i))
            z=model.n.encode_local(model.n.local(x,m,hz),S);o=model.n.forward(*model.n.pad([z]),P,C)[0][0]+B
            forced.append(winner(choices[v]@o))
        out['T116'][mode]=metrics(forced)
    out['checkpoint_sha256']=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    a.out.write_text(json.dumps(out,indent=2,default=int)+'\n')
if __name__=='__main__':main()
