"""Score six source-labeled expressions with frozen text and feature inventories."""
import argparse,hashlib,json,re,sys,unicodedata
from pathlib import Path
import numpy as np
from prefijo_evaluar import report
from neg_referencias import regular
WORDS=['buenos días','buenas tardes','buenas noches','chau','de nada','hola']
def rank(scores):
    top=np.flatnonzero(np.max(scores)-scores<1e-7)
    bs={int(i>=3) for i in top}
    return int(top[0]) if len(top)==1 else None,next(iter(bs)) if len(bs)==1 else None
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
    poses=[dict(np.load(a.poses/'HandUp'/f'{i}.npz')) for i in range(6)]
    qs=[regular(v,48) for v in poses]
    sp=Tokenizer((a.t52_weights/'text.model').read_bytes());o={}
    toks=[sp.encode(s)+[2] for s in WORDS]
    for ck in ('511203_ce_raw','511204_ce_raw'):
        w=(a.t52_weights/(ck+'.safetensors')).read_bytes()
        assert hashlib.sha256(w).hexdigest()==json.loads((a.t52_weights/'frozen.json').read_text())['models'][ck]['sha256']
        net=NumpyNet.from_bytes(w);o[ck]={}
        for mode in ('original','static','shuffle','reverse','blank','zero','wrong_source'):
            binary=[];forced=[];free=[];exact=0
            for i in range(6):
                z=net.encode(features(change(qs[i],mode,'pref'+str(i),qs[(i+3)%6])))
                idx,cl=rank(np.array(pair_scores(net,z,toks)));forced.append(idx);binary.append(cl)
                text=' '.join(re.findall(r'[^\W\d_]+',sp.decode(net.greedy(z,limit=123)[0]).casefold()))
                # An absent expression abstains; no free-form negative by default.
                present={k for k,s in enumerate(WORDS) if f' {s} ' in f' {text} '}
                cc={int(k>=3) for k in present};free.append(next(iter(cc)) if len(cc)==1 else None)
                exact+=int(text==WORDS[i])
            o[ck][mode]=dict(binary_forced=report(binary),six_way_correct=sum(x==i for i,x in enumerate(forced)),six_way_predictions=forced,free=report(free),free_exact=exact)
    with np.load(a.checkpoint) as cp:
        vocab=[tuple(v) for v in json.loads(cp['vocab_json'].item())];S=(cp['scale'],cp['projection']);P,C,B=cp['P'],cp['C'],cp['B']
    y=model.prev.targets([{'text':w} for w in WORDS],vocab);o['T116']={}
    for mode in ('original','static','shuffle','reverse','blank','mask_only','wrong_video'):
        pred=[];binary=[]
        for i in range(6):
            x,m,t,_=regular(poses[(i+3)%6 if mode=='wrong_video' else i]);hz=(len(t)-1)/(t[-1]-t[0])
            pose=from104(x,m,hz);x,m,hz=model.n.transformed(pose,mode,'pref'+str(i))
            z=model.n.encode_local(model.n.local(x,m,hz),S);out=model.n.forward(*model.n.pad([z]),P,C)[0][0]+B
            idx,cl=rank(y@out);pred.append(idx);binary.append(cl)
        o['T116'][mode]=dict(binary_forced=report(binary),six_way_correct=sum(x==i for i,x in enumerate(pred)),six_way_predictions=pred)
    a.out.write_text(json.dumps(o,indent=2,default=int)+'\n')
if __name__=='__main__':main()
