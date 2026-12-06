"""Compare frozen T52 free and closed-set and T116 factor ranking under common geometry."""
import argparse,hashlib,json,re,sys,time
from pathlib import Path
import numpy as np
from evaluar import read,metrics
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
    words=['buenos días','buenas tardes','buenas noches'];terms={'día','días','tarde','tardes','noche','noches'}
    targets=[{'día','días'},{'tarde','tardes'},{'noche','noches'}]
    data=read(a.poses)
    qs=[]
    for i,v in data.items():
        ids=np.rint(np.linspace(0,len(v['t'])-1,48)).astype(int)
        qs.append((v['xy'][ids],v['mask'][ids],v['t'][ids],v['t'][-1]+np.median(np.diff(v['t']))))
    sp=Tokenizer((a.t52_weights/'text.model').read_bytes())
    toks=[sp.encode(s)+[2] for s in words]
    out={}
    for ck in ('511203_ce_raw','511204_ce_raw'):
        w=(a.t52_weights/(ck+'.safetensors')).read_bytes()
        assert hashlib.sha256(w).hexdigest()==json.loads((a.t52_weights/'frozen.json').read_text())['models'][ck]['sha256']
        net=NumpyNet.from_bytes(w)
        out[ck]={}
        for mode in ('original','static','shuffle','reverse','blank','zero','wrong_source'):
            rank=[];categories=[];exact=[];timing=time.perf_counter()
            for i,q in enumerate(qs):
                z=net.encode(features(change(q,mode,'saludo'+str(i),qs[(i+1)%3])))
                scores=np.asarray(pair_scores(net,z,toks))
                rank.append(np.argsort(-scores,kind='stable').tolist())
                text=sp.decode(net.greedy(z,limit=123)[0]).casefold()
                tokens=re.findall(r'[^\W\d_]+',text);actual=set(tokens)&terms
                categories.append('correct' if actual and actual<=targets[i] else 'absent' if not actual else 'other_or_mixed')
                exact.append(' '.join(tokens)==words[i])
            out[ck][mode]=dict(forced=metrics(rank),free_categories=categories,free_correct=sum(x=='correct' for x in categories),free_exact=sum(exact),scoring_ms=(time.perf_counter()-timing)*1e3)
    with np.load(a.checkpoint) as cp:
        vocab=[tuple(v) for v in json.loads(cp['vocab_json'].item())];S=(cp['scale'],cp['projection']);P,C,B=cp['P'],cp['C'],cp['B']
    y=model.prev.targets([{'text':w} for w in words],vocab);out['T116_target_pair_counts']=[int(np.count_nonzero(y[i]-y[j])) for i,j in [(0,1),(0,2),(1,2)]]
    trans=['original','static','shuffle','reverse','blank','mask_only','wrong_video'];out['T116']={}
    for mode in trans:
        ranks=[];ties=0
        for i,v in data.items():
            if mode=='wrong_video':v=data[(i+1)%3]
            pose=from104(v['xy'],v['mask'],1/np.median(np.diff(v['t'])))
            x,m,hz=model.n.transformed(pose,mode,'saludo'+str(i))
            z=model.n.encode_local(model.n.local(x,m,hz),S);o=model.n.forward(*model.n.pad([z]),P,C)[0][0]+B
            scores=y@o; idx=np.argsort(-scores,kind='stable');tie=np.sum(abs(scores-scores.max())<1e-7)>1
            ties+=int(tie);ranks.append([] if tie else idx.tolist())
        out['T116'][mode]=dict(**metrics(ranks),ambiguous_maxima=ties)
    a.out.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
