"""Evaluate frozen continuous-language heads on the two open publisher-labelled month recordings."""
import argparse, collections, hashlib,json,time,re
from pathlib import Path
import numpy as np
from net_numpy import NumpyNet
from tokenizer import Tokenizer
from visual import change,features
from run import pair_scores
from external_scoring import from104
import model as weak
import t116_causal_relational as native

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def report(s):
    x,y=s
    return dict(margins=s,correct=int(x is not None and x<0)+int(y is not None and y>0),paired=bool(y>x+1e-9) if x is not None and y is not None else None,ties=sum(i is not None and abs(i)<1e-9 for i in s),abstentions=sum(i is None or abs(i)<1e-9 for i in s))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['video','t52','t116','manifest','cache','locked','out']:p.add_argument(k,type=Path)
    a=p.parse_args()
    cp=np.load(a.t116,allow_pickle=False)
    params=(cp['scale'],cp['projection']);P,C,B=cp['P'],cp['C'],cp['B']
    v=[tuple(t) for t in json.loads(str(cp['vocab_json']))]
    labels=['mes','meses']
    Y=native.prev.targets([{'text':s} for s in labels],v)
    diff=Y[1]-Y[0]
    sp=Tokenizer((a.t52/'text.model').read_bytes());ts=[sp.encode(s)+[2] for s in labels]
    loaded={}
    check=json.load(open(a.t52/'frozen.json'))
    for k in ['511203_ce_raw','511204_ce_raw']:
        path=a.t52/(k+'.safetensors');assert digest(path)==check['models'][k]['sha256'];loaded[k]=NumpyNet.from_bytes(path.read_bytes())
    s=time.perf_counter();q=[]
    for w in labels:
        with np.load(a.video/(w+'.pose.npz')) as d:q.append((d['xy'],d['mask'],d['t'],float(d['duration'])))
    poses={i:from104(x,m,(len(t)-1)/(t[-1]-t[0])) for i,(x,m,t,d) in enumerate(q)}
    sec=time.perf_counter()-s;out={'selection':{'native_target_distinguishes':int(np.count_nonzero(diff)),'t116_checkpoint':digest(a.t116),'t52_checkpoints':{k:digest(a.t52/(k+'.safetensors')) for k in loaded},'time_read_pose':sec,'video':[dict(sha256=digest(a.video/(w+'.mp4')),frames=48,hands=int(m[:,33:75].any(1).sum()),seconds=d,mean_sampling_rate=poses[i][5],maximum_grid_error_seconds=float(max(abs(t-np.linspace(t[0],t[-1],len(t)))))) for i,(w,(x,m,t,d)) in enumerate(zip(labels,q))]}}
    weak_rows=json.loads(a.manifest.read_text())['fit'];vals={}
    for r in weak_rows:
        for k in ('sg','pl'):
            row=r[k];data=weak.read_pose(a.cache,row)
            if data is not None:vals[row['id']]=weak.features(data,'original',row['id'])
    weak_rows=[r for r in weak_rows if all(r[t]['id'] in vals and vals[r[t]['id']][0] is not None for t in ('sg','pl'))]
    locked=json.loads(a.locked.read_text())['models'];pred={}
    for i,w in enumerate(['motion','posture','duration_visibility']):
        fun,meta=weak.fit(weak_rows,{k:v[i] for k,v in vals.items()})
        assert meta==locked[w]['parameters'];pred[w]=fun
    out['selection']['fit_weak_pairs']=len(weak_rows)
    for mode,t52mode in [('original','original'),('static','static'),('reverse','reverse'),('shuffle','shuffle'),('blank','blank'),('mask_only','zero'),('wrong_source','wrong_source')]:
        S=collections.defaultdict(list);frees=collections.defaultdict(list)
        for i,w in enumerate(labels):
            x,m,rate=native.n.transformed(poses[1-i] if mode=='wrong_source' else poses[i],'original' if mode=='wrong_source' else mode,w)
            zz=native.n.encode_local(native.n.local(x,m,rate),params)
            o=native.n.forward(*native.n.pad([zz]),P,C)[0][0]+B
            S['T116'].append(float(o@diff))
            d=weak.features(poses[1-i] if mode=='wrong_source' else poses[i],'original' if mode=='wrong_source' else mode,w)
            for j,k in enumerate(pred):S[k].append(pred[k](d[j]))
            for k,net in loaded.items():
                z=net.encode(features(change(q[i],t52mode,w,q[1-i])));pr=pair_scores(net,z,ts);S[k].append(float(pr[1]-pr[0]))
                text=sp.decode(net.greedy(z,limit=123)[0])
                ws=re.findall(r'[^\W\d_]+',text.casefold());frees[k].append(dict(exact=ws==[w],mentions_correct=w in ws,mentions_wrong=labels[1-i] in ws))
        out[mode]={'scores':{k:report(s) for k,s in S.items()},'free':dict(frees)}
    a.out.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
