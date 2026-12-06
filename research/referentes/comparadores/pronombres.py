"""Six annotated pronoun values. Evaluate the frozen legacy models without fitting to the dictionary."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import sys
import time
import unicodedata
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def words(s):return re.findall(r'[^\W\d_]+',unicodedata.normalize('NFC',s.casefold()),re.UNICODE)
CONDS=('original','blank','zero','static','shuffle','reverse','wrong_source')
def row_metrics(scores,classes):
    eps=1e-8
    top={1:0.,3:0.,5:0.};top_strict={1:0,3:0,5:0}
    ranks=[];preds=[];n=len(scores)
    for i,ss in enumerate(scores):
        s=np.asarray(ss,dtype=float)
        gt=int(np.sum(s>s[i]+eps));eq=int(np.sum(np.abs(s-s[i])<=eps))
        for k in top:
            top[k]+=max(0,min(eq,k-gt))/eq
            top_strict[k]+=int(gt+eq<=k)
        winners=np.flatnonzero(np.abs(s-s.max())<=eps)
        preds.append(int(winners[0]) if len(winners)==1 else -1)
        ranks.append({'id':classes[i],'rank_best':gt+1,'rank_worst':gt+eq,'top_tie_size':len(winners),'top_if_unique':classes[preds[-1]] if preds[-1]>=0 else None})
    hits=sum(i==v for i,v in enumerate(preds));covered=sum(i>=0 for i in preds)
    return dict(n=n,top1_if_unique=hits,top3_guaranteed=top_strict[3],top5_guaranteed=top_strict[5],expected_hits_uniform_within_ties=top,macro_f1=float(np.mean([2*int(v==i)/(1+preds.count(i)) for i,v in enumerate(preds)])),abstentions_tied=n-covered,coverage=covered/n,conditional_accuracy=hits/covered if covered else None,by_class=ranks)

def main():
    p=argparse.ArgumentParser()
    for name in ('entries','geometry','T52_weights','T116_weights','out','bert_private'):p.add_argument(name,type=Path)
    a=p.parse_args()
    from tokenizer import Tokenizer
    from net_numpy import NumpyNet
    from visual import features,change
    from run import pair_scores
    from evaluar_T52 import mark,distance
    from metrics_t52 import scores as nlg
    import t116_causal_relational as native
    from external_scoring import from104
    rows=json.loads(a.entries.read_text())
    classes=[r['label'].casefold() for r in rows]
    forms=[list(map(str.strip,k.split('/'))) for k in classes]
    assert len(rows)==6 and {tuple((r['person'],r['plural'])) for r in rows}=={(i,j) for i in (1,2,3) for j in (0,1)}
    sp=Tokenizer((a.T52_weights/'text.model').read_bytes())
    strings=sum(forms,[]);toks=[sp.encode(s)+[2] for s in strings]
    assert [sp.decode(t[:-1]) for t in toks]==strings
    bounds=np.cumsum([0]+[len(f) for f in forms])
    Q=[];G=[];samples=[];frozen=json.loads((a.T52_weights/'frozen.json').read_text())
    for r in rows:
        src=a.geometry/(r['id']+'.npz')
        with np.load(src,allow_pickle=False) as d:x,m,t,dur=d['xy'],d['mask'],d['t'],float(d['d'])
        ids=np.rint(np.linspace(0,len(x)-1,48)).astype(int)
        Q.append((x[ids],m[ids],t[ids],dur))
        fps=float(1/np.median(np.diff(t)))
        G.append(from104(x,m,fps))
        samples.append(dict(id=r['id'],geometry_sha256=sha(src),rgb_sha256=r['sha256'],n_real_observations=len(t),sample_fps=fps,n_t52_ticks=48,distinct_source_ticks=len(set(ids.tolist()))))
    result={'entries_sha256':sha(a.entries),'classes':classes,'source_samples':samples,'by_model':{},'pronoun_forms':forms,'standard_reference_bleu_and_bert':[f[0] for f in forms]}
    bert=[]
    for model in ('511203_ce_raw','511204_ce_raw'):
        f=a.T52_weights/(model+'.safetensors');assert sha(f)==frozen['models'][model]['sha256']
        net=NumpyNet.from_bytes(f.read_bytes());mres={'sha256':sha(f)};result['by_model'][model]=mres
        for cond in CONDS:
            vals=[];exact=0;emit=0;mentions=0;omit=0;opposite=0;ambiguous=0;negs=0;wer=0;cer=0;ref_chars=0;predicates=[];legacy=[];lat=[]
            for i,(q,r) in enumerate(zip(Q,rows)):
                started=time.perf_counter()
                z=net.encode(features(change(q,cond,r['id'],Q[(i+1)%6])))
                sc=np.asarray(pair_scores(net,z,toks));vals.append([np.logaddexp.reduce(sc[j:k])-np.log(k-j) for j,k in zip(bounds,bounds[1:])])
                hyp=sp.decode(net.greedy(z,limit=123)[0]);lat.append((time.perf_counter()-started)*1000)
                w=words(hyp);emit+=len(w)>0; exact+=any(w==[f] for f in forms[i])
                explicit={j for j,fs in enumerate(forms) if any(f in w for f in fs)}
                mentions+=i in explicit;omit+=i not in explicit;ambiguous+=len(explicit)>1;opposite+=bool(explicit-{i})
                negs+=bool(mark(hyp)[1])
                reference=forms[i][0]
                wer+=distance(w,[reference]);cer+=distance(' '.join(w),reference);ref_chars+=len(reference)
                legacy.append((reference,hyp))
                predicates.append(dict(label=classes[i],only_correct_form=int(any(w==[f] for f in forms[i])),mentions_correct=int(i in explicit),wrong_pronoun=int(bool(explicit-{i}))))
            mres[cond]=dict(closed=row_metrics(vals,classes),generation=dict(n=6,emitted=emit,abstentions=6-emit,exact_any_official_variant=exact,contains_correct=mentions,omitted_correct=omit,other_pronoun=opposite,multiple_pronoun_classes=ambiguous,explicit_negation=negs,wer_canonical=wer/6,cer_canonical=cer/ref_chars,**nlg(legacy),by_class=predicates),combined_encode_forced_and_greedy_ms_p50=float(np.median(lat)),combined_encode_forced_and_greedy_ms_p95=float(np.quantile(lat,.95)))
            bert.append(('Pronombres',model,cond,legacy))
    a.bert_private.write_text(json.dumps(bert,ensure_ascii=False))
    with np.load(a.T116_weights,allow_pickle=False) as cp:
        v=[tuple(y) for y in json.loads(cp['vocab_json'].item())]
        S=(cp['scale'],cp['projection']);P,C,B=cp['P'],cp['C'],cp['B']
    fs=native.prev.targets([{'text':s} for s in strings],v).astype(float)
    cls=np.stack([fs[j:k].mean(axis=0) for j,k in zip(bounds,bounds[1:])])
    ures=dict(sha256=sha(a.T116_weights),different_pairs=sum(not np.array_equal(cls[i],cls[j]) for i in range(6) for j in range(i+1,6)),total_pairs=15,unique_class_vectors=len(np.unique(cls,axis=0)),target_factor_counts=[int(np.count_nonzero(v)) for v in cls],indistinguishable=[[classes[i],classes[j]] for i in range(6) for j in range(i+1,6) if np.array_equal(cls[i],cls[j])])
    for cond in CONDS:
        sc=[]
        for i,r in enumerate(rows):
            q=G[(i+1)%6] if cond=='wrong_source' else G[i]
            mode={'wrong_source':'original','zero':'mask_only'}.get(cond,cond)
            x,m,hz=native.n.transformed(q,mode,r['id'])
            z=native.n.encode_local(native.n.local(x,m,hz),S)
            logits=native.n.forward(*native.n.pad([z]),P,C)[0][0]+B
            sc.append(cls@logits)
        ures[cond]=row_metrics(sc,classes)
    result['by_model']['T116']=ures
    result['peak_rss_KiB_linux']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__': main()
