"""Causal prefix replay at 250-ms decision intervals; do not equate clip endpoints with linguistic boundaries."""
import argparse,json,time
from pathlib import Path
import numpy as np
from evaluate import session,sig,one_distance

def main():
 p=argparse.ArgumentParser()
 for k in ('weights','features','out'):p.add_argument(k,type=Path)
 a=p.parse_args();s,_,hidden=session(a.weights)
 bases={}
 for side in ('A','B'):
    bases[side]={}
    for f in (a.features/'development'/side).glob('*.npz'):
        with np.load(f) as v:bases[side][f.stem]=dict(v)
 A={}
 for k,v in bases['A'].items():
    rep=sig(v,'original',s,hidden,k)[0]
    if rep is not None:A[k]=rep/np.linalg.norm(rep)
 latency=[];stable=[];correct_stable=[];wrong_before=[];drift=[];N=[];classes={}
 for k,v in bases['B'].items():
    n=len(v['sf']);times=v['time'];full=s.run([hidden],{'feats':v['sf'][None]})[0][0]
    # Interval ends use presented timestamps only. Uncertainty remains between decisions.
    endpoints=np.unique(np.r_[np.searchsorted(times,np.arange(.25,times[-1],.25),side='right'),n])
    endpoints=endpoints[endpoints>0];preds=[];stamps=[]
    for stop in endpoints:
        t0=time.perf_counter();pv={'sf':v['sf'][:stop],'contact':v['contact'][:stop]}
        rep=sig(pv,'original',s,hidden,k)[0]
        top=None if rep is None else max(A,key=lambda j:A[j]@rep/np.linalg.norm(rep))
        latency.append((time.perf_counter()-t0)*1000)
        preds.append(top);stamps.append(float(times[stop-1]))
        if top is not None and 3<=stop<n:
            short=s.run([hidden],{'feats':pv['sf'][None]})[0][0]
            a1=short[0];a2=full[0];drift.append(float(1-(a1@a2)/(np.linalg.norm(a1)*np.linalg.norm(a2))))
    final=preds[-1]
    lastwrong=max([i for i,y in enumerate(preds) if y!=final]+[-1]);st=stamps[lastwrong+1]
    stable.append(st)
    if final==k:correct_stable.append(st)
    wrong_before.append(any(x is not None and x!=k for x in preds[:-1]));N.append(len(preds))
    classes[k]=dict(n_updates=len(preds),final_correct=bool(final==k),intermediate_wrong=bool(wrong_before[-1]),final_top1_stable_from_seconds=st)
 summary=dict(n_clips=len(N),n_updates=sum(N),final_correct=len(correct_stable),interim_wrong_before_last=sum(wrong_before),ms_per_update_p50=float(np.median(latency)),ms_per_update_p95=float(np.percentile(latency,95)),median_stable_s_all=float(np.median(stable)),median_stable_s_final_correct=float(np.median(correct_stable)),median_cosine_distance_first_encoded_tick_partial_vs_full=float(np.median(drift)),fraction_exceeding_cosine_distance_1e_4=float(np.mean(np.array(drift)>1.e-4)),n_partial_sequences_compared=len(drift),by_class=classes)
 a.out.write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
