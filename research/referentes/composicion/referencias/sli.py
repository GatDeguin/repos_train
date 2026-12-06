"""Fixed encoder-only candidate, same pooling and eligibility gate as the saved lexical experiment."""
import argparse,json,time
from pathlib import Path
import numpy as np
from evaluate import session,sig

def main():
    p=argparse.ArgumentParser()
    for k in ('weights','cedeti_poses','hours','out'):p.add_argument(k,type=Path)
    a=p.parse_args();s,official,hidden=session(a.weights)
    def rep(v,c,k):
        z=sig(v,c,s,hidden,k)[0]
        return None if z is None else z/np.linalg.norm(z)
    A={}
    for i in range(1,11):
        with np.load(a.cedeti_poses/f'num_{i:02}.npz',allow_pickle=False) as f:A[i]=rep(dict(f),'original',f'num_{i:02}')
    B={}
    for i in (2,3):
        with np.load(a.hours/f'horas_{i}.npz',allow_pickle=False) as f:
            B[i]={'sf':f['sf'],'contact':np.full((len(f['sf']),12,13),np.nan,dtype=np.float32)}
    out={}
    for mode in ('original','blank','mask_only','static','shuffle','reverse','wrong_source'):
        st=time.perf_counter();rows=[]
        for i in (2,3):
            q=rep(B[5-i] if mode=='wrong_source' else B[i], 'original' if mode=='wrong_source' else mode,f'horas_{i}')
            rank=[] if q is None else sorted([j for j,v in A.items() if v is not None],key=lambda j:-float(q@A[j]))
            inner=[j for j in rank if j in (2,3)]
            rows.append(dict(target=i,rank10=rank.index(i)+1 if i in rank else None,choice10=rank[0] if rank else None,choice2=inner[0] if inner else None))
        out[mode]=dict(n=2,accepted=sum(v['choice2'] is not None for v in rows),hits2=sum(v['choice2']==v['target'] for v in rows),hits10=sum(v['choice10']==v['target'] for v in rows),top3_of10=sum(v['rank10'] is not None and v['rank10']<=3 for v in rows),top5_of10=sum(v['rank10'] is not None and v['rank10']<=5 for v in rows),rows=rows,scoring_ms=1000*(time.perf_counter()-st))
    a.out.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
