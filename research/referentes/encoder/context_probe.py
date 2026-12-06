"""Diagnostic retrieval of one repeated referent, using only four author-anchored windows."""
import argparse
import json
from pathlib import Path

def run():
    p=argparse.ArgumentParser()
    for k in ('stage','source','features','weights','out'):p.add_argument(k)
    a=p.parse_args();root=Path(a.source);geometry=Path(a.features)
    meta=json.loads((root/'anchors.json').read_text())
    if a.stage=='extract':
        from extract import extract
        for d in meta:
            key=d['id'];extract((root/'anchors'/'B'/(key+'.mp4'),geometry/(key+'.npz'),d['derived_sha256']))
        return
    from evaluate import MODES,session,sig
    import numpy as np
    s,official,hidden=session(Path(a.weights))
    ids=[r['id'] for r in meta]
    data={}
    for k in ids:
        with np.load(geometry/(k+'.npz')) as z:data[k]=dict(z)
    res=dict(source_frames=meta,n_queries=2,n_total_windows=4,meaning='Un único concepto repetido, personas sordas, está atestiguado en los ejemplos 4 y 5 del mismo programa; los otros dos son empresa y variante. Las cuatro categorías de número son plural.')
    for mode in MODES:
        Z={k:sig(d,mode,s,hidden,k)[0] for k,d in data.items()}
        clean={k:sig(d,'original',s,hidden,k)[0] for k,d in data.items()}
        ranks={}
        for k,other in [('example_04','example_05'),('example_05','example_04')]:
            qt=Z[k]
            alternatives=[i for i in ids if i!=k and clean[i] is not None]
            ordered=[] if qt is None else sorted(alternatives,key=lambda j:-float(qt@clean[j]/np.linalg.norm(qt)/np.linalg.norm(clean[j])))
            ranks[k]={'rank_of_other_attested_occurrence':1+ordered.index(other) if other in ordered else None,'candidates':len(alternatives),'top':ordered[0] if ordered else None}
        res[mode]=dict(reciprocal_queries_top1=sum(q['rank_of_other_attested_occurrence']==1 for q in ranks.values()),abstentions=sum(q['top'] is None for q in ranks.values()),details=ranks)
    Path(a.out).write_text(json.dumps(res,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':run()
