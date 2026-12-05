"""Descriptive factor metrics for the frozen pairs; output contains no text, frames or poses."""
from collections import defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from private_replica import load_modules
from external_scoring import from104,sha_array
from evaluate_external import LOCK_SHA,DISTINCT_SHA,UNITS_SHA,checked

def run(a):
    checked(a.units,UNITS_SHA);checked(a.pairs,LOCK_SHA);checked(a.donors,DISTINCT_SHA)
    rep=json.loads(a.replica.read_bytes());checked(a.checkpoint,rep['private_checkpoint_sha256'])
    m,_=load_modules(str(a.client))
    by={v['id']:v for v in json.loads(a.units.read_bytes())}
    with np.load(a.geometry,allow_pickle=False) as d:
        x,w,c,t=d['xy'],d['mask'],d['confidence'],d['t']
    assert len(x)==6150 and np.allclose(t,105+np.arange(6150)/30)
    w=w&(c>.2);w&=(w[:,11]&w[:,12])[:,None];x=np.where(w[...,None],x,0)
    pose={k:from104(x[(t>=v['start'])&(t<v['end'])],w[(t>=v['start'])&(t<v['end'])],30) for k,v in by.items()}
    with np.load(a.checkpoint,allow_pickle=False) as d:
        P,C,B,center=d['P'],d['C'],d['B'],d['mean_logits'];sp=(d['scale'],d['projection'])
        vocab=[tuple(z) for z in json.loads(str(d['vocab_json']))]
    cache={};result={}
    for bank,path in [('all_pairs',a.pairs),('distinct_donor_panel',a.donors)]:
        panel=json.loads(path.read_bytes())['frozen_pairs']
        for mode in m.n.MODES:
            mat=[];rows=[]
            for q in panel:
                if not all(m.old.valid(m.n.fixed(pose[q[k]])) for k in ('a','b')):continue
                if mode=='wrong_video' and not all(q[k] and m.old.valid(m.n.fixed(pose[q[k]])) for k in ('donor_a','donor_b')):continue
                for k in ('a','b'):
                    id_=q[k];don=q['donor_'+k] if mode=='wrong_video' else id_
                    key=(mode,id_,don)
                    if key not in cache:
                        z=m.n.encode_local(m.n.local(*m.n.transformed(pose[don],mode,id_)),sp)
                        cache[key]=m.n.forward(*m.n.pad([z]),P,C)[0][0]+B
                    rows.append(by[id_]);mat.append(cache[key])
            o=np.asarray(mat);Y=m.prev.targets(rows,vocab)
            scores={}
            for name,offset in [('raw',0.),('train_centered',center)]:
                h=o-offset; met=m.prev.factor_metrics(h,Y)
                confidence=h>=0; valid=Y.any(axis=1); predicted=confidence.any(axis=1)
                correct=(confidence & (Y>0)).any(axis=1)
                tp=(confidence&(Y>0)).sum(0);fp=(confidence&(Y==0)).sum(0);fn=(~confidence&(Y>0)).sum(0)
                met.update(abstain_no_factor=int((~predicted).sum()),clips_with_a_correct_predicted_factor=int(correct.sum()),conditional_any_correct=float(correct.sum()/predicted.sum()) if predicted.any() else None,
                           per_factor_tp_fp_fn=[[int(a),int(b),int(c)] for a,b,c in zip(tp,fp,fn)])
                scores[name]=met
            result.setdefault(bank,{})[mode]=scores
    return dict(protocol_sha256=LOCK_SHA,distinct_donor_protocol=DISTINCT_SHA,weights_sha256=rep['weights_sha256'],
                interpretation="Descriptive text-factor retrieval on prerecorded inputs, not sign classes or translation; threshold logit >= 0. Ranking hits use the original T113 function.",
                results=result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('units','pairs','donors','replica','checkpoint','client','geometry','out'):p.add_argument(k,type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(run(a),indent=2))
