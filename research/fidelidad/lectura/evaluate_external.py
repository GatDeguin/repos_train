"""Evaluate the frozen T116 readout and training-only centering on a single external recording."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from external_scoring import from104, sha_array, WEIGHTS_SHA, VOCAB_SHA
from private_replica import load_modules
from freeze_external import UNITS_SHA
LOCK_SHA = "1cb16e43c533219dc855cbf5ce2045c5f249db1bbdaac34cd1b9e1fd07b084c1"
DISTINCT_SHA="d9d7a2ad0d6de703a18b681019d4517fe3b28b310222d8b50b183f0025f10118"
EPS=1e-8


def checked(path, sha):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
            raise ValueError("input hash mismatch")


def evaluate(args):
    checked(args.units, UNITS_SHA);checked(args.lock,LOCK_SHA);checked(args.distinct,DISTINCT_SHA)
    mf=json.loads(args.lock.read_bytes())
    rr=json.loads(args.units.read_bytes())
    by={q['id']:q for q in rr}
    report=json.loads(args.replica.read_bytes())
    checked(args.checkpoint,report['private_checkpoint_sha256'])
    model,_=load_modules(str(args.catalog_client))
    with np.load(args.checkpoint,allow_pickle=False) as d:
        sp=(d['scale'],d['projection']);P,C,B,center=d['P'],d['C'],d['B'],d['mean_logits']
        vocab=[tuple(t) for t in json.loads(str(d['vocab_json']))]
    assert sha_array(np.concatenate([q.ravel() for q in (P,C,B)]))==report['weights_sha256']
    assert report.get('byte_equal') or (report.get('historical_pairs'),report.get('historical_joint_correct'))==(47,34)
    assert report['vocab_sha256']==VOCAB_SHA and report['historical_weights_sha256']==WEIGHTS_SHA
    assert sha_array(center)==report['center_sha256'] and list(map(sha_array,sp))==report['projection_sha256']
    for q in mf['frozen_pairs']:
        assert q['page']==by[q['a']]['group']==by[q['b']]['group']
    # Apply the native T108 0.2 confidence cutoff; legacy 104 source masks use 0.0.
    with np.load(args.geometry,allow_pickle=False) as d:
        x,mask,c,t,frames=(d[k] for k in ['xy','mask','confidence','t','frame'])
    hz=mf['grid_hz']
    assert hz==30 and len(x)==6150 and np.all(np.diff(frames)==1) and frames[0]==3150 and frames[-1]==9299
    assert np.allclose(t,frames/hz,atol=1e-10,rtol=0)
    mask=mask & (c>.2)
    mask=mask & (mask[:,11]&mask[:,12])[:,None]
    x=np.where(mask[...,None],x,0)
    pose={}; admitted={}
    for k,q in by.items():
        keep=(t>=q['start'])&(t<q['end'])
        pose[k]=from104(x[keep],mask[keep],hz)
        admitted[k]=model.old.valid(model.n.fixed(pose[k]))
    cache={}; elapsed=0.
    def logits(actual, target, mode):
        nonlocal elapsed
        key=(actual,target,mode)
        if key not in cache:
            now=time.perf_counter()
            xyz,m,rate=model.n.transformed(pose[actual],mode,target)
            z=model.n.encode_local(model.n.local(xyz,m,rate),sp)
            cache[key]=model.n.forward(*model.n.pad([z]),P,C)[0][0]+B
            elapsed+=(time.perf_counter()-now)*1000.
        return cache[key]
    def panel_report(panel):
        checks={'raw':{},'train_centered':{}}
        for config,mu in [('raw',0.),('train_centered',center)]:
            for mode in ('original','blank','static','shuffle','reverse','mask_only','wrong_video'):
                result=[];grouped={};reserved=panel
                for q in reserved:
                    a,b=q['a'],q['b']; donors=[q['donor_a'],q['donor_b']]
                    if not (admitted[a] and admitted[b]):continue
                    if mode=='wrong_video' and not all(k is not None and admitted[k] for k in donors):
                        continue
                    actual=donors if mode=='wrong_video' else [a,b]
                    y=model.prev.targets([by[a],by[b]],vocab)
                    diff=(y[0]-y[1]).astype(np.float64)
                    # float64 for explicit centering and verifying cancellation algebra.
                    u=logits(actual[0],a,mode).astype(np.float64)
                    v=logits(actual[1],b,mode).astype(np.float64)
                    ra,rb=float((u-mu)@diff),float(-(v-mu)@diff)
                    j=float((u-v)@diff)
                    assert abs((ra+rb)-j)<1e-7
                    item=dict(wins=(int(ra>EPS),int(rb>EPS)),tie=(int(abs(ra)<=EPS),int(abs(rb)<=EPS)),
                              joint=int(j>EPS),joint_tie=int(abs(j)<=EPS),distinct=int(np.any(diff)),group=q['page'])
                    grouped.setdefault(q['page'],[]).append(item);result.append(item)
                def summary(items):
                    wins=sum(sum(i['wins']) for i in items);ties=sum(sum(i['tie']) for i in items);n=len(items)*2
                    return dict(pairs=len(items),clips=n,correct=wins,ties=ties,
                        reciprocal=sum(all(i['wins']) for i in items),joint=sum(i['joint'] for i in items),
                        joint_ties=sum(i['joint_tie'] for i in items),distinct_targets=sum(i['distinct'] for i in items),
                        first_correct=sum(i['wins'][0] for i in items),second_correct=sum(i['wins'][1] for i in items),
                        coverage=(n-ties)/n if n else None,conditional_accuracy=wins/(n-ties) if n>ties else None)
                checks[config][mode]=dict(summary(result),groups={k:summary(v) for k,v in grouped.items()})
                if config=='train_centered':
                    assert checks['raw'][mode]['joint']==checks[config][mode]['joint']
        return checks
    checks=panel_report(mf['frozen_pairs'])
    sensitivity=panel_report(json.loads(args.distinct.read_bytes())['frozen_pairs'])
    geometry_sha=hashlib.file_digest(args.geometry.open('rb'),'sha256').hexdigest()
    s=checks['train_centered']
    gate=s['original']['pairs']==s['wrong_video']['pairs'] and s['original']['pairs']>0 and all(s['original']['reciprocal']>s[k]['reciprocal'] for k in ('static','wrong_video'))
    sens=sensitivity['train_centered']
    strictgate=sens['original']['pairs']==sens['wrong_video']['pairs'] and sens['original']['pairs']>0 and all(sens['original']['reciprocal']>sens[k]['reciprocal'] for k in ('static','wrong_video'))
    return dict(distinct_donor_sha256=DISTINCT_SHA,distinct_donor_results=sensitivity,distinct_donor_and_static_gate=strictgate,duplicated_donor_pairs=sum(p['donor_a']==p['donor_b'] for p in mf['frozen_pairs']),protocol_sha256=LOCK_SHA,unit_manifest_sha256=UNITS_SHA,source_sha256=mf['source_sha256'],
                geometry_sha256=geometry_sha,weights_sha256=report['weights_sha256'],historical_weights_byte_identical=bool(report['byte_equal']),
                projection_sha256=report['projection_sha256'],mean_training_logits_sha256=report['center_sha256'],
                source_fps=hz,grid_hz=hz,ticks=len(x),window_units=len(pose),units_admitted=sum(admitted.values()),
                pairs_reserved=len(mf['frozen_pairs']),results=checks,center_beats_static_and_donor_reciprocal=gate,
                feature_and_forward_ms_all_unique_modes=elapsed,unique_feature_and_forward_calls=len(cache),
                test_used=False,new_signer_certified=False,recordings=1,train_centered=f"global T116 fitting-set mean, n={report['n_train']}",
                timing="Native 30 Hz pre-recorded 104-to-57 geometry; >0.2 confidence, original historical shoulder and hand admission. Excludes extraction. References via publisher page/narration, timing of signs unverified.")
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('units','lock','distinct','replica','checkpoint','catalog_client','geometry','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args();out=evaluate(a);a.output.write_text(json.dumps(out,indent=2,sort_keys=True))
    print(json.dumps({k:{m:{n:v[n] for n in ('pairs','clips','correct','reciprocal','joint','ties')} for m,v in modes.items()} for k,modes in out['results'].items()}))
