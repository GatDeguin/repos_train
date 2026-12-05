"""Companion locked donor control, preserving the original single-donor decisions."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
from freeze_external import UNITS_SHA,disjoint,distance

PAIR_SHA="1cb16e43c533219dc855cbf5ce2045c5f249db1bbdaac34cd1b9e1fd07b084c1"
def freeze(units,lock):
    assert hashlib.sha256(units.read_bytes()).hexdigest()==UNITS_SHA
    assert hashlib.sha256(lock.read_bytes()).hexdigest()==PAIR_SHA
    by={x['id']:x for x in json.loads(units.read_bytes())}
    pairs=json.loads(lock.read_bytes())['frozen_pairs']
    result=[]
    for p in pairs:
        a,b=by[p['a']],by[p['b']]
        other=[x for x in by.values() if x['id'] not in (a['id'],b['id']) and x['group']==p['page'] and disjoint(a,x) and disjoint(b,x)]
        candidates=[(distance(a,u)+distance(b,v),u['id'],v['id']) for u,v in itertools.permutations(other,2) if disjoint(u,v)]
        if candidates:
            _,u,v=min(candidates)
            result.append(dict(a=p['a'],b=p['b'],donor_a=u,donor_b=v,page=p['page']))
    return dict(pair_sha256=PAIR_SHA,units_sha256=UNITS_SHA,method="Two distinct same-page donors, disjoint from both original windows and from one another. Minimize summed absolute log duration difference to assigned endpoints then their lexicographic id tuple. Original pairing unchanged; compare the same subset in all conditions.",frozen_pairs=result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('units','lock','output'):p.add_argument(name,type=Path)
    a=p.parse_args();d=freeze(a.units,a.lock);raw=json.dumps(d,indent=2,sort_keys=True).encode()+b'\n';a.output.write_bytes(raw)
    print(json.dumps(dict(sha256=hashlib.sha256(raw).hexdigest(),pairs=len(d['frozen_pairs']),groups=len({x['page'] for x in d['frozen_pairs']}))))
