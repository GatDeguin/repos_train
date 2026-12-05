"""Freeze same-page pairing using metadata only. No geometries, factors, or predictions."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from t116_target_audit import tokens

UNITS_SHA="11bdb30bc3dbc2fe36f9ee3e0d26dfdc6fd0062dd5a040b0c8e05f0c66c61328"
SOURCE_SHA="a3479c14ececf52458929a0d79860e0d30056b79751076d35dc6a35b108ddc1d"

def disjoint(a,b):
    return a["end"]<=b["start"] or b["end"]<=a["start"]

def distance(a,b):
    return abs(math.log((a["end"]-a["start"])/(b["end"]-b["start"])))

def freeze(path):
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha==UNITS_SHA
    units=json.loads(path.read_bytes())
    groups=defaultdict(list)
    for q in units:groups[q["group"]].append(q)
    out=[]
    for page,ii in sorted(groups.items()):
        rr=sorted(ii,key=lambda r:r["id"]); by={r['id']:r for r in rr}
        @lru_cache(None)
        def best(remaining):
            if not remaining:return (),0.0
            i,*rest=remaining;a=by[i]
            alt=[best(tuple(rest))]
            for j in rest:
                b=by[j]
                if (not disjoint(a,b) or tokens(a["text"])==tokens(b["text"]) or
                        max(a["end"]-a["start"],b["end"]-b["start"])>1.5*min(a["end"]-a["start"],b["end"]-b["start"])):
                    continue
                pairs,d=best(tuple(k for k in rest if k!=j))
                alt.append((((i,j),)+pairs,d+distance(a,b)))
            return min(alt,key=lambda z:(-len(z[0]),z[1],z[0]))
        pairs,_=best(tuple(by))
        for a,b in pairs:
            donors=[]
            for x in (a,b):
                admissible=[q for q in rr if q["id"] not in (a,b) and disjoint(q,by[a]) and disjoint(q,by[b])]
                donors.append(min(admissible,key=lambda q:(distance(by[x],q),q["id"]))["id"] if admissible else None)
            out.append(dict(page=page,a=a,b=b,donor_a=donors[0],donor_b=donors[1]))
    return dict(source_sha256=SOURCE_SHA,units_sha256=sha,grid_hz=30,time_origin_s=105,
                crop_receipt=[0.02,0.07,0.50,1.00],selector="same page, nonoverlap, unequal normalized text, duration ratio <=1.5; maximize cardinality then minimize sum absolute log duration ratios then lexicographic IDs. Independent nearest-duration donor per side, same page, disjoint from both members, lowest ID to break ties. No replacement after pose admission.",
                frozen_pairs=out,units=len(units),groups=len(groups),calibration="subtract mean 472 original training logits per factor; fixed before inference")
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('units',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();d=freeze(a.units);raw=json.dumps(d,indent=2,sort_keys=True).encode()+b'\n';a.output.write_bytes(raw)
    print(json.dumps(dict(sha256=hashlib.sha256(raw).hexdigest(),pairs=len(d["frozen_pairs"]),units=d["units"],groups=d["groups"],
                          both_donors=sum(x["donor_a"] is not None and x["donor_b"] is not None for x in d["frozen_pairs"]))))
