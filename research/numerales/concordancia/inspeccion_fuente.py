"""Identify which original admission bound rejected the one large training pose, without opening a reserve."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
import numpy as np
from pose_format import Pose
import t116_causal_relational as native
p=argparse.ArgumentParser()
for name in ('manifest','acquisition','out'):p.add_argument(name,type=Path)
p.add_argument('--recovered-cache',type=Path)
a=p.parse_args()
receipts=json.loads(a.acquisition.read_text()); rows=json.loads(a.manifest.read_text())['fit']
out=[]
for row in rows:
    for t in ('sg','pl'):
        r=row[t];k=hashlib.sha256(r['id'].encode()).hexdigest()+'.npz'
        if 'error' not in receipts[k]:continue
        req=urllib.request.Request(native.b.cat.url_t(r['pose'],'pose'))
        with urllib.request.urlopen(req,timeout=40) as f:raw=f.read()
        obj=Pose.read(raw)
        if a.recovered_cache:
            # Same landmark order and shoulder-centred normalization as T108.acquire.
            parts={}; offset=0
            for comp in obj.header.components:
                parts[comp.name.upper()]=(offset,len(comp.points))
                offset+=len(comp.points)
            def pick(part,indices):
                hit=[v for key,v in parts.items() if part in key]
                if len(hit)!=1 or max(indices)>=hit[0][1]:raise ValueError(part)
                return [hit[0][0]+i for i in indices]
            ids=pick('POSE',[0,11,12,13,14,15,16])+pick('LEFT',range(21))+pick('RIGHT',range(21))+pick('FACE',[1,33,263,61,291,13,14,152])
            data=np.ma.asarray(obj.body.data)
            assert data.shape[1]==1 and data.shape[2]==offset
            xy=np.asarray(data.filled(np.nan)[:,0][:,ids,:2],np.float32)
            mask=(np.asarray(obj.body.confidence)[:,0][:,ids]>.2)&np.isfinite(xy).all(-1)
            anchor=(xy[:,1]+xy[:,2])/2; scale=np.linalg.norm(xy[:,1]-xy[:,2],axis=-1)
            mask&=(mask[:,1]&mask[:,2]&(scale>1e-5))[:,None]
            xy=np.clip(np.where(mask[...,None],(xy-anchor[:,None])/np.maximum(scale[:,None,None],1e-5),0),-8,8).astype(np.float32)
            a.recovered_cache.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(a.recovered_cache/k,xy=xy,mask=mask,sha=hashlib.sha256(raw).hexdigest(),nbytes=len(raw),fps=float(obj.body.fps))
        out.append(dict(key=k,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),native_limit=12000000,shape=list(obj.body.data.shape),fps=float(obj.body.fps),participated_in_fit=False))
a.out.write_text(json.dumps(out,indent=2)+'\n')
