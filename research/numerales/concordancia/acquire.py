"""Load real poses only for the two open TRAIN-derived partitions."""
import argparse
import collections
import concurrent.futures
import hashlib
import json
from pathlib import Path
import os
import numpy as np
import t116_causal_relational as native

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('record',type=Path)
    p.add_argument('--previous-cache',type=Path)
    a=p.parse_args()
    a.cache.mkdir(parents=True,exist_ok=True)
    banks=json.loads(a.manifest.read_text())
    members={r[t]['id']:r[t] for split in ['fit','development'] for r in banks[split] for t in ('sg','pl')}
    def work(item):
        key,r=item
        name=hashlib.sha256(key.encode()).hexdigest()+'.npz'
        dst=a.cache/name
        if not dst.exists():
            old=a.previous_cache/name if a.previous_cache else None
            if old and old.exists():
                dst.write_bytes(old.read_bytes())
            else:
                for attempt in range(3):
                    x,m,sha,n,err,fps=native.n.acquire({'pose_url':native.b.cat.url_t(r['pose'],'pose')})
                    if x is not None:break
                if x is None:return (name,{'error':str(err)})
                tmp=dst.with_suffix('.part')
                with tmp.open('wb') as f:np.savez_compressed(f,xy=x,mask=m,sha=sha,nbytes=n,fps=fps)
                os.replace(tmp,dst)
        with np.load(dst,allow_pickle=False) as d:return name,dict(source_sha256=str(d['sha']),native_frames=len(d['xy']),fps=float(d['fps']))
    with concurrent.futures.ThreadPoolExecutor(8) as ex: results=dict(ex.map(work,members.items()))
    a.record.write_text(json.dumps(results,indent=2)+'\n')
    print('requested',len(members),'received',sum('error' not in v for v in results.values()))
