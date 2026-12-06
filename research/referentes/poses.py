"""Convert catalog TRAIN single-person poses to the published SF1 input convention, with explicit selection."""
import argparse, concurrent.futures, hashlib, json, time
from pathlib import Path
import urllib.request
import numpy as np
from pose_format import Pose
import feats
import train_data

def convert(buf):
    p=Pose.read(buf)
    data=np.ma.asarray(p.body.data)
    if data.ndim!=4 or data.shape[1]!=1:raise ValueError('requires_one_pose_track')
    dim=p.header.dimensions
    if not(dim.width and dim.height and p.body.fps>0):raise ValueError('invalid_grid')
    components=[(c.name,len(c.points)) for c in p.header.components]
    wanted=[('POSE_LANDMARKS',33),('FACE_LANDMARKS',468),('LEFT_HAND_LANDMARKS',21),('RIGHT_HAND_LANDMARKS',21)]
    if components!=wanted:raise ValueError('unsupported_landmark_layout')
    a=np.asarray(data.filled(0))[:,0]; conf=np.asarray(p.body.confidence)[:,0]
    fps=float(p.body.fps); idx=np.unique(np.rint(np.arange(0,len(a),max(1.,fps/15))).astype(int));idx=idx[idx<len(a)]
    x=a[idx];c=conf[idx].copy();c[~np.isfinite(x).all(-1)]=0.;x=np.nan_to_num(x)
    sf=np.stack([feats.from_holistic(xx,cc,dim.width,dim.height) for xx,cc in zip(x,c)])
    return dict(sf=sf,time=idx/fps,sha256=hashlib.sha256(buf).hexdigest(),source_bytes=len(buf),native_frames=len(a),fps=fps)
def process(args):
    ident,r,dst=args
    if dst.exists():
        with np.load(dst,allow_pickle=False) as z:return ident,{k:z[k].item() for k in ('sha256','source_bytes','native_frames','fps')}
    error=''
    for _ in range(2):
        try:
            req=urllib.request.Request(train_data.url_t(r['pose'],'pose'),headers={'User-Agent':'SLT-LSA public research'})
            with urllib.request.urlopen(req,timeout=28) as response:buf=response.read()
            d=convert(buf)
            np.savez_compressed(dst,**d)
            return ident,{k:d[k] for k in ('sha256','source_bytes','native_frames','fps')}
        except ValueError as e:return ident,{'error':str(e)[:100]}
        except Exception as e:error=type(e).__name__
    return ident,{'error':error}
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('manifest','cache','receipts'):p.add_argument(arg,type=Path)
    a=p.parse_args();bank=json.loads(a.manifest.read_text());a.cache.mkdir(exist_ok=True,parents=True)
    jobs=[]
    for split in ('fit','dev'):
        for r in bank[split]:
            key=hashlib.sha256(r['id'].encode()).hexdigest();jobs.append((key,r,a.cache/(key+'.npz')))
    receipts={}
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        for future in concurrent.futures.as_completed([ex.submit(process,j) for j in jobs]):
            k,v=future.result();receipts[k]=v
            if len(receipts)%20==0:print(len(receipts),sum('error' not in x for x in receipts.values()),flush=True)
    a.receipts.write_text(json.dumps(receipts,sort_keys=True,indent=2)+'\n')
