"""Extract camera-domain LSA64 coordinates; exact frozen V6.2 extractor."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse, concurrent.futures as cf, hashlib, json, pathlib, tempfile, zipfile, traceback, sys, time
import cv2, numpy as np
from v62_tasks_extractor import Extractor
ROOT=pathlib.Path(__file__).resolve().parents[1]
cv2.setNumThreads(1)
EXTRACTOR_SHA='db33a8590f7725ac804d82b168cb085dcddf6cc99295102f207a61116662e004'
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def task(args):
    ident,member,archive,models,out=args
    try:
        with zipfile.ZipFile(archive) as z:
            data=z.read(member)
        digest=hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp)/('clip'+pathlib.PurePosixPath(member).suffix)
            p.write_bytes(data); del data
            cap=cv2.VideoCapture(str(p))
            fps=cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not np.isfinite(fps) or fps<=0:raise ValueError('invalid video or fps')
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            index=0;next_time=0.;xs=[];ms=[];n_h=[];statuses=[];start=time.perf_counter()
            try:
                with Extractor(models) as e:
                    while True:
                        ok,f=cap.read()
                        if not ok:break
                        t=index/fps;index+=1
                        if t+1e-9<next_time:continue
                        next_time=(int(t*15+1e-9)+1)/15
                        h,w=f.shape[:2];ratio=min(1.,960/max(h,w))
                        if ratio<1:f=cv2.resize(f,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA)
                        x,m,n,st=e.process(f,round(len(xs)*1000/15));xs.append(x);ms.append(m);n_h.append(n);statuses.append(st)
                        if len(xs)>150:raise ValueError('V6.2 rejects clips over 150 sampled frames')
            finally:cap.release()
        if not xs:raise ValueError('empty clip')
        x=np.stack(xs);m=np.stack(ms)
        assert x.shape==(len(xs),75,2) and m.shape==(len(xs),75) and m.dtype==np.bool_ and np.isfinite(x).all() and np.all(x[~m]==0)
        target=pathlib.Path(out)/(ident+'.npz')
        np.savez_compressed(target,xy=x,mask=m)
        return ident,dict(member=member,video_sha256=digest,pose_sha256=sha(target),source_fps=fps,source_width=width,source_height=height,source_frames=index,frames=len(xs),hand_frames=int(m[:,33:].any(1).sum()),shoulder_frames=int(m[:,11:13].all(1).sum()),extract_seconds=time.perf_counter()-start)
    except Exception as e:return ident,dict(error=str(e))
def main():
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--archive',required=True);p.add_argument('--models',required=True);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    assert sha(ROOT/'tools/v62_tasks_extractor.py')==EXTRACTOR_SHA
    plan=ROOT/'requests/v62_camera_panel.json';spec=json.loads(plan.read_text(encoding='utf-8'));g=next(g for g in spec['groups'] if g['name']==a.group)
    ids=set(g['ids']);assert len(ids)==64*len(g['signers'])
    out=pathlib.Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);archive=pathlib.Path(a.archive).resolve();models=pathlib.Path(a.models).resolve()
    found={}
    with zipfile.ZipFile(archive) as z:
        for r in z.infolist():
            name=pathlib.PurePosixPath(r.filename);i=name.stem
            if i not in ids or name.suffix.lower() not in ('.mp4','.avi','.mov','.m4v'):continue
            if i in found or not 0<r.file_size<=50_000_000:raise ValueError('invalid member '+i)
            found[i]=r.filename
    rows={i:dict(error='missing source video') for i in ids-found.keys()}
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,r in pool.map(task,[(i,name,archive,models,out) for i,name in sorted(found.items())]):
            rows[i]=r
            if len(rows)%16==0:print('processed',len(rows),'/',len(ids),flush=True)
    manifest=dict(schema=1,group=g['name'],split=g['split'],signers=g['signers'],repetition=g['repetition'],requested=sorted(ids),plan_sha256=sha(plan),archive_sha256=sha(archive),extractor_sha256=EXTRACTOR_SHA,source=spec['source'],rows=rows,coverage=sum('error' not in v for v in rows.values()),requested_count=len(ids))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Verified extraction',manifest['coverage'],'/',len(ids),flush=True)
    if manifest['coverage']!=len(ids):sys.exit(2)
if __name__=='__main__':main()
