"""Produce the upstream 356-D sign recognition features and inter-part distances from actual RGB videos."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import cv2
import mediapipe as mp
import numpy as np
import feats

def extract(args):
    src,dst,expected=args
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    if expected and digest!=expected:raise ValueError(f'hash: {src.name}')
    dst.parent.mkdir(exist_ok=True,parents=True)
    if dst.is_file():return dst.name
    cv2.setNumThreads(1)
    started=time.perf_counter()
    cap=cv2.VideoCapture(str(src))
    if not cap.isOpened():raise ValueError(src.name)
    fps=cap.get(cv2.CAP_PROP_FPS);n=0;next_t=0.;sf=[];dist=[];times=[]
    with mp.solutions.holistic.Holistic(model_complexity=1,static_image_mode=False,smooth_landmarks=True,refine_face_landmarks=False) as detector:
        while cap.grab():
            t=n/fps;n+=1
            if t+1e-7<next_t:continue
            next_t+=1/min(fps,15)
            ok,img=cap.retrieve()
            if not ok:raise ValueError(src.name)
            if img.shape[1]>600:img=cv2.resize(img,(600,round(600*img.shape[0]/img.shape[1])),interpolation=cv2.INTER_AREA)
            r=detector.process(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
            comps=(r.pose_landmarks,r.face_landmarks,r.left_hand_landmarks,r.right_hand_landmarks)
            X=np.zeros((543,2),np.float32);conf=np.zeros(543,np.float32)
            for group,(lo,hi) in zip(comps,((0,33),(33,501),(501,522),(522,543))):
                if group is None:continue
                X[lo:hi]=[(s.x,s.y) for s in group.landmark]
                conf[lo:hi]=[s.visibility for s in group.landmark] if lo==0 else 1.
            sf.append(feats.from_holistic(X,conf,1,1))
            pix=X*np.array([img.shape[1]/img.shape[0],1]);scale=np.linalg.norm(pix[11]-pix[12])
            ends=[501+i for i in [0,4,8,12,16,20]]+[522+i for i in [0,4,8,12,16,20]]
            markers=[33+i for i in (1,152,33,263,61,291,10)]+[11,12,23,24,501,522]
            differences=np.linalg.norm(pix[ends,None]-pix[None,markers],axis=2)
            mask=(conf[ends,None]>0)&(conf[None,markers]>0)&(scale>1e-4)
            dist.append(np.where(mask,differences/max(scale,1e-4),np.nan))
            times.append(t)
    cap.release()
    if len(sf)<1:raise ValueError(src.name)
    np.savez_compressed(dst,sf=np.array(sf,dtype='f'),contact=np.array(dist,dtype='f'),time=times,sha256=digest,seconds=time.perf_counter()-started)
    return dst.name

def main():
    p=argparse.ArgumentParser()
    for arg in ('manifest','videos','out'):p.add_argument(arg,type=Path)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args(); jobs=[]
    for r in json.loads(a.manifest.read_text()):
        if r['presentation']=='multiview' or r['id'] in ('sign_171','sign_175','sign_178','sign_246','sign_166','sign_464'): continue
        for side,suff in [('A','avi'),('B','mp4')]:
            base=Path(r['split'])/side/r['id']
            jobs.append((a.videos/base.with_suffix('.'+suff),a.out/base.with_suffix('.npz'),r[side+'_sha256']))
    with ProcessPoolExecutor(a.workers) as pool:
        for i,task in enumerate(as_completed([pool.submit(extract,x) for x in jobs]),1):
            task.result()
            if i%10==0:print(f'{i}/{len(jobs)}',flush=True)
if __name__=='__main__':main()
