"""Extract the six dictionary clips as single frontal tracks with the same SF1 convention, retaining real timestamps."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
import feats
from visual import FACE
from obra_pose import observed
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('manifest','media','out','receipt'):p.add_argument(k,type=Path)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    rows=json.loads(a.manifest.read_text());stats={}
    cv2.setNumThreads(1)
    for r in rows:
        name=r['id'];src=a.media/(name+'.mp4')
        assert hashlib.sha256(src.read_bytes()).hexdigest()==r['sha256']
        cap=cv2.VideoCapture(str(src));fps=cap.get(cv2.CAP_PROP_FPS);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        vals=[];pts=[];ms=[];ts=[];i=0;nxt=0.;start=time.perf_counter()
        with mp.solutions.holistic.Holistic(model_complexity=1,smooth_landmarks=True) as detector:
            while cap.grab():
                t=i/fps;i+=1
                if t+1e-7<nxt:continue
                nxt+=1/min(15,fps);ok,im=cap.retrieve()
                if not ok:raise ValueError(src.name)
                if name=='sign_476':
                    w=im.shape[1];im=im[:,round(.16*w):round(.62*w)]
                h,w=im.shape[:2]
                if w>600:im=cv2.resize(im,(600,round(600*h/w)),interpolation=cv2.INTER_AREA)
                result=detector.process(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
                full=np.zeros((543,2),dtype=np.float32);conf=np.zeros(543,dtype=np.float32)
                comp=(result.pose_landmarks,result.face_landmarks,result.left_hand_landmarks,result.right_hand_landmarks)
                for g,(lo,hi) in zip(comp,[(0,33),(33,501),(501,522),(522,543)]):
                    if g is not None:
                        full[lo:hi]=[(s.x,s.y) for s in g.landmark]
                        conf[lo:hi]=[s.visibility if lo==0 else 1. for s in g.landmark]
                vals.append(feats.from_holistic(full,conf,1,1))
                groups=(observed(comp[0],range(33),w,h,True),observed(comp[2],range(21),w,h),observed(comp[3],range(21),w,h),observed(comp[1],FACE,w,h))
                xy=np.concatenate([x for x,m in groups]);mask=np.concatenate([m for x,m in groups]);sc=np.linalg.norm(xy[11]-xy[12])
                if not mask[11:13].all() or sc<1e-6:xy[:]=0;mask[:]=False
                else:xy=np.where(mask[:,None],np.clip((xy-(xy[11]+xy[12])/2)/sc,-8,8),0)
                pts.append(xy);ms.append(mask);ts.append(t)
        cap.release();sf=np.stack(vals)
        # Match the encoder's 15 Hz cadence for low-fps recordings using sample-and-hold; new frames are never counted as observations.
        ticks=np.arange(0,n/fps,1/15);idx=np.clip(np.searchsorted(ts,ticks,side='right')-1,0,len(sf)-1)
        np.savez_compressed(a.out/(name+'.npz'),sf=sf[idx],time=ticks,xy=pts,mask=ms,t=ts,d=n/fps)
        stats[name]=dict(sha256=r['sha256'],native_fps=fps,native_frames=n,sampled=len(ts),input_ticks=len(idx),both_shoulders=int(np.stack(ms)[:,11:13].all(1).sum()),hand_ticks=int((sf[:,-2:]>.5).any(1).sum()),seconds=time.perf_counter()-start)
    a.receipt.write_text(json.dumps(stats,indent=2)+'\n')
