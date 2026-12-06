"""Post-development observation audit. Pose-guided hand search reused identically on both GIFs."""
import argparse,hashlib,json,time
from pathlib import Path
import cv2,mediapipe as mp,numpy as np
from PIL import Image,ImageSequence

def track(src,dst):
    im=Image.open(src); raw=[];times=[];checks=[];clock=0;last=-1e3;n=0;begin=time.perf_counter()
    with mp.solutions.holistic.Holistic(model_complexity=1,min_detection_confidence=.5,min_tracking_confidence=.5) as hol, mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=2,model_complexity=1,min_detection_confidence=.35) as hands:
        for frame in ImageSequence.Iterator(im):
            at=clock/1000;clock+=frame.info['duration'];n+=1
            if at+1e-8<last+1/12:continue
            last=at;arr=np.asarray(frame.convert('RGB'));H,W=arr.shape[:2]
            crop=cv2.resize(arr,(528,round(H*528/W)),interpolation=cv2.INTER_CUBIC)
            r=hol.process(crop);xy=np.full((2,21,3),np.nan,dtype='f');kind=['missing']*2
            if r.pose_landmarks:
                pose=r.pose_landmarks.landmark
                def pix(k):return np.array((pose[k].x*W,pose[k].y*H))
                scale=np.linalg.norm(pix(11)-pix(12))
                for ix,hand in enumerate((r.left_hand_landmarks,r.right_hand_landmarks)):
                    wrist=pix(15+ix);elbow=pix(13+ix)
                    if scale<9 or pose[15+ix].visibility<.30:continue
                    candidates=[]
                    if hand:
                        candidates.append(([[(s.x),(s.y),s.z] for s in hand.landmark],'holistic'))
                    if not hand or np.linalg.norm(np.array(candidates[0][0][0][:2])*[W,H]-wrist)>.55*scale:
                        mid=wrist+.18*(wrist-elbow);rad=.54*scale
                        x0,y0=np.floor(mid-rad).astype(int);x1,y1=np.ceil(mid+rad).astype(int)
                        x0=max(0,x0);y0=max(0,y0);x1=min(W,x1);y1=min(H,y1)
                        if min(x1-x0,y1-y0)>7:
                            patch=cv2.resize(arr[y0:y1,x0:x1],(256,256),interpolation=cv2.INTER_CUBIC)
                            res=hands.process(patch)
                            for det in res.multi_hand_landmarks or ():
                                candidates.append(([[(x0+s.x*(x1-x0))/W,(y0+s.y*(y1-y0))/H,s.z*(x1-x0)/W] for s in det.landmark],'wrist_crop'))
                    best=None
                    for geom,source in candidates:
                        k=np.asarray(geom)
                        err=float(np.linalg.norm(k[0,:2]*[W,H]-wrist)/scale)
                        span=np.linalg.norm((k[9,:2]-k[0,:2])*[W,H])/scale
                        if err<=.55 and .06<=span<=.70 and (best is None or err<best[0]):best=(err,source,k)
                    if best:_,kind[ix],xy[ix]=best
                if np.isfinite(xy[:,0,0]).all() and np.linalg.norm((xy[0,0,:2]-xy[1,0,:2])*[W,H])<.10*scale:
                    # Both slots following the same wrist is ambiguous; retain the closer anatomical assignment.
                    errs=[np.linalg.norm(xy[i,0,:2]*[W,H]-pix(15+i)) for i in range(2)]
                    drop=int(np.argmax(errs));xy[drop]=np.nan;kind[drop]='ambiguous'
            times.append(at);raw.append(xy);checks.append(kind)
    raw=np.stack(raw);seconds=clock/1000;duration=time.perf_counter()-begin;source_sha=hashlib.sha256(src.read_bytes()).hexdigest()
    np.savez_compressed(dst,coords=raw,hw=[H,W],time=times,total_frames=n,fps=n/seconds,duration=seconds,seconds=duration,sha256=source_sha)
    return dict(frames=n,sampled=len(raw),hand_frames=int(np.isfinite(raw[:,:,0,0]).any(1).sum()),two_hand_frames=int(np.isfinite(raw[:,:,0,0]).all(1).sum()),source_sha256=source_sha,source_seconds=seconds,extraction_seconds=duration,from_holistic=sum(s=='holistic' for k in checks for s in k),from_wrist_crop=sum(s=='wrist_crop' for k in checks for s in k))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('media',type=Path);p.add_argument('destination',type=Path);p.add_argument('report',type=Path);a=p.parse_args()
    a.destination.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1)
    result={f'horas_{i}':track(a.media/f'horas_{i}.gif',a.destination/f'horas_{i}.npz') for i in (2,3)}
    a.report.write_text(json.dumps(result,indent=2)+'\n')
