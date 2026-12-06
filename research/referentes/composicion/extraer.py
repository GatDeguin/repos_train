"""Extract observations on actual GIF frames with explicit timestamps and missing hand masks."""
import argparse,hashlib,json,time
from pathlib import Path
import cv2,mediapipe as mp,numpy as np
from PIL import Image,ImageSequence
def extract(src,dst):
    im=Image.open(src);frames=[];ts=[];clock=0;last=-1e3;start=time.perf_counter();frame_count=0
    cv2.setNumThreads(1)
    with mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=2,model_complexity=1,min_detection_confidence=.5) as hands:
        for img in ImageSequence.Iterator(im):
            now=clock/1000;duration=img.info.get('duration',0)
            if duration<=0:raise ValueError('Missing positive frame duration')
            clock+=duration;frame_count+=1
            if now+1e-8<last+1/12:continue
            last=now
            pix=np.asarray(img.convert('RGB'));h,w=pix.shape[:2]
            coords=np.full((2,21,3),np.nan,dtype=np.float32)
            # Same fixed fallback for every input, independent of label.
            for left,top,right,bottom in [(0,0,w,h),(round(.18*w),round(.06*h),round(.82*w),round(.84*h))]:
                crop=pix[top:bottom,left:right]
                result=hands.process(cv2.resize(crop,(480,round(480*len(crop)/crop.shape[1])),interpolation=cv2.INTER_CUBIC))
                if not result.multi_hand_landmarks:continue
                for n,hand in enumerate(result.multi_hand_landmarks):
                    coords[n]=[[(k.x*(right-left)+left)/w,(k.y*(bottom-top)+top)/h,k.z*(right-left)/w] for k in hand.landmark]
                break
            frames.append(coords);ts.append(now)
    np.savez_compressed(dst,coords=frames,hw=[h,w],time=ts,seconds=time.perf_counter()-start,total_frames=frame_count,fps=frame_count/(clock/1000),duration=clock/1000,sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    return dict(file=src.name,frames=frame_count,seconds=clock/1000,sampled=len(ts),observed=int(np.isfinite(np.stack(frames)[:,:,0,0]).any(1).sum()),sha256=hashlib.sha256(src.read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('media',type=Path);p.add_argument('out',type=Path);p.add_argument('report',type=Path);p.add_argument('--names',nargs='+',required=True);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    data={n:extract(a.media/(n+'.gif'),a.out/(n+'.npz')) for n in a.names}
    a.report.write_text(json.dumps(data,indent=2)+'\n')
