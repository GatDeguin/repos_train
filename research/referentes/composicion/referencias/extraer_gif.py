"""Decode the two composition examples directly with exact centisecond GIF timestamps."""
import argparse,collections,hashlib,json,time
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image,ImageSequence
import feats

def run(src,out,models):
    sha=hashlib.sha256(src.read_bytes()).hexdigest();start=time.perf_counter()
    api=mp.tasks.vision
    def base(name):return mp.tasks.BaseOptions(model_asset_path=str(models/name),delegate=mp.tasks.BaseOptions.Delegate.CPU)
    handcfg=api.HandLandmarkerOptions(base_options=base('hand_landmarker.task'),running_mode=api.RunningMode.VIDEO,num_hands=2,min_hand_detection_confidence=.5,min_tracking_confidence=.5)
    posecfg=api.PoseLandmarkerOptions(base_options=base('pose_landmarker_lite.task'),running_mode=api.RunningMode.VIDEO)
    s=[];times=[];sample=[];nd={12:0,15:0};clock=0;durs=[];pixel=set();num=0
    with Image.open(src) as gif,mp.solutions.holistic.Holistic(model_complexity=1,static_image_mode=False,smooth_landmarks=True,refine_face_landmarks=False) as hd,api.HandLandmarker.create_from_options(handcfg) as ld,api.PoseLandmarker.create_from_options(posecfg) as pd:
        for frame in ImageSequence.Iterator(gif):
            n=frame.info.get('duration',None)
            if not isinstance(n,int) or n<=0:raise ValueError(n)
            t=clock/1000.;clock+=n;durs.append(n);num+=1
            rgb=np.asarray(frame.convert('RGB'));h,w=rgb.shape[:2];pixel.add(hashlib.sha256(rgb.tobytes()).digest())
            if t+1e-7>=nd[15]/15:
                nd[15]+=1
                z=hd.process(rgb);X=np.zeros((543,2),np.float32);conf=np.zeros(543,np.float32)
                for g,(lo,hi) in zip((z.pose_landmarks,z.face_landmarks,z.left_hand_landmarks,z.right_hand_landmarks),((0,33),(33,501),(501,522),(522,543))):
                    if g:
                        X[lo:hi]=[(p.x,p.y) for p in g.landmark];conf[lo:hi]=[p.visibility for p in g.landmark] if lo==0 else 1.
                s.append(feats.from_holistic(X,conf,1,1));times.append(t)
            if t+1e-7>=nd[12]/12:
                nd[12]+=1;im=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
                ms=round(t*1000);hands=ld.detect_for_video(im,ms);body=pd.detect_for_video(im,ms)
                coords=np.zeros((2,21,3));observed=[False,False]
                for pts,side in zip(hands.hand_landmarks,hands.handedness):
                    idx=0 if side[0].category_name=='Left' else 1;coords[idx]=[(p.x,p.y,p.z) for p in pts];observed[idx]=True
                present=bool(body.pose_landmarks)
                pose=[(body.pose_landmarks[0][i].x,body.pose_landmarks[0][i].y) for i in (0,11,12)] if present else [[0.,0.]]*3
                sample.append(dict(t=t,manos=coords.tolist(),presente=observed,cuerpo=pose,cuerpo_ok=present))
    sf=np.array(s,np.float32);np.savez_compressed(out/(src.stem+'.npz'),sf=sf,time=times,sha256=sha)
    (out/(src.stem+'.json')).write_text(json.dumps(dict(frames=sample,aspect=w/h,source_sha256=sha),separators=(',',':')))
    return dict(source_sha256=sha,presented_frames=num,unique_decoded_RGB_frames=len(pixel),delay_ms_histogram=collections.Counter(durs),duration_s=clock/1000.,shape=[h,w],SLI_n=len(s),SLI_hands=int(np.any(sf[:,354:]>0,axis=1).sum()),SIGNALIS_n=len(sample),SIGNALIS_hands=sum(any(r['presente']) for r in sample),SIGNALIS_body=sum(r['cuerpo_ok'] for r in sample),elapsed_s=time.perf_counter()-start)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('media','out','models','receipt'):p.add_argument(k,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1)
    with open(a.receipt,'w') as f:json.dump({v:run(a.media/f'horas_{v}.gif',a.out,a.models) for v in (2,3)},f,indent=2)
