"""Extract the native SIGNALIS inputs from whole video, using upstream Tasks models."""
import argparse, csv, hashlib, json, time
from pathlib import Path
import cv2
import mediapipe as mp

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def extract(path, output, models):
    started=time.perf_counter()
    api=mp.tasks.vision
    def base(name): return mp.tasks.BaseOptions(model_asset_path=str(models/name),delegate=mp.tasks.BaseOptions.Delegate.CPU)
    hand=api.HandLandmarkerOptions(base_options=base('hand_landmarker.task'), running_mode=api.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
    pose=api.PoseLandmarkerOptions(base_options=base('pose_landmarker_lite.task'), running_mode=api.RunningMode.VIDEO)
    cap=cv2.VideoCapture(str(path)); fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps<=0: raise ValueError(path)
    frames=[]; next_s=0.; n=0
    with api.HandLandmarker.create_from_options(hand) as h, api.PoseLandmarker.create_from_options(pose) as p:
        while True:
            ok,v=cap.read()
            if not ok:break
            t=n/fps;n+=1
            if t+1e-7<next_s: continue
            next_s+=1/min(12.,fps)
            im=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(v,cv2.COLOR_BGR2RGB))
            hands=h.detect_for_video(im,round(t*1000)); body=p.detect_for_video(im,round(t*1000))
            coords=[[[0.,0.,0.] for _ in range(21)] for _ in range(2)]
            present=[False,False]
            for landmarks,side in zip(hands.hand_landmarks,hands.handedness):
                idx=0 if side[0].category_name=='Left' else 1
                coords[idx]=[[point.x,point.y,point.z] for point in landmarks];present[idx]=True
            body_present=bool(body.pose_landmarks)
            points= [[body.pose_landmarks[0][i].x,body.pose_landmarks[0][i].y] for i in (0,11,12)] if body_present else [[0.,0.]]*3
            frames.append(dict(t=t,manos=coords,presente=present,cuerpo=points,cuerpo_ok=body_present))
            aspect=v.shape[1]/v.shape[0]
    cap.release()
    if not frames: raise ValueError(path)
    output.write_text(json.dumps(dict(aspect=aspect,frames=frames,source_sha256=sha(path),seconds=time.perf_counter()-started),separators=(',',':')))
    print(output.name,len(frames),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path);parser.add_argument('models',type=Path);parser.add_argument('out',type=Path)
    opt=parser.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    for i,name in enumerate('uno dos tres cuatro cinco seis siete ocho nueve diez'.split(),1):
        paths=[f for f in opt.source.iterdir() if f.stem.lower() in (name,str(i),f'{i:02d}') and f.suffix in ('.avi','.mp4')]
        if len(paths)!=1: raise ValueError(paths)
        extract(paths[0],opt.out/f'{i}.json',opt.models)
