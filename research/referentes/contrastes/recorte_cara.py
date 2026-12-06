"""Rescue only missing faces with an anatomically anchored crop, preserving timestamps."""
import argparse, json, time
from pathlib import Path
import cv2, mediapipe as mp, numpy as np
from extraer import frames
FACE=[1,4,10,13,14,17,33,133,159,145,263,362,386,374,61,291,70,63,105,66,107,336,296,334,293,300,78,308,152]

def rescue(path, zfile, dest):
    with np.load(zfile,allow_pickle=False) as data:z=dict(data)
    needed={round(float(t),6):i for i,t in enumerate(z['t']) if not z['mask'][i,75:].any()}
    rescued=0;start=time.perf_counter()
    if needed:
        with mp.solutions.pose.Pose(static_image_mode=True,model_complexity=1,min_detection_confidence=.5) as pose, mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=1,min_detection_confidence=.5) as mesh:
            for t,frame in frames(path):
                i=needed.get(round(t,6))
                if i is None:continue
                result=pose.process(frame)
                if not result.pose_landmarks:continue
                h,w=frame.shape[:2]
                root=result.pose_landmarks.landmark
                if min(root[k].visibility for k in (0,11,12))<=.2:continue
                nose,a,b=np.asarray([(root[k].x*w,root[k].y*h) for k in [0,11,12]])
                shoulder=np.linalg.norm(a-b)
                if shoulder<4:continue
                radius=1.35*shoulder/2
                x0,y0=np.maximum(0,(nose-radius).astype(int))
                x1,y1=np.minimum((w,h),np.ceil(nose+radius).astype(int))
                if min(x1-x0,y1-y0)<8:continue
                img=cv2.resize(frame[y0:y1,x0:x1],(320,320))
                face=mesh.process(img)
                if not face.multi_face_landmarks:continue
                ls=face.multi_face_landmarks[0].landmark
                coords=np.array([(x0+ls[k].x*(x1-x0),y0+ls[k].y*(y1-y0)) for k in FACE])
                z['xy'][i,75:]=np.clip((coords-(a+b)/2)/shoulder,-8,8)
                z['mask'][i,75:]=True;rescued+=1
    sec=time.perf_counter()-start
    z['seconds']=float(z['seconds'])+sec
    np.savez_compressed(dest,**z)
    return dict(before=len(z['t'])-len(needed),after=len(z['t'])-len(needed)+rescued,n=len(z['t']),extra_seconds=sec)

def main():
    p=argparse.ArgumentParser()
    for k in ['media','base','dest','report']:p.add_argument(k,type=Path)
    a=p.parse_args();cv2.setNumThreads(1);res={}
    for source,n in [('Cuaderno',6),('UNCuyo',2),('HandUp',2)]:
        dest=a.dest/source;dest.mkdir(parents=True,exist_ok=True);res[source]=[]
        for i in range(n):
            f=next(z for z in (a.media/source).glob(f'{i}.*') if z.suffix in ('.gif','.mp4'))
            res[source].append(rescue(f,a.base/source/f'{i}.npz',dest/f'{i}.npz'))
    a.report.write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
