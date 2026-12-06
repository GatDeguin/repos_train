"""Private body-relative landmarks; the scorer never sees pixel text or file names."""
import argparse,hashlib,json,time
from pathlib import Path
import mediapipe as mp
import numpy as np
import cv2
from PIL import Image,ImageSequence

def frames(path):
    if path.suffix.lower()=='.gif':
        with Image.open(path) as im:
            ts=0.
            for s in ImageSequence.Iterator(im):
                ms=s.info.get('duration',100)/1000.
                yield ts,np.asarray(s.convert('RGB'));ts+=ms
    else:
        cap=cv2.VideoCapture(str(path));i=0;fps=cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok,x=cap.read()
            if not ok:break
            yield i/fps,cv2.cvtColor(x,cv2.COLOR_BGR2RGB);i+=1
        cap.release()

def extract(path,out,front=False):
    start=time.monotonic()
    stamps=[];positions=[];masks=[]
    with mp.solutions.holistic.Holistic(static_image_mode=True,model_complexity=1,min_detection_confidence=.5) as holistic:
        next_t=0.
        for stamp,fr in frames(path):
            if stamp+1e-7<next_t:continue
            next_t+=1/12
            if front:
                width=fr.shape[1];fr=fr[:,round(.16*width):round(.62*width)]
            result=holistic.process(fr)
            x=np.zeros((104,2),np.float32);m=np.zeros(104,bool);offset=0
            face=[1,4,10,13,14,17,33,133,159,145,263,362,386,374,61,291,70,63,105,66,107,336,296,334,293,300,78,308,152]
            for ls,inds,isbody in [(result.pose_landmarks,range(33),True),(result.left_hand_landmarks,range(21),False),(result.right_hand_landmarks,range(21),False),(result.face_landmarks,face,False)]:
                if ls is not None:
                    for j,idx in enumerate(inds):
                        q=ls.landmark[idx]
                        if not isbody or q.visibility>.2:
                            x[offset+j]=(q.x*fr.shape[1]/fr.shape[0],q.y);m[offset+j]=True
                offset+=len(inds)
            shoulder=np.linalg.norm(x[11]-x[12])
            if m[11] and m[12] and shoulder>1e-4:
                x=np.where(m[:,None],np.clip((x-(x[11]+x[12])*.5)/shoulder,-8,8),0)
            else:
                m[:]=False;x[:]=0
            stamps.append(stamp);positions.append(x);masks.append(m)
    np.savez_compressed(out,xy=positions,mask=masks,t=stamps,seconds=time.monotonic()-start,sha=hashlib.sha256(path.read_bytes()).hexdigest())
def main():
    p=argparse.ArgumentParser();p.add_argument('src',type=Path);p.add_argument('dest',type=Path);p.add_argument('groups',nargs='+');a=p.parse_args();cv2.setNumThreads(1)
    for g in a.groups:
        d=a.dest/g;d.mkdir(exist_ok=True,parents=True)
        for i in range(3):
            path=next(f for f in (a.src/g).glob(str(i)+'.*') if f.suffix in ('.avi','.mp4','.gif'))
            extract(path,d/(str(i)+'.npz'))
if __name__=='__main__':main()
