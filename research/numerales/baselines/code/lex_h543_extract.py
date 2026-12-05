"""Selección de H543 en el cuadro completo de los clips de desarrollo monovista."""
import cv2, mediapipe as mp, numpy as np
from visual import FACE
from obra_pose import observed

def detect(p):
 cap=cv2.VideoCapture(str(p))
 assert cap.isOpened()
 n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
 ids=np.rint(np.linspace(0,n-1,48)).astype(int)
 frames=[];masks=[]
 with mp.solutions.holistic.Holistic(model_complexity=1,smooth_landmarks=True) as det:
  index=-1
  for target in ids:
   while index<target:
    assert cap.grab()
    index+=1
   ok,img=cap.retrieve();assert ok
   h,w=img.shape[:2];im=img
   hh,ww=im.shape[:2]
   ret=det.process(cv2.cvtColor(cv2.resize(im,(400,round(hh*400/ww)),interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB))
   comp=(observed(ret.pose_landmarks,range(33),ww,hh,True),observed(ret.left_hand_landmarks,range(21),ww,hh),observed(ret.right_hand_landmarks,range(21),ww,hh),observed(ret.face_landmarks,FACE,ww,hh))
   x=np.concatenate([a for a,b in comp]);m=np.concatenate([b for a,b in comp]);width=np.linalg.norm(x[11]-x[12])
   if m[11] and m[12] and width>1e-5:x=np.where(m[:,None],np.clip((x-(x[11]+x[12])/2)/width,-8,8),0).astype(np.float32)
   else:m[:]=False;x[:]=0
   frames.append(x);masks.append(m)
 cap.release()
 return np.stack(frames),np.stack(masks),ids/fps,n/fps
