"""MediaPipe Tasks RGB -> normalized body33/left21/right21 XY and masks.
One signer; no labels, captions, cached keypoints or reflection are passed in.
Conservative geometric hand assignment is an extractor interface, not a sign rule.
"""
from pathlib import Path
from itertools import product
import numpy as np
import cv2
import hashlib

def bind_hands(pose, valid, hands, aspect=1.0):
    out=np.zeros((2,21,2),np.float32); mask=np.zeros((2,21),bool)
    n=len(hands)
    if not n: return out,mask,'none'
    if n>2 or not valid[[11,12]].all(): return out,mask,'unsupported'
    metric=np.array([aspect,1.],np.float32)
    span=np.linalg.norm((pose[11]-pose[12])*metric)
    if not np.isfinite(span) or span<1e-6:return out,mask,'unsupported'
    cost=np.full((n,2),np.inf)
    for j,h in enumerate(hands):
        if h.shape!=(21,2) or not np.isfinite(h).all():continue
        for k,w in enumerate([15,16]):
            if valid[w]:cost[j,k]=np.linalg.norm((h[0]-pose[w])*metric)/span
    candidates=[]
    for a in product((-1,0,1),repeat=n):
        slots=[k for k in a if k>=0]
        if len(set(slots))!=len(slots):continue
        if any(cost[j,k]>.65 for j,k in enumerate(a) if k>=0):continue
        candidates.append((len(slots),sum(cost[j,k] for j,k in enumerate(a) if k>=0),a))
    bestn=max(c[0] for c in candidates); top=sorted((c for c in candidates if c[0]==bestn),key=lambda c:c[1]); best=top[0]
    for j,k in enumerate(best[2]):
        if k<0:continue
        alternative=min((c[1] for c in top if c[2][j]!=k),default=np.inf)
        if alternative-best[1]<.10:continue
        out[k]=hands[j];mask[k]=True
    return out,mask,'assigned' if mask.any() else 'ambiguous_or_unsupported'

class Extractor:
    def __init__(self, models):
        import mediapipe as mp
        self.mp=mp; V=mp.tasks.vision; B=mp.tasks.BaseOptions; root=Path(models)
        if mp.__version__!='0.10.32':raise RuntimeError('Expected MediaPipe 0.10.32')
        for name,digest in {'hand_landmarker.task':'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1','pose_landmarker_full.task':'4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad'}.items():
            with (root/name).open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual!=digest:raise ValueError('Unexpected extractor model hash: '+name)
        self.pose=V.PoseLandmarker.create_from_options(V.PoseLandmarkerOptions(base_options=B(model_asset_path=str(root/'pose_landmarker_full.task')),running_mode=V.RunningMode.VIDEO,num_poses=1))
        try:self.hands=V.HandLandmarker.create_from_options(V.HandLandmarkerOptions(base_options=B(model_asset_path=str(root/'hand_landmarker.task')),running_mode=V.RunningMode.VIDEO,num_hands=2))
        except BaseException:self.pose.close();raise
        self.last=-1
    def close(self):self.hands.close();self.pose.close()
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def process(self,bgr,ms):
        if ms<=self.last:raise ValueError('timestamp must increase')
        self.last=ms
        h,w=bgr.shape[:2]; scale=min(1,960/max(h,w))
        if scale<1:bgr=cv2.resize(bgr,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
        rgb=np.ascontiguousarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)); image=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=rgb)
        p=self.pose.detect_for_video(image,ms); r=self.hands.detect_for_video(image,ms)
        pose=np.zeros((33,2),np.float32); v=np.zeros(33,bool)
        if p.pose_landmarks:
            pts=p.pose_landmarks[0]; pose=np.array([[k.x,k.y] for k in pts],np.float32)
            v=np.isfinite(pose).all(1)&np.array([(k.visibility if k.visibility is not None else 0)>=.5 and (k.presence if k.presence is not None else 0)>=.5 for k in pts]);pose=np.where(v[:,None],pose,0)
        hs=[np.array([[k.x,k.y] for k in hand],np.float32) for hand in r.hand_landmarks]
        hand,mask,status=bind_hands(pose,v,hs,rgb.shape[1]/rgb.shape[0]);return np.concatenate([pose,hand.reshape(42,2)]),np.concatenate([v,mask.reshape(42)]),len(hs),status
