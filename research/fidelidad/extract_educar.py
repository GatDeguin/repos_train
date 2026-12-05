"""Read a licensed single-reader story; emit temporary landmark arrays (no images)."""
import argparse
import hashlib
import json
import pathlib
import time
import cv2
import mediapipe as mp
import numpy as np

SHA = "a3479c14ececf52458929a0d79860e0d30056b79751076d35dc6a35b108ddc1d"
FACE = [1,4,10,13,14,17,33,133,159,145,263,362,386,374,61,291,70,63,105,66,107,336,296,334,293,300,78,308,152]
START, END = 105, 310


def extract(source, destination, hz):
    with open(source,"rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest() == SHA
    cv2.setNumThreads(1)
    video = cv2.VideoCapture(str(source))
    fps = video.get(cv2.CAP_PROP_FPS)
    assert fps == 30 and int(video.get(cv2.CAP_PROP_FRAME_COUNT))==11200
    target = np.arange(START*hz, END*hz)
    indices = np.rint(target*fps/hz).astype(int)
    assert video.set(cv2.CAP_PROP_POS_FRAMES, int(indices[0]))
    xy, masks, quality = [], [], []
    start = time.monotonic()
    with mp.solutions.holistic.Holistic(model_complexity=1, smooth_landmarks=True) as detector:
        pointer = 0
        for index in range(indices[0],indices[-1]+1):
            if not video.grab():
                raise ValueError(f"Truncated video at {index}")
            if index != indices[pointer]:
                continue
            ok, frame = video.retrieve()
            assert ok
            h, w = frame.shape[:2]
            crop = frame[round(.07*h):h,round(.02*w):round(.50*w)]
            ch,cw = crop.shape[:2]
            rgb = cv2.cvtColor(cv2.resize(crop,(400,round(400*ch/cw)),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            parts = detector.process(rgb)
            coords=np.zeros((104,2),np.float32)
            conf=np.zeros(104,np.float32)
            groups=((parts.pose_landmarks,range(33)),(parts.left_hand_landmarks,range(21)),(parts.right_hand_landmarks,range(21)),(parts.face_landmarks,FACE))
            k=0
            for j,(landmarks, ids) in enumerate(groups):
                for i in ids:
                    if landmarks is not None:
                        p=landmarks.landmark[i]
                        if np.isfinite((p.x,p.y)).all():
                            coords[k]=[p.x*cw,p.y*ch]
                            conf[k]=p.visibility if j==0 else 1.
                    k+=1
            width=np.linalg.norm(coords[11]-coords[12])
            valid=(conf>0) & (width>1e-5) & (min(conf[11],conf[12])>0)
            centered=np.clip((coords-(coords[11]+coords[12])/2)/max(width,1e-5),-8,8)
            xy.append(np.where(valid[:,None],centered,0));masks.append(valid);quality.append(conf)
            pointer+=1
            if pointer%400==0:
                print(json.dumps({"frames":pointer,"seconds":time.monotonic()-start}),flush=True)
    video.release()
    assert pointer==len(indices)
    x,m,conf=map(np.asarray,(xy,masks,quality))
    np.savez_compressed(destination,xy=x,mask=m,confidence=conf,t=target/hz,frame=indices)
    print(json.dumps(dict(video_sha256=SHA,grid_hz=hz,start=START,end=END,roi=[.02,.07,.5,1.],
        samples=len(m),shoulder_frames=int((m[:,11]&m[:,12]).sum()),hand_frames=int(m[:,33:75].any(1).sum()),
        two_hand_frames=int((m[:,33:54].any(1)&m[:,54:75].any(1)).sum()),face_frames=int(m[:,75:].any(1).sum()),
        mediapipe=mp.__version__,opencv=cv2.__version__,seconds=time.monotonic()-start)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=pathlib.Path)
    parser.add_argument("destination",type=pathlib.Path)
    parser.add_argument("--hz", type=int, choices=(8,30), default=8)
    args=parser.parse_args()
    extract(args.source,args.destination,args.hz)
