"""Extract local RGB using body wrists/elbows only. Keep outputs private."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageSequence


def stream(path):
    if path.suffix == ".gif":
        start = 0.0
        with Image.open(path) as gif:
            for frame in ImageSequence.Iterator(gif):
                duration = float(frame.info["duration"]) / 1000
                yield start, duration, np.asarray(frame.convert("RGB"))
                start += duration
    else:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        assert fps > 0 and cap.isOpened()
        try:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx / fps, 1 / fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                idx += 1
        finally:
            cap.release()


def observe(landmarks, shape):
    h, w = shape[:2]
    xy = np.array([[p.x*w,p.y*h] for p in landmarks])
    if min(landmarks[i].visibility for i in (11,12)) < .35:
        return
    width = np.linalg.norm(xy[11]-xy[12])
    if width < 1:
        return
    sides = [i for i in (15,16) if min(landmarks[j].visibility for j in (i,i-2))>=.35]
    if not sides:
        return
    wrist = min(sides,key=lambda i:xy[i,1])
    center = xy[wrist] + .40*(xy[wrist]-xy[wrist-2])
    if not (0 <= center[0] < w and 0 <= center[1] < h):
        return
    side = int(round(np.clip(.70*width,12,.45*min(h,w))))
    height = (xy[11:13,1].mean()-xy[wrist,1])/width
    return center,side,height,wrist


def patch(rgb, center, side):
    # Integer patch, replicate border; output pixel centers follow OpenCV resize.
    x, y = np.floor(center-side/2).astype(int)
    xs = np.arange(x,x+side).clip(0,rgb.shape[1]-1)
    ys = np.arange(y,y+side).clip(0,rgb.shape[0]-1)
    return cv2.resize(rgb[ys[:,None],xs[None,:]], (140,140),interpolation=cv2.INTER_CUBIC)


def read_clip(path,out):
    tic = time.perf_counter()
    rec = []
    target, sampled, decoded, duration = 0.,0,0,0.
    with mp.solutions.pose.Pose(model_complexity=1,min_detection_confidence=.5,min_tracking_confidence=.5) as pose:
        for idx,(start,delta,rgb) in enumerate(stream(path)):
            decoded += 1
            duration = start+delta
            if start + 1e-8 < target:
                continue
            target = (int(np.floor((start + 1e-8)*10))+1) / 10
            sampled += 1
            prediction = pose.process(rgb)
            if not prediction.pose_landmarks:
                continue
            result = observe(prediction.pose_landmarks.landmark,rgb.shape)
            if result is None:
                continue
            center,side,ht,wrist = result
            shifted = center.copy()
            shifted[0] += side if center[0] < rgb.shape[1]/2 else -side
            rec.append((idx,ht,wrist,side,patch(rgb,center,side),patch(rgb,shifted,side)))
    keep = sorted(sorted(range(len(rec)),key=lambda i:-rec[i][1])[:(len(rec)+1)//2])
    if len(keep)>12:
        keep = [keep[i] for i in np.linspace(0,len(keep)-1,12).round().astype(int)]
    def images(i):
        return np.stack([rec[k][i] for k in keep]) if keep else np.empty((0,140,140,3),np.uint8)
    np.savez_compressed(out,real=images(4),shifted=images(5))
    return dict(file_sha256=sha256(path.read_bytes()).hexdigest(),decoded=decoded,
                seconds=round(duration,6),sampled=sampled,eligible=len(rec),selected=len(keep),
                native_indices=[rec[k][0] for k in keep],window_px=[rec[k][3] for k in keep],
                selected_wrist_ids=[rec[k][2] for k in keep],extract_s=round(time.perf_counter()-tic,4))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("role",choices=["dictionary","hours"])
    p.add_argument("source",type=Path)
    p.add_argument("private",type=Path)
    args=p.parse_args()
    args.private.mkdir(parents=True,exist_ok=True)
    if args.role=="dictionary":
        inputs=[(f"{s}_{n}",args.source/s/f"num_{n:02d}.{ext}") for s,ext in [("A","avi"),("B","mp4")] for n in range(1,11)]
    else:
        inputs=[(f"H_{n}",args.source/f"horas_{n}.gif") for n in (2,3)]
    starts=time.perf_counter()
    results={}
    for id_,path in inputs:
        results[id_]=read_clip(path,args.private/(id_+".npz"))
        print(id_,results[id_]['sampled'],results[id_]['eligible'],flush=True)
    data=dict(role=args.role,clips=results,total_s=round(time.perf_counter()-starts,4))
    (args.private/(args.role+".json")).write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    main()
