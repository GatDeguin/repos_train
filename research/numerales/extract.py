"""Extract hands at a fixed sampling rate and retain the landmarks without imputing missing hands."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

def extract(path, destination, front_panel=False):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    stamps = []
    sides = []
    hashes = []
    widths = []
    next_stamp = 0.0
    count = 0
    began = time.perf_counter()
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=0.5) as model:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = count / fps
            count += 1
            if now + 1e-7 < next_stamp:
                continue
            next_stamp += 1 / min(12., fps)
            if front_panel:
                w = frame.shape[1]
                frame = frame[:,round(.16*w):round(.62*w)]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = model.process(rgb)
            coords = np.full((2, 21, 3), np.nan, dtype=np.float32)
            hand = np.zeros(2, dtype=np.int8)
            for i, points in enumerate(results.multi_hand_landmarks or ()):
                coords[i] = [(p.x,p.y,p.z) for p in points.landmark]
                hand[i] = 1 if results.multi_handedness[i].classification[0].label == 'Left' else -1
            gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA)
            hashes.append(small)
            frames.append(coords)
            sides.append(hand)
            stamps.append(now)
            widths.append(frame.shape[:2])
    cap.release()
    if not count:
        raise ValueError(path)
    np.savez_compressed(destination, coords=frames, side=sides, time=stamps, thumbnails=hashes, hw=widths[0], fps=fps, total_frames=count, seconds=time.perf_counter()-began, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(destination.name,len(frames),sum(np.isfinite(x[:,0,0]).any() for x in frames),flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--front-panel',action='store_true')
    a=p.parse_args()
    a.dest.mkdir(exist_ok=True,parents=True)
    names='uno dos tres cuatro cinco seis siete ocho nueve diez'.split()
    for i,name in enumerate(names,1):
        paths=[path for path in a.source.iterdir() if path.stem.lower() in (name,str(i),f"{i:02d}") and path.suffix.lower() in ('.mp4','.avi','.mov','.gif')]
        if len(paths)!=1:
            print('missing or ambiguous',name,len(paths),flush=True)
            continue
        extract(paths[0],a.dest/f'{i}.npz',a.front_panel)
