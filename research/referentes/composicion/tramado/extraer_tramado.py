"""Unmodified GIF frames and one fixed median/Lanczos variant on the same timeline."""
import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageSequence

RECORDED={
    'horas_2':'d3c36b148176b2da841cee19facdeb69247a37e0f70d8f80eccf4957d3582bef',
    'horas_3':'b314565c9a932b8ab619a7e3dba18fc1b9e7e202a65c6309a6c4f0f9a345119a',
}
def extract(file,dest,filtered):
    source_sha=hashlib.sha256(file.read_bytes()).hexdigest()
    if source_sha!=RECORDED[file.stem]:raise ValueError('Unexpected GIF digest')
    t0=time.perf_counter();timestamps=[];coords=[];clock=0;last=-1e3;total=0
    with Image.open(file) as gif,mp.solutions.holistic.Holistic(static_image_mode=False,model_complexity=1,min_detection_confidence=.5,min_tracking_confidence=.5) as holistic:
        for frame in ImageSequence.Iterator(gif):
            at=clock/1000;dt=frame.info.get('duration',0)
            if dt<=0:raise ValueError('Invalid GIF frame duration')
            clock+=dt;total+=1
            if at+1e-8<last+1/12:continue
            last=at;rgb=np.asarray(frame.convert('RGB'));h,w=rgb.shape[:2]
            if filtered:
                rgb=cv2.resize(cv2.medianBlur(rgb,3),(480,round(h*480/w)),interpolation=cv2.INTER_LANCZOS4)
            observed=holistic.process(rgb)
            xy=np.full((2,21,3),np.nan,dtype=np.float32)
            for side,hand in enumerate([observed.left_hand_landmarks,observed.right_hand_landmarks]):
                if hand:xy[side]=[(joint.x,joint.y,joint.z) for joint in hand.landmark]
            timestamps.append(at);coords.append(xy)
    coords=np.stack(coords);timestamps=np.asarray(timestamps)
    presence=np.isfinite(coords).all(axis=(2,3));elapsed=time.perf_counter()-t0
    np.savez_compressed(dest,coords=coords,time=timestamps,hw=[h,w],duration=clock/1000,total_frames=total,fps=1000*total/clock,seconds=elapsed,sha256=source_sha)
    return dict(gif_sha256=source_sha,original_frames=total,sampled_frames=len(coords),duration_s=clock/1000,
                original_hw=[h,w],processed_hw=list(rgb.shape[:2]),with_either=int(presence.any(1).sum()),
                with_both=int(presence.all(1).sum()),left=int(presence[:,0].sum()),right=int(presence[:,1].sum()),
                coordinates_sha256=hashlib.sha256(coords.tobytes()).hexdigest(),times_sha256=hashlib.sha256(timestamps.tobytes()).hexdigest(),
                elapsed_s=elapsed,average_ms_per_sample=1000*elapsed/len(coords))

def main():
    p=argparse.ArgumentParser()
    for k in ('media','work','report'):p.add_argument(k,type=Path)
    a=p.parse_args();cv2.setNumThreads(1);out={}
    for mode in ('nativo','mediana_lanczos'):
        folder=a.work/mode;folder.mkdir(exist_ok=True,parents=True)
        out[mode]={name:extract(a.media/f'{name}.gif',folder/f'{name}.npz',mode!='nativo') for name in RECORDED}
    if any(out['nativo'][k]['times_sha256']!=out['mediana_lanczos'][k]['times_sha256'] for k in RECORDED):raise ValueError('Timelines differ')
    out['software']=dict(mediapipe=mp.__version__,opencv=cv2.__version__,numpy=np.__version__)
    out['peak_rss_KiB_linux']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    a.report.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
