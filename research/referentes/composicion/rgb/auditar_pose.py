"""Attribute extraction failure on the same two development clips; never changes predictions."""
from collections import Counter
import json
from pathlib import Path
import sys
import mediapipe as mp
import numpy as np
from recortes import observe,stream

def count(path):
    result=Counter()
    target=0.
    with mp.solutions.pose.Pose(model_complexity=1,min_detection_confidence=.5,min_tracking_confidence=.5) as pose:
        for ts,_,rgb in stream(path):
            if ts+1e-8<target:
                continue
            target=(int(np.floor((ts+1e-8)*10))+1)/10
            body=pose.process(rgb).pose_landmarks
            if not body:
                reason="sin_deteccion_corporal"
            else:
                lm=body.landmark
                if min(lm[j].visibility for j in (11,12))<.35:
                    reason="hombros_bajo_umbral"
                elif not any(min(lm[j].visibility for j in (w,w-2))>=.35 for w in (15,16)):
                    reason="muneca_codo_bajo_umbral"
                else:
                    valid=observe(lm,rgb.shape)
                    reason="elegible" if valid is not None else "geometria_inadmisible"
            result[reason]+=1
    return dict(result)

if __name__=="__main__":
    root,out=map(Path,sys.argv[1:])
    out.write_text(json.dumps({v:count(root/f"horas_{v}.gif") for v in [2,3]},indent=2)+"\n")
