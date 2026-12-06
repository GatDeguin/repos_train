"""Extracts only the two front-view month clips using the frozen project extractor."""
import argparse,json,time
from pathlib import Path
import numpy as np
from lex_h543_extract import detect
p=argparse.ArgumentParser();p.add_argument('source',type=Path);a=p.parse_args()
for key in ['mes','meses']:
    path=a.source/(key+'.mp4');start=time.perf_counter();xy,mask,t,duration=detect(path)
    np.savez_compressed(a.source/(key+'.pose.npz'),xy=xy,mask=mask,t=t,duration=duration)
    print(key,round(time.perf_counter()-start,3))
