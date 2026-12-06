"""Apply frozen DINOv2-small to selected RGB crops. Private intermediate arrays."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModel

WEIGHTS = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"


def encode(model,images):
    if len(images)==0:
        return np.empty((0,768),np.float32)
    x=torch.from_numpy(images.copy()).permute(0,3,1,2).float()/255.
    mean=torch.tensor([.485,.456,.406])[None,:,None,None]
    std=torch.tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode():
        tokens=model(pixel_values=(x-mean)/std).last_hidden_state
        cls=F.normalize(tokens[:,0],dim=1)
        patch=tokens[:,1:].reshape(len(x),10,10,384)[:,3:7,3:7].mean((1,2))
        return F.normalize(torch.cat([cls,F.normalize(patch,dim=1)],1),dim=1).numpy()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("role",choices=["dictionary","hours"])
    p.add_argument("model",type=Path)
    p.add_argument("private",type=Path)
    a=p.parse_args()
    assert sha256((a.model/"model.safetensors").read_bytes()).hexdigest()==WEIGHTS
    torch.set_num_threads(2)
    model=AutoModel.from_pretrained(a.model,local_files_only=True).eval()
    t=time.perf_counter()
    ids=json.loads((a.private/(a.role+".json")).read_text())["clips"]
    clips={}
    for ident in ids:
        tic=time.perf_counter()
        with np.load(a.private/(ident+".npz"),allow_pickle=False) as raw:
            real,shift=raw["real"],raw["shifted"]
        erased=real.copy()
        if len(real):
            erased[:,24:115,24:115,:]=real.mean((1,2),keepdims=True).round().astype(np.uint8)
        out={}
        for name,ims in [("real",real),("erased",erased),("shifted",shift)]:
            # Pixel gate tests spatial RGB variation, not temporal motion.
            # Empty, blank and mask-only inputs are evaluated by this same gate.
            out[name]=apply(model,ims)
        out['blank']=apply(model,np.full_like(real,255))
        out['mask']=apply(model,np.full_like(real,127))
        np.savez_compressed(a.private/(ident+".feat.npz"),**out)
        clips[ident]=round(time.perf_counter()-tic,5)
    perf=dict(seconds_by_clip=clips,total_s=round(time.perf_counter()-t,4),
              parameters=sum(x.numel() for x in model.parameters()),
              torch=torch.__version__,transformers=transformers.__version__,threads=2,
              peak_process_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,2))
    (a.private/(a.role+"_encode.json")).write_text(json.dumps(perf,indent=2)+"\n")


def apply(model,images):
    if len(images)==0 or not (images.max((1,2))!=images.min((1,2))).any():
        return np.empty((0,768),np.float32)
    return encode(model,images)


if __name__=="__main__":
    main()
