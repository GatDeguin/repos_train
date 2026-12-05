"""Inspect acquisition independence using exact and transformed visual signatures, without classifier outputs."""
import argparse, hashlib, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from PIL import Image,ImageDraw
parser=argparse.ArgumentParser()
parser.add_argument('src',type=Path);parser.add_argument('out',type=Path)
parser.add_argument('--partial',action='store_true')
parser.add_argument('--private-montage',action='store_true',help='Generate visual review sheets only in the chosen private output directory')
args=parser.parse_args()
cv2.setNumThreads(1)
pairs=[];out=args.out;out.mkdir(exist_ok=True,parents=True)
for split, expected in [('alignment',20),('development',16)]:
    aa={p.stem:p for p in (args.src/split/'A').glob('*.avi')};bb={p.stem:p for p in (args.src/split/'B').glob('*.mp4')};pairs.extend([(split,k,aa[k],bb[k]) for k in sorted(aa.keys()&bb.keys())])
    if not args.partial and (len(aa)!=expected or set(aa)!=set(bb)): raise ValueError((split,len(aa),len(bb)))
def describe(p):
    cap=cv2.VideoCapture(str(p));fps=cap.get(cv2.CAP_PROP_FPS);n=0;frames=[]
    while cap.grab():
        if n%4==0:
            ok,fr=cap.retrieve()
            if not ok:raise ValueError(p)
            frames.append(cv2.resize(fr,(96,72),interpolation=cv2.INTER_AREA))
        n+=1
    cap.release()
    if not frames:raise ValueError(p)
    gray=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames]
    # Perceptual luminance DCT, tested with original and horizontal mirror.
    # Exclude zero-frequency coefficient to avoid brightness-only matches.
    def phashes(xs):
        vals=np.array([cv2.dct(cv2.resize(x,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8].flatten()[1:] for x in xs]);return vals>np.median(vals,axis=1,keepdims=True)
    return dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),n=n,fps=fps,duration=n/fps,frames=frames,hashes=[phashes(gray),phashes([f[:,::-1] for f in gray])])
def compare(a,b):
    # symmetric nearest-in-time search, allowing leads/trails and speed difference. Distances in [0,63].
    def one(h1,h2):
        d=np.sum(h1[:,None,:]!=h2[None,:,:],axis=-1)
        return float(max(np.median(d.min(0)),np.median(d.min(1))))
    return min(one(a['hashes'][0],h) for h in b['hashes'])
files=[f for _,_,a,b in pairs for f in (a,b)]
with ThreadPoolExecutor(max_workers=3) as pool: features=dict(zip(files,pool.map(describe,files)))
comparisons=[]
for split,i,a,b in pairs:
    x,y=features[a],features[b]
    comparisons.append(dict(split=split,id=i,exact=x['sha256']==y['sha256'],digest_a=x['sha256'],digest_b=y['sha256'],seconds_a=x['duration'],seconds_b=y['duration'],frame_count_a=x['n'],frame_count_b=y['n'],phash_median_nearest=compare(x,y)))
# Local private montage for manual review. Abbreviated web releases of the same take can differ by encoding, overlay and cropping.
for part in range(0,len(pairs) if args.private_montage else 0,10):
    selection=pairs[part:part+10]
    sheet=Image.new('RGB',(750,95*len(selection)),(238,238,238));draw=ImageDraw.Draw(sheet)
    for row,(split,i,a,b) in enumerate(selection):
        draw.text((5,row*95+8),split+'\n'+i,fill='black')
        for j,p in enumerate((a,b)):
            fs=features[p]['frames']
            for k,q in enumerate((.25,.5,.75)):
                frame=fs[round(q*(len(fs)-1))]
                img=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).resize((102,78))
                sheet.paste(img,(95+j*323+k*104,row*95))
    sheet.save(out/f'private_sheet_{part//10:02}.jpg',quality=90)
report=dict(procedure='All decoded frames counted. Every fourth frame, 63-bit DCT pHash. Median nearest opposite-frame Hamming in each direction, larger of the two medians, minimum across horizontal flip. Manual composition reviewed at 25/50/75% thereafter; no person identity inferred.',pairs=comparisons)
(out/'metrics.json').write_text(json.dumps(report,indent=2))
print(len(pairs),[(r['id'],r['phash_median_nearest']) for r in comparisons])
