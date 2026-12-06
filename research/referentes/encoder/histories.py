"""Prepare only previously open diagnostic recordings; write local arrangement and digest inventory."""
import argparse,hashlib,json,subprocess
from pathlib import Path
names='uno dos tres cuatro cinco seis siete ocho nueve diez'.split()
def ffmpeg(src,dst,filters):
    if dst.exists():return
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-i',str(src),'-vf',filters,'-an','-threads','1','-c:v','libx264','-crf','16','-y',str(dst)]
    subprocess.run(cmd,check=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser()
for k in ('suenaletras','handup','lsat','anchors','out'):p.add_argument(k,type=Path)
a=p.parse_args()
manifest=[]; temporals=[]
for i,name in enumerate(names,1):
    key=f'num_{i:02}';left=a.suenaletras/(name+'.avi');left=left if left.is_file() else a.suenaletras/f'{i:02}.avi';right=a.handup/f'{i:02}.mp4';loc=a.out/'numerales'; A=loc/'A'/(key+'.avi'); B=loc/'B'/(key+'.mp4');A.parent.mkdir(parents=True,exist_ok=True);B.parent.mkdir(parents=True,exist_ok=True)
    if not A.exists():A.symlink_to(left.resolve())
    ffmpeg(right,B,'crop=trunc(iw*0.46/2)*2:ih:trunc(iw*0.16/2)*2:0')
    manifest.append(dict(id=key,label=name,split='numerales',presentation='single_view_frontal',A_sha256=sha(A),B_sha256=sha(B),original_B_sha256=sha(right)))
anchors=json.loads(a.anchors.read_text())
for example,suffix,region in [(4,3,'right'),(5,5,'left'),(10,125,'center'),(16,159,'right')]:
    anchor=anchors[str(example)];src=a.lsat/f'cn_{suffix}.mp4'
    assert sha(src)==anchor['catalog_rgb_sha256']
    # Same normalized half-frame size for every example, centred on independently verified source still.
    crop={'left':'0','right':'iw/2','center':'iw/4'}[region]
    mid=anchor['matched_frame'];start,end=max(0,mid-19),min(anchor['decoded_frames']-1,mid+19)
    key=f'example_{example:02}';dst=a.out/'anchors'/'B'/(key+'.mp4');dst.parent.mkdir(parents=True,exist_ok=True)
    ffmpeg(src,dst,f'trim=start_frame={start}:end_frame={end+1},setpts=PTS-STARTPTS,crop=trunc(iw/4)*2:ih:{crop}:0')
    temporals.append(dict(id=key,example=example,region=region,window_inclusive=[start,end],source_sha256=sha(src),derived_sha256=sha(dst)))
(a.out/'numerales.json').write_text(json.dumps(manifest,indent=2)+'\n')
(a.out/'anchors.json').write_text(json.dumps(temporals,indent=2)+'\n')
