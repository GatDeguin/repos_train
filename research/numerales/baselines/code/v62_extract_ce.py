"""Run the shipped V6.2 camera.video file path, recording the shipped extractor's output."""
from argparse import ArgumentParser
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
def main(a):
 sys.path.insert(0,str(a.base.resolve()))
 import cv2,mediapipe,camera
 cv2.setNumThreads(1); rows=[]
 expected={r['id']:r['digest_a'] for r in json.loads(a.audit.read_text())['pairs'] if r['split']=='development'}
 def capture(model,frames):
  if len(frames)<12:return {'abstain_reason':'fewer_than_12_frames'}
  xy,m=camera.extract(frames)
  return xy,m
 camera.predict_frames=capture
 for row in json.loads(a.manifest.read_text()):
  if row['split']!='development' or row['id'] in ('sign_166','sign_464'):continue
  v=a.videos/(row['id']+'.avi');source=v.read_bytes()
  assert hashlib.sha256(source).hexdigest()==expected[row['id']]
  t=time.perf_counter();out=camera.video(None,v)
  if isinstance(out,dict):rows.append(dict(id=row['id'],**out));continue
  x,m=out; np.savez_compressed(a.out/(row['id']+'.npz'),xy=x,mask=m)
  rows.append(dict(id=row['id'],label=row['label'],sha256=hashlib.sha256(source).hexdigest(),source_frames_resampled=len(x),hand_ticks=int(m[:,33:].any(axis=1).sum()),wall_seconds=time.perf_counter()-t))
 (a.out/'extraction.json').write_text(json.dumps(dict(mediapipe=mediapipe.__version__,opencv=cv2.__version__,numpy=np.__version__,rows=rows),indent=2))
if __name__=='__main__':
 ap=ArgumentParser()
 for k in ('base','manifest','videos','out','audit'):ap.add_argument(k,type=Path)
 a=ap.parse_args();a.out.mkdir(exist_ok=True);main(a)
