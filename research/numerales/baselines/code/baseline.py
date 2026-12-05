"""Run two frozen T52 decoders on ten isolated, frontal-view clips. Only hashes are printed."""
import argparse,hashlib,json,os,resource,sys,time
from pathlib import Path
import cv2,mediapipe as mp,numpy as np
from visual import FACE,features,change
from net_numpy import NumpyNet
from tokenizer import Tokenizer
from obra_pose import observed
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def detect(p):
 cap=cv2.VideoCapture(str(p))
 assert cap.isOpened()
 n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
 ids=np.rint(np.linspace(0,n-1,48)).astype(int)
 frames=[];masks=[]
 with mp.solutions.holistic.Holistic(model_complexity=1,smooth_landmarks=True) as det:
  index=-1
  for target in ids:
   while index<target:
    assert cap.grab()
    index+=1
   ok,img=cap.retrieve();assert ok
   h,w=img.shape[:2];im=img[:,round(.16*w):round(.62*w)]
   hh,ww=im.shape[:2]
   ret=det.process(cv2.cvtColor(cv2.resize(im,(400,round(hh*400/ww)),interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB))
   comp=(observed(ret.pose_landmarks,range(33),ww,hh,True),observed(ret.left_hand_landmarks,range(21),ww,hh),observed(ret.right_hand_landmarks,range(21),ww,hh),observed(ret.face_landmarks,FACE,ww,hh))
   x=np.concatenate([a for a,b in comp]);m=np.concatenate([b for a,b in comp]);width=np.linalg.norm(x[11]-x[12])
   if m[11] and m[12] and width>1e-5:x=np.where(m[:,None],np.clip((x-(x[11]+x[12])/2)/width,-8,8),0).astype(np.float32)
   else:m[:]=False;x[:]=0
   frames.append(x);masks.append(m)
 cap.release()
 return np.stack(frames),np.stack(masks),ids/fps,n/fps

def run(a):
 os.umask(0o077);cv2.setNumThreads(1);begin=time.perf_counter();data={};dur=[];qc={}
 for row in json.loads((a.data/'manifest.json').read_text()):
  i=row[0];v=a.data/f'{i:02d}.mp4';p=a.out/f'{i:02d}.pose.npz';assert digest(v)==row[4]
  start=time.monotonic()
  if not p.exists():
   xy,mask,t,d=detect(v);np.savez_compressed(p,xy=xy,mask=mask,t=t,duration=d)
  else:
   with np.load(p,allow_pickle=False) as z:xy,mask,t,d=z['xy'],z['mask'],z['t'],float(z['duration'])
  qc[str(i)]={'hand_ticks':int(mask[:,33:75].any(axis=1).sum()),'face_ticks':int(mask[:,75:].any(axis=1).sum()),'pose_ticks':int(mask[:,11:13].all(axis=1).sum()),'samples':48,'source_sha256':row[4],'pose_npz_sha256':digest(p),'seconds':time.monotonic()-start}
  data[i]=(xy,mask,t,d)
  print('pose ready',i,flush=True)
 sp=Tokenizer((a.weights/'text.model').read_bytes()); desc=json.loads((a.weights/'frozen.json').read_text()); result={};weights={}
 for model in ['511203_ce_raw','511204_ce_raw']:
  w=a.weights/f'{model}.safetensors'; assert digest(w)==desc['models'][model]['sha256'];weights[model]=digest(w)
  net=NumpyNet.from_bytes(w.read_bytes());runs={}
  for cname in ('original','blank','zero','static','shuffle','reverse','wrong_source'):
   preds=[]
   for i,q in data.items():
    start=time.perf_counter();ref=data[i%len(data)+1]
    tokens,eos=net.greedy(net.encode(features(change(q,cname,'HandUp-'+str(i),ref))),limit=123)
    words=sp.decode(tokens);preds.append({'id':i,'prediction':words,'eos':bool(eos),'decoder_ms':1000*(time.perf_counter()-start)})
   runs[cname]=preds
  result[model]=runs
 (a.out/'predictions.private.json').write_text(json.dumps(result,ensure_ascii=False))
 manifest={'model_weights_sha256':weights,'vocabulary_sha256':digest(a.weights/'text.model'),'source_manifest_sha256':digest(a.data/'manifest.json'),'predictions_sha256':digest(a.out/'predictions.private.json'),'roi_xyxy_fraction':[.16,0,.62,1],'mediapipe':mp.__version__,'opencv':cv2.__version__,'steps':48,'qc':qc,'wall_seconds':time.perf_counter()-begin,'maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'id_parent_hashing':'seed=sha256(HandUp- + decimal ID) then legacy change()','feature_protocol':'frozen visual.features vT83, compatibility reproduction','pitch':'legacy t52 model input; not direct stable V6.2 classifier'}
 (a.out/'manifest_baseline.json').write_text(json.dumps(manifest,indent=2))
 print('sealed',manifest['predictions_sha256'],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 for key in ['data','weights','out']:ap.add_argument('--'+key,type=Path,required=True)
 a=ap.parse_args();a.out.mkdir(exist_ok=True);run(a)
