"""Pose-only transfer from publisher-selected photographs to videos of an isolated noun."""
import argparse,hashlib,json,time,resource
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
ROOT=Path(__file__).parent
BONES=[(11,13),(13,15),(12,14),(14,16),(15,16),(0,15),(0,16)]
PICK=[0,4,8,12,16,20]
PAIRS=[(0,4),(0,8),(0,12),(0,16),(0,20),(4,8),(8,12),(12,16),(16,20)]
WORDS=['persona','libro','medico','mes']
def landmarks(out,im):
    if not out.pose_landmarks:return None
    h,w=im.shape[:2];scale=np.array([w,h],dtype=float)
    po=np.array([[a.x,a.y] for a in out.pose_landmarks.landmark])*scale
    if min(out.pose_landmarks.landmark[i].visibility for i in (11,12)) < .5:return None
    anchor=(po[11]+po[12])/2;unit=np.linalg.norm(po[11]-po[12])
    if unit<=1: return None
    po=(po-anchor)/unit
    feats=[]
    for left,right in BONES:feats.append(np.linalg.norm(po[left]-po[right]))
    hands=[out.left_hand_landmarks,out.right_hand_landmarks]
    if not any(hands):return None
    for hand in hands:
        if not hand:feats.extend([np.nan]*len(PAIRS));continue
        ps=np.array([[p.x,p.y] for p in hand.landmark])*scale
        radius=np.linalg.norm(ps[0]-ps[9])
        if radius<1:feats.extend([np.nan]*len(PAIRS));continue
        feats.extend([np.linalg.norm(ps[i]-ps[j])/radius for i,j in PAIRS])
    return np.array(feats).astype(float)
def process(private):
    values={};receipts={};beg=time.perf_counter()
    for path in sorted(private.iterdir()):
        if path.stem not in {'mes','meses'}|{w+'_'+g for w in WORDS for g in ['sg','pl']}:continue
        if path.suffix.lower() not in ('.jpeg','.png','.mp4'):continue
        isvid=path.suffix=='.mp4';obs=[];count=0
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        with mp.solutions.holistic.Holistic(static_image_mode=True,model_complexity=1,min_detection_confidence=.5) as model:
            if isvid:
                cap=cv2.VideoCapture(str(path));total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
                take=set(np.unique(np.rint(np.linspace(0,total-1,min(48,total))).astype(int)))
                while True:
                    ok,img=cap.read()
                    if not ok:break
                    if count in take:
                        img=cv2.resize(img,(512,round(img.shape[0]*512/img.shape[1]))); ret=model.process(cv2.cvtColor(img,cv2.COLOR_BGR2RGB));obs.append(landmarks(ret,img))
                    count+=1
                cap.release()
            else:
                img=cv2.imread(str(path)); img=cv2.resize(img,(512,round(img.shape[0]*512/img.shape[1])));ret=model.process(cv2.cvtColor(img,cv2.COLOR_BGR2RGB));obs=[landmarks(ret,img)];count=1;fps=None
        values[path.stem]=obs;receipts[path.stem]=dict(observations=len(obs),with_hand=sum(q is not None for q in obs),source_sha256=sha,decoded_frames=count,rate=fps)
    return values,receipts,time.perf_counter()-beg
def distance(a,b):
    m=np.isfinite(a)&np.isfinite(b)
    if not m.any():return np.nan
    return float(np.mean(np.abs(a[m]-b[m])))
def evaluate(v,refs,mode):
    margins=[]
    for name in ['mes','meses']:
        obs=list(v[name])
        if mode=='blank' or mode=='mask_only':obs=[None]*len(obs)
        if mode=='static':obs=[obs[len(obs)//2]]*len(obs)
        if mode=='shuffle':obs=[obs[i] for i in np.random.default_rng(20261205).permutation(len(obs))]
        if mode=='reverse':obs=obs[::-1]
        q=[]
        for a in obs:
            if a is None:continue
            z=[]
            for lemma in refs:
                sg=v[lemma+'_sg'][0];pl=v[lemma+'_pl'][0]
                if sg is None or pl is None:continue
                common=np.isfinite(sg)&np.isfinite(pl)&np.isfinite(a)
                if common.sum()<7:continue
                z.append(float(np.mean(np.abs(a[common]-sg[common])-np.abs(a[common]-pl[common]))))
            if z:q.append(float(np.mean(z)))
        margins.append(float(np.median(q)) if q else None)
    return dict(margins=margins,correct=(int(margins[0]<0) if margins[0] is not None else 0)+(int(margins[1]>0) if margins[1] is not None else 0),abstain=margins.count(None),plural_above_singular=bool(margins[1]>margins[0]) if None not in margins else None)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('private',type=Path);p.add_argument('result',type=Path);args=p.parse_args()
    v,r,t=process(args.private)
    results={k:{m:evaluate(v,refs,m) for m in ['real','static','reverse','shuffle','blank','mask_only']} for k,refs in [('otros_tres_sustantivos',['persona','libro','medico']),('plantilla_mismo_sustantivo',['mes'])]}
    out=dict(receipts=r,results=results,seconds=t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_notes='Ambos videos muestran un solo plano frontal en la miniatura de composición. Fotografías del emisor real con flechas superpuestas; los descriptores se obtienen con Holistic y no leen píxeles directamente.')
    args.result.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');print(json.dumps({k:s['real'] for k,s in results.items()}))
