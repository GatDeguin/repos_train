"""Re-extract the same RGB frames twice from opposite halves, holding T116 fixed."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

def extract(path,side,a,b):
    cap=cv2.VideoCapture(str(path)); fps=cap.get(cv2.CAP_PROP_FPS)
    assert cap.set(cv2.CAP_PROP_POS_FRAMES,a)
    X=[];M=[]
    getters=(('pose_landmarks',(0,11,12,13,14,15,16)),('left_hand_landmarks',range(21)),
             ('right_hand_landmarks',range(21)),('face_landmarks',(1,33,263,61,291,13,14,152)))
    with mp.solutions.holistic.Holistic(model_complexity=1,smooth_landmarks=True) as detector:
        for i in range(a,b):
            ok,frame=cap.read()
            if not ok: raise ValueError('Falta un fotograma')
            h,w=frame.shape[:2]
            roi=frame[:,:w//2] if side=='izquierda' else frame[:,w//2:]
            rh,rw=roi.shape[:2]
            low=cv2.resize(roi,(400,round(400*rh/rw)),interpolation=cv2.INTER_AREA)
            out=detector.process(cv2.cvtColor(low,cv2.COLOR_BGR2RGB))
            xy=np.zeros((57,2),np.float32); conf=np.zeros(57,np.float32)
            at=0
            for key,idx in getters:
                block=getattr(out,key)
                for j in idx:
                    if block is not None:
                        l=block.landmark[j]
                        xy[at]=[l.x*rw,l.y*rh]; conf[at]=l.visibility if key=='pose_landmarks' else 1.
                    at+=1
            m=(conf>.2)&np.isfinite(xy).all(-1)
            center=(xy[1]+xy[2])/2
            scale=np.linalg.norm(xy[1]-xy[2])
            m &= m[1]&m[2]&(scale>1e-5)
            xy=np.where(m[:,None],np.clip((xy-center)/max(scale,1e-5),-8,8),0)
            X.append(xy);M.append(m)
    cap.release()
    return np.array(X),np.array(M),None,0,None,fps

def main():
    p=argparse.ArgumentParser()
    for k in ['project','weights','diagnostic','anchor','rgb','out']:p.add_argument(k,type=Path)
    a=p.parse_args();sys.path[:0]=[str(a.project/'tools'),str(a.project/'research')]
    import t116_causal_relational as t
    cv2.setNumThreads(1)
    report=json.loads(a.diagnostic.read_text())
    diag=next(s for s in report['samples'] if s['example']==4)
    source=json.loads(a.anchor.read_text())['4']['catalog_rgb_sha256']
    assert hashlib.sha256(a.rgb.read_bytes()).hexdigest()==source
    with np.load(a.weights,allow_pickle=False) as cp:
        vocab=[tuple(v) for v in json.loads(cp['vocab_json'].item())]
        sp=(cp['scale'],cp['projection']);P,C,B=cp['P'],cp['C'],cp['B']
    q=next(r for r in json.loads((Path(__file__).parent/'cn_rows.json').read_text()) if r['example']==4)
    target=t.prev.targets([{'text':q['pl']},{'text':q['sg']}],vocab)
    diff=target[0]-target[1]
    result={'example':4,'rgb_sha256':source,'reference':'The right person signs at the visually registered paper still. The catalogue pose follows the left person at that frame.','frames':diag['window_frames'],
            'extractor':f'MediaPipe Holistic {mp.__version__}, model_complexity 1; 400px wide; shoulder units; confidence > .2',
            't116_weights_sha256':report['input_checksums']['weights'],'catalog_original_margin':diag['controls']['original'],'roi':{}}
    for side in ('izquierda','derecha'):
        st=time.monotonic()
        q=extract(a.rgb,side,*diag['window_frames'])
        info={'frames':len(q[0]),'any_hand':int(q[1][:,7:49].any(1).sum()),'both_hands':int((q[1][:,7:28].any(1)&q[1][:,28:49].any(1)).sum()),'shoulders':int((q[1][:,1]&q[1][:,2]).sum()),'margins':{}}
        for mode in ('original','static','shuffle','reverse','blank','mask_only'):
            x,m,hz=t.n.transformed(q,mode,diag['clip'])
            z=t.n.encode_local(t.n.local(x,m,hz),sp)
            o=t.n.forward(*t.n.pad([z]),P,C)[0][0]+B
            info['margins'][mode]=float(o@diff)
        info['seconds']=time.monotonic()-st
        result['roi'][side]=info;print(side,info,flush=True)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__': main()
