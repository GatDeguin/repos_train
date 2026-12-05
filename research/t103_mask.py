"""T103 paired visual text ablation on T101 development pilot only.
No images, text, landmarks or ASR are exported. Aggregate counts only.
"""
import csv, hashlib, io, json, math, os, statistics, subprocess, tempfile, time
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import mediapipe as mp
from t102_apn import VIDEO, fetch
import t102_vision as v

v.VISUAL_HZ = 1
NAMES = ("original", "lower32", "ocr_boxes")
W,H=1280,720
def ocr(frame, psm):
    y=round(H*.68)
    grey=cv2.cvtColor(frame[y:],cv2.COLOR_RGB2GRAY)
    h,w=grey.shape
    inp=f"P5\n{w} {h}\n255\n".encode()+grey.tobytes()
    p=subprocess.run(["tesseract","stdin","stdout","-l","spa","--psm",str(psm),"tsv"],input=inp,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,check=True,timeout=30,env={**os.environ,"OMP_THREAD_LIMIT":"1"})
    boxes=[]
    for r in csv.DictReader(io.StringIO(p.stdout.decode(errors="replace")),delimiter="\t",quoting=csv.QUOTE_NONE):
        if r.get("level")=="5" and float(r["conf"])>=60 and any(c.isalnum() for c in r.get("text","")):
            x,yy,w,h=(int(r[k]) for k in ("left","top","width","height"))
            boxes.append((max(0,x-3),max(y,y+yy-3),min(W,x+w+3),min(H,y+yy+h+3)))
    return boxes

def pts(l):
    return None if l is None else np.array([[p.x*W,p.y*H] for p in l.landmark],dtype=np.float64)

def quant(a):
    return {"n":len(a),"p50":float(np.percentile(a,50)) if a else None,"p95":float(np.percentile(a,95)) if a else None}

def main():
    with tempfile.TemporaryDirectory(dir=os.environ.get("RUNNER_TEMP")) as td:
        video=Path(td)/"pilot.mp4"
        fingerprint=fetch(VIDEO[0],video,*VIDEO[1:])
        print("T103INPUT "+json.dumps(fingerprint),flush=True)
        totals={n:Counter() for n in NAMES}
        times={n:[] for n in NAMES}
        errors={n:[] for n in NAMES[1:]}
        maskfractions={n:[] for n in NAMES}
        losses={n:Counter() for n in NAMES[1:]}
        nframes=0
        with mp.solutions.holistic.Holistic(static_image_mode=True,model_complexity=1,smooth_landmarks=False,min_detection_confidence=.5,min_tracking_confidence=.5) as model, v.rgb_pipe(video,W,H) as pipe:
            while True:
                b=pipe.read(W*H*3)
                if not b:break
                if len(b)!=W*H*3:raise RuntimeError("incomplete frame")
                raw=np.frombuffer(b,dtype=np.uint8).reshape(H,W,3)
                lower=raw.copy();lower[round(H*.68):]=127
                masked=raw.copy()
                boxes=ocr(raw,11)
                pixmask=np.zeros((H,W),dtype=bool)
                for x,y,x2,y2 in boxes:
                    masked[y:y2,x:x2]=127
                    pixmask[y:y2,x:x2]=True
                maskfractions["original"].append(0.)
                maskfractions["lower32"].append((H-round(H*.68))/H)
                maskfractions["ocr_boxes"].append(float(pixmask.mean()))
                base=None
                for name,img in zip(NAMES,(raw,lower,masked)):
                    t=time.perf_counter()
                    result=model.process(img)
                    times[name].append(1000*(time.perf_counter()-t))
                    p=pts(result.pose_landmarks);f=pts(result.face_landmarks)
                    lh=pts(result.left_hand_landmarks);rh=pts(result.right_hand_landmarks)
                    words=len(ocr(img,6))
                    totals[name].update({"samples":1,"pose":p is not None,"face":f is not None,"left":lh is not None,"right":rh is not None,"any_hand":lh is not None or rh is not None,"both_hands":lh is not None and rh is not None,"ocr_positive":words>0,"ocr_words":words})
                    if name=="original":base=(p,lh,rh)
                    else:
                        bp,bl,br=base
                        scale=np.linalg.norm(bp[11]-bp[12]) if bp is not None else 0.
                        for slot,bh,h in (("left",bl,lh),("right",br,rh)):
                            if bh is not None and h is None:losses[name][slot+"_lost"]+=1
                            if bh is None and h is not None:losses[name][slot+"_gained"]+=1
                            if bh is not None and h is not None and scale>1e-6:
                                errors[name].append(float(np.linalg.norm(bh-h,axis=-1).mean()/scale))
                nframes+=1
        assert nframes>0 and all(t["samples"]==nframes for t in totals.values())
        output={"frames":nframes,"conditions":{n:dict(totals[n])|{"inference_ms":quant(times[n]),"masked_frame_fraction":quant(maskfractions[n])} for n in NAMES},"paired_hand_displacement_shoulder_width":{n:quant(errors[n]) for n in errors},"paired_hand_presence_changes":{n:dict(losses[n]) for n in losses},"config":{"hz":1,"static_image_mode":True,"width":W,"height":H,"mask_psm":11,"evaluation_psm":6,"ocr_confidence":60,"margin_px":3,"mediapipe":mp.__version__,"numpy":np.__version__,"cv2":cv2.__version__},"limits":"Same single development guide. Text detection proxy not linguistic annotation. Shared model static per image, no tracking. Joint displacement not ground truth. No translation evaluation."}
        print("T103RESULT "+json.dumps(output,sort_keys=True),flush=True)
if __name__=="__main__":main()
