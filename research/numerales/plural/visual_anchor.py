"""Match a source-paper still to a complete catalogue RGB clip, without a text model.

Requires the article PDF and the four local RGB clips. Entire clips searched;
the small registration mask excludes borders and the lower subtitle strip.
"""
import argparse, hashlib, json, subprocess
from pathlib import Path
import cv2
import numpy as np
cv2.setNumThreads(1)
IMG = {4:(13,0),5:(13,4),10:(16,0),16:(19,0)}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def gray_small(x,w):
    return cv2.resize(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),(w,round(x.shape[0]*w/x.shape[1])),interpolation=cv2.INTER_AREA)

def registration(gray,ref):
    sift=cv2.SIFT_create(nfeatures=3000)
    k1,d1=sift.detectAndCompute(ref,None)
    k2,d2=sift.detectAndCompute(gray,None)
    if d2 is None: return None
    pairs=[a for a,b in cv2.BFMatcher().knnMatch(d1,d2,k=2) if a.distance<.7*b.distance]
    if len(pairs)<5: return None
    u=np.float32([k1[p.queryIdx].pt for p in pairs]);v=np.float32([k2[p.trainIdx].pt for p in pairs])
    A,ok=cv2.estimateAffinePartial2D(u,v,method=cv2.RANSAC,ransacReprojThreshold=2)
    if A is None: return None
    return int(ok.sum()),A

def anchor(clip,fig):
    ref=gray_small(cv2.imread(str(fig)),360)
    cap=cv2.VideoCapture(str(clip));total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS)
    by=[]
    for idx in range(0,total,max(1,round(fps*.5))):
        cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,fr=cap.read()
        if not ok:continue
        reg=registration(gray_small(fr,640),ref)
        if reg:by.append(reg)
    if not by:return {'error':'registration'}
    n,A=max(by,key=lambda x:x[0]); h,w=ref.shape
    cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    scores=[]
    while True:
        ok,fr=cap.read()
        if not ok:break
        fr=gray_small(fr,640)
        proj=cv2.warpAffine(fr,A,(w,h),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
        y=slice(int(.06*h),int(.82*h));x=slice(int(.12*w),int(.88*w))
        # Absolute difference in the same paper crop; subtitles below the comparison rectangle.
        scores.append(float(np.abs(ref[y,x].astype(float)-proj[y,x]).mean()))
    cap.release()
    best=int(np.argmin(scores))
    return {'decoded_frames':len(scores),'fps':fps,'registration_inliers':n,'matched_frame':best,
            'match_mae_gray_0_255':scores[best],'median_clip_mae':float(np.median(scores))}

def main():
    parser=argparse.ArgumentParser()
    for k in ('pdf','diagnostic','media','out'):parser.add_argument(k,type=Path)
    a=parser.parse_args()
    result={}
    for s in json.loads(a.diagnostic.read_text())['samples']:
        k=s['example']; pg,n=IMG[k];pref=a.media/f'ref{pg}'
        subprocess.run(['pdfimages','-f',str(pg),'-l',str(pg),'-png',str(a.pdf),str(pref)],check=True)
        fig=Path(str(pref)+f'-{n:03d}.png')
        clip=a.media/('cn_'+s['clip'].rsplit('_',1)[-1]+'.mp4')
        record=anchor(clip,fig)
        if 'matched_frame' in record:
            f=record['matched_frame'];l,r=s['window_frames']
            record['frame_inside_cited_interval']=l<=f<r
            record['estimated_absolute_seconds']=s['source_seconds'][0]+(f-l)/record['fps']
        print(k,record,flush=True)
        result[str(k)]={'article_still_sha256':sha(fig),'catalog_rgb_sha256':sha(clip),**record}
    a.out.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
