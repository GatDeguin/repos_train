"""Directly test two held-out noun types on published stills. No material redistribution."""
import argparse,hashlib,itertools,json
from pathlib import Path
import cv2,fitz,mediapipe as mp,numpy as np
from prueba import landmarks
DICTS={
 'Q':{'persona':(4,12,13),'mes':(6,26,27),'nino':(4,10,11),'moneda':(6,28,29)},
 'B':{'libro':(1,12,19),'medico':(1,16,21),'nino':(1,11,17)}}
FIT=['Q/persona','Q/mes','B/libro','B/medico'];DEV=['Q/nino','Q/moneda','B/nino']
def read_all(q,b):
    bank={};receipts={}
    for src,path in [('Q',q),('B',b)]:
        with fitz.open(path) as doc:
            for lemma,(pg,sg,pl) in DICTS[src].items():
                key=src+'/'+lemma
                ms=[];rr=[]
                for oid in (sg,pl):
                    buf=doc.extract_image(oid)['image'];img=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
                    im=cv2.resize(img,(512,round(img.shape[0]*512/img.shape[1])))
                    with mp.solutions.holistic.Holistic(static_image_mode=True,model_complexity=1,min_detection_confidence=.5) as model:
                        ret=model.process(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
                    obs=landmarks(ret,im);ms.append(obs)
                    rr.append(dict(object=oid,page=pg,sha256=hashlib.sha256(buf).hexdigest(),admitted=obs is not None,coordinates_present=0 if obs is None else int(np.isfinite(obs).sum())))
                bank[key]=ms;receipts[key]=rr
    return bank,receipts
def classify(bank,mask,signs):
    scores={}
    for nominal in DEV:
        margins=[]
        for value in bank[nominal]:
            contrasts=[]
            for k,orient in zip(FIT,signs):
                sg,pl=bank[k]
                if any(x is None for x in (value,sg,pl)):continue
                if mask:
                    left,right,sample=[np.isfinite(s).astype(float) for s in (sg,pl,value)]
                    delta=(abs(left-sample)-abs(right-sample)).mean()
                else:
                    m=np.isfinite(value)&np.isfinite(sg)&np.isfinite(pl)
                    if m.sum()<7: continue
                    delta=(abs(value[m]-sg[m])-abs(value[m]-pl[m])).mean()
                contrasts.append(delta*orient)
            margins.append(float(np.mean(contrasts)) if contrasts else None)
        a,b=margins;both_obs=None not in margins
        scores[nominal]=dict(margins=margins,correct=int(a is not None and a< -1e-9)+int(b is not None and b>1e-9),reciprocal=bool(a < -1e-9 and b>1e-9) if both_obs else None,ranked=bool(b-a>1e-9) if both_obs else None,abstentions=sum(v is None or abs(v)<1e-9 for v in margins))
    return dict(by=scores,correct=sum(v['correct'] for v in scores.values()),ranked=sum(bool(v['ranked']) for v in scores.values()),reciprocal=sum(bool(v['reciprocal']) for v in scores.values()),abstentions=sum(v['abstentions'] for v in scores.values()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for x in ('moretti','boria','result'):p.add_argument(x,type=Path)
    a=p.parse_args();b,r=read_all(a.moretti,a.boria);out={'receipts':r}
    for mask,method in [(False,'postura'),(True,'solo_visibilidad')]:
        reference=classify(b,mask,[1]*4)
        distr=[classify(b,mask,sg) for sg in itertools.product((-1,1),repeat=4)]
        out[method]=dict(**reference,orientations_at_least_correct=sum(d['correct']>=reference['correct'] for d in distr),orientations_at_least_ranked=sum(d['ranked']>=reference['ranked'] for d in distr),label_orientations=len(distr))
    a.result.write_text(json.dumps(out,indent=2)+'\n');print([(k,v['correct'],v['ranked']) for k,v in out.items() if k!='receipts'])
