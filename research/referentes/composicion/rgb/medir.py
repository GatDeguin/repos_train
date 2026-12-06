"""Fit per-class labeled templates and evaluate cross-collection and two development recordings."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np

CONTROLS=("real","erased","shifted","static","shuffle","reverse","blank","mask","donor","duration")
VALUES=list(range(1,11))


def signal(a,b):
    cos=a@b.T
    ia=np.linspace(0,len(a)-1,8).round().astype(int)
    ib=np.linspace(0,len(b)-1,8).round().astype(int)
    phased=float(cos[ia,ib].mean())
    local=float((cos.max(0).mean()+cos.max(1).mean())/2)
    return (phased+local)/2


def idvalue(ident):
    return int(ident.split("_")[1])


def fit(ids,features,receipts):
    classes={n:[features[k]["real"] for k in ids if idvalue(k)==n and len(features[k]["real"])] for n in VALUES}
    clock={k:np.array([np.log(receipts[k]["seconds"]),receipts[k]["eligible"]/receipts[k]["sampled"]]) for k in ids}
    sigma=np.maximum(np.std(list(clock.values()),axis=0),1e-6)
    return classes,clock,sigma


def single(ident,testids,mode,model,features,receipts):
    classes,clock,sigma=model
    key=ident
    if mode=="donor":
        key=testids[(testids.index(ident)+1)%len(testids)]
    if mode=="duration":
        r=receipts[key]
        point=np.array([np.log(r["seconds"]),r["eligible"]/r["sampled"]])
        scores={v:-np.mean([np.linalg.norm((point-x)/sigma) for k,x in clock.items() if idvalue(k)==v]) for v in VALUES}
    else:
        use=mode if mode in ("erased","shifted","blank","mask") else "real"
        x=features[key][use]
        if len(x)==0:
            return {"id":ident,"donor":key if mode=="donor" else None,"truth":idvalue(ident),"ranking":[],"scores":{}}
        if mode=="static":
            x=np.repeat(x[len(x)//2:len(x)//2+1],len(x),axis=0)
        elif mode=="reverse":
            x=x[::-1]
        elif mode=="shuffle":
            x=x[np.random.default_rng(99).permutation(len(x))]
        scores={v:np.mean([signal(x,t) for t in ts]) for v,ts in classes.items() if ts}
    order=sorted(scores,key=lambda v:(-scores[v],v))
    return {"id":ident,"donor":key if mode=="donor" else None,"truth":idvalue(ident),"ranking":order,
            "scores":{k:round(float(scores[k]),6) for k in order}}


def metrics(rows,allowed):
    ss=[(r["truth"],[n for n in r["ranking"] if n in allowed]) for r in rows if r["truth"] in allowed]
    n=len(ss)
    if not n:
        return None
    hits={k:sum(y in rr[:k] for y,rr in ss) for k in [1,3,5]}
    coverage=sum(bool(r) for _,r in ss)
    per={}
    for v in sorted({y for y,_ in ss}):
        co=Counter((y==v,rr[:1]==[v]) for y,rr in ss)
        tp=co[(True,True)]; fp=co[(False,True)]; fn=co[(True,False)]
        per[v]=dict(n=tp+fn,correct=tp,false_positive=fp,f1=2*tp/(2*tp+fn+fp))
    return dict(n=n,top1=hits[1],top3=hits[3] if len(allowed)>=3 else None,
                top5=hits[5] if len(allowed)>=5 else None,
                macro_f1_present=round(float(np.mean([v["f1"] for v in per.values()])),5),
                emitted=coverage,abstained=n-coverage,coverage=coverage/n,
                conditional_precision=hits[1]/coverage if coverage else None,by_truth=per)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("priv",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    receipts={}
    perf={}
    for role in ["dictionary","hours"]:
        r=json.loads((args.priv/(role+".json")).read_text())
        receipts.update(r["clips"])
        perf[role]={"extract_s":r["total_s"],"encode":json.loads((args.priv/(role+"_encode.json")).read_text())}
    features={}
    for k in receipts:
        with np.load(args.priv/(k+".feat.npz"),allow_pickle=False) as f:
            features[k]={n:f[n] for n in f}
    sources={s:sorted([k for k in receipts if k.startswith(s+"_")],key=idvalue) for s in "ABH"}
    tasks=[("suenaletras_a_handup",sources["A"],sources["B"]),("handup_a_suenaletras",sources["B"],sources["A"]),("horas",sources["A"]+sources["B"],sources["H"])]
    allres={}
    times={}
    for name,train,test in tasks:
        model=fit(train,features,receipts)
        d={}
        for control in CONTROLS:
            rows=[]
            for k in test:
                t=time.perf_counter()
                rows.append(single(k,test,control,model,features,receipts))
                times.setdefault(name,{}).setdefault(control,[]).append(round(1000*(time.perf_counter()-t),4))
            d[control]=dict(rows=rows,ten=metrics(rows,VALUES),binary=metrics(rows,[2,3]))
        allres[name]=d
    summary={}
    for mode in CONTROLS:
        rows=allres[tasks[0][0]][mode]["rows"]+allres[tasks[1][0]][mode]["rows"]
        summary[mode]=dict(ten=metrics(rows,VALUES),binary=metrics(rows,[2,3]))
    result=dict(schema="local_rgb_1",control_seed=99,development_only=True,
                windows=receipts,perf=perf,score_ms=times,pooled_cross_source=summary,experiments=allres)
    args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
