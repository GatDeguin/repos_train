"""T68B: geometry-only after T68's semantic support gate failed.
Same interval quarantine and recording split, no caption head and no retuning.
"""
import t68_train_predictive as p
from t68_core import *
import collections, math, pathlib, sys
SEEDS=p.SEEDS
ARMS=p.PRETRAIN
CONDS=("original","static","shuffle","reverse","zero")

def make_pairs(bank,meta):
    # One eligible anchor per clip; pair different clips within each recording.
    # The selection is fixed without model scores. Target support is only used
    # to admit/evaluate the pair, not to choose a different partner.
    _,_,_,y,mask,_,rec=bank
    clips=meta["window_clip_keys"];anchors=meta["window_anchors"]
    chosen={}
    for i,(clip,anchor) in enumerate(zip(clips,anchors)):
        key=p.h("T68B-ANCHOR"+clip+str(anchor))
        if clip not in chosen or key<chosen[clip][0]:chosen[clip]=(key,i)
    groups=collections.defaultdict(list)
    for clip,(_,i) in chosen.items():groups[rec[i]].append((p.h("T68B-PAIR"+clip),i))
    pairs=[]
    for r,items in sorted(groups.items()):
        ix=[i for _,i in sorted(items)]
        for a,b in zip(ix[::2],ix[1::2]):
            common=mask[a]&mask[b]
            count=int(2*common.sum())
            delta=float((np.abs(y[a]-y[b])*common[...,None]).sum()/max(1,count))
            admitted=count>=20 and delta>EPS
            pairs.append((a,b,r,count,admitted))
    return pairs

@torch.inference_mode()
def predict(net,bank,arm,condition):
    x,m,t,y,mask,cv,rec=bank;out=[];changed=total=0
    mode="nuisance" if arm=="nuisance" else "visual";net.eval()
    for start in range(0,len(x),64):
        sl=slice(start,start+64);q=x[sl].copy();mm=m[sl]
        if condition in ("shuffle","reverse"):
            q[:,:-1]=input_view(q[:,:-1],mm[:,:-1],condition,681000+start)
        elif condition=="static":
            q[:,:-1]=input_view(q[:,:-1],mm[:,:-1],"static")
            # Preserve current pose; repeat it only where it is actually observed.
            q[:,:-1]=np.where((mm[:,:-1]&mm[:,-1:])[...,None],q[:,-1:],q[:,:-1])
        elif condition=="zero":q.fill(0)
        elif condition!="original":raise ValueError(condition)
        assert np.array_equal(q[~mm],x[sl][~mm])
        changed+=int(((q!=x[sl]).any(-1)&mm).sum());total+=int(mm.sum())
        out.append(net(torch.from_numpy(q),torch.from_numpy(mm),torch.from_numpy(t[sl]),mode).numpy())
    return np.concatenate(out),{"changed_points":changed,"observed_points":total,"mask_clock_preserved":True,"current_pose_preserved":condition in ("original","static","shuffle","reverse"),"effective_zero_input":arm=="nuisance"}

def measure(pred,bank,pairs):
    _,_,_,y,mask,_,rec=bank
    assert pred.shape==y.shape and np.isfinite(pred).all()
    error=np.abs(pred-y)*mask[...,None]
    def forecast(ix):
        d=2*mask[ix].sum((0,2));n=error[ix].sum((0,2,3),dtype=np.float64)
        return {"absolute_error_sum":n.tolist(),"denominator":d.tolist(),"mae":[float(a/b) if b else None for a,b in zip(n,d)]}
    rows=[];groups={}
    for i,(a,b,r,n,ok) in enumerate(pairs):
        row=groups.setdefault(r,{"pairs":0,"admitted":0,"strict":0,"assigned":0,"ties":0,"wrong":0})
        row["pairs"]+=1
        if not ok:rows.append({"pair":i,"recording":r,"admitted":False,"coordinates":n});continue
        cm=(mask[a]&mask[b])[...,None]
        e=lambda q,z:float((abs(pred[q]-y[z])*cm).sum(dtype=np.float64)/n)
        aa,ab,ba,bb=e(a,a),e(a,b),e(b,a),e(b,b)
        gaps=(ab-aa,ba-bb,ba-aa,ab-bb);margin=(gaps[0]+gaps[1])/2
        strict=min(gaps)>EPS;assigned=margin>EPS;tie=abs(margin)<=EPS;wrong=margin< -EPS
        for key,value in (("admitted",1),("strict",strict),("assigned",assigned),("ties",tie),("wrong",wrong)):row[key]+=int(value)
        rows.append({"pair":i,"recording":r,"admitted":True,"coordinates":n,"costs":[[aa,ab],[ba,bb]]})
    result={k:sum(r[k] for r in groups.values()) for k in ("pairs","admitted","strict","assigned","ties","wrong")}
    assert result["assigned"]+result["ties"]+result["wrong"]==result["admitted"]
    return {"forecast":forecast(np.ones(len(y),bool)),"forecast_by_recording":{r:forecast(rec==r) for r in sorted(set(rec))},
        "reciprocal_prediction":{**result,"by_recording":groups,"pair_rows":rows}}

def smoke_b():
    n=4;x=np.zeros((n,L,K,2),np.float32);m=np.ones((n,L,K),bool);t=np.broadcast_to(np.arange(L,dtype=np.float32)/16,(n,L)).copy()
    y=np.zeros((n,len(H),42,2),np.float32);y[1]=1;y[2]=-1;y[3]=2
    mask=np.ones(y.shape[:-1],bool);rec=np.array(["a","a","b","b"])
    bank=(x,m,t,y,mask,y.copy(),rec);meta={"window_clip_keys":["a1","a2","b1","b2"],"window_anchors":[11]*4}
    pairs=make_pairs(bank,meta);assert len(pairs)==2
    assert measure(y,bank,pairs)["reciprocal_prediction"]["strict"]==2
    assert measure(np.zeros_like(y),bank,pairs)["reciprocal_prediction"]["strict"]==0
    net=Predictor();pred,change=predict(net,bank,"ordered","zero");assert not pred.any()
    p.emit("B_SMOKE",{"passed":True,"scope":"synthetic pair and zero-evidence tests"})

def main():
    p.smoke_all();smoke_b();torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    # Independent active semantic experiment shares the upstream host; pace below 4/s.
    p.p.DL.rate=2.
    fitrows,holdrows=p.plan(p.p.DL.fetch(p.p.data.SOURCE["lsat"]["annotations"],24*1024*1024).body,geometry_only=True)
    fit=p.sampled(p.p.acquire([{"members":fitrows}],"T68B_fit"))
    fb,stats=p.forecast_bank(fit,fitrows);assert len(fb[0])>=256
    p.emit("B_FIT_BANK",stats);nets={}
    for seed in SEEDS:
        for arm in ARMS:nets[(seed,arm)]=p.train_ssl(fb,seed,arm)
    del fit,fb
    p.emit("B_ALL_FROZEN",{"models":len(nets),"holdout_geometry_opened":False,"official_test_opened":False})
    hold=p.sampled(p.p.acquire([{"members":holdrows}],"T68B_holdout"))
    hb,stats=p.forecast_bank(hold,holdrows,with_ids=True)
    pairs=make_pairs(hb,stats);assert len(pairs)>=12 and sum(r[4] for r in pairs)>=8
    p.emit("B_HOLDOUT_BANK",{**{k:v for k,v in stats.items() if not k.startswith("window_")},
        "paired_windows":len(pairs),"admitted_pairs":sum(r[4] for r in pairs),"pair_contract":"one anchor per clip, distinct clips within same recording; >=20 shared coordinates and nonidentical future targets; no selection by model scores"})
    for name,pred in (("persistence",np.zeros_like(hb[3])),("constant_velocity",hb[5])):
        p.emit("B_BASELINE",{"arm":name,**measure(pred,hb,pairs)})
    for seed in SEEDS:
        for arm in ARMS:
            for kind in CONDS:
                pred,change=predict(nets[(seed,arm)],hb,arm,kind)
                r=measure(pred,hb,pairs)
                if kind=="zero" and arm!="nuisance":assert not pred.any() and r["reciprocal_prediction"]["strict"]==0
                p.emit("B_RESULT",{"seed":seed,"arm":arm,"condition":kind,"intervention":change,**r})
    p.emit("B_COMPLETE",{"models":len(nets),"caption_heads":0,"official_test_opened":False,"promotion":False,"scope":"geometry-only prediction; no semantic improvement claim","weights_or_corpus_export":False})

if __name__=="__main__":
    if "--smoke" in sys.argv:p.smoke_all();smoke_b()
    else:main()
