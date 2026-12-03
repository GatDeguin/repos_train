"""T70 matched historical T68B development comparison.
FIT-only kinematics and learned residual; no semantic claims, no weight export.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="3",MKL_NUM_THREADS="3")
import json,math,time,pathlib,sys
import numpy as np
import torch
import t68_train_predictive as p
import t68b_geometry as b
from t68_core import Predictor,masked_loss,input_view
import t70_kinematics as k

SEEDS=(681203,681204)
CONDS=("original","static","reverse","shuffle","zero")
RECEIPTS={"fit":"73e6a82af7cc6ef98feabb72723ce1f46c81bbdc69724aa51852c5ca76c56fef",
          "holdout":"f63b2986fd023f304ee09a4fa1eaa02c3065e0cd83944cd4892c3afb1ee15815"}
PLAN="bb28589dd7ebb7342b0ada37e73dd3fcd93db00da056aa23ba49d00b55aba849"
def emit(tag,d):p.p.emit("T70_"+tag,d)

def acquire(rows,stage):
    receipts=[];original=p.p.emit
    def capture(tag,d):
        original(tag,d)
        if tag=="T60_RECEIPTS":receipts.append(d)
    p.p.emit=capture
    try:bank=p.p.acquire([{"members":rows}],"T70_"+stage)
    finally:p.p.emit=original
    assert len(receipts)==1 and receipts[0]["receipt_sha256"]==RECEIPTS[stage],"historical source mismatch"
    emit("VERIFIED_RECEIPT",{"stage":stage,"receipt":receipts[0]["receipt_sha256"],"clips":len(bank),"matches_T68B":True})
    return p.sampled(bank)

def digest_kinetic(model):
    return p.p.sha(b"".join(np.ascontiguousarray(a).tobytes() for a in model))

def view(x,m,condition):
    q=x.copy()
    if condition in ("shuffle","reverse"):q[:,:-1]=input_view(q[:,:-1],m[:,:-1],condition,681000)
    elif condition=="static":
        q[:,:-1]=input_view(q[:,:-1],m[:,:-1],"static")
        q[:,:-1]=np.where((m[:,:-1]&m[:,-1:])[...,None],q[:,-1:],q[:,:-1])
    elif condition=="zero":q.fill(0)
    elif condition!="original":raise ValueError(condition)
    assert np.array_equal(q[~m],x[~m])
    if condition!="zero":assert np.array_equal(q[:,-1],x[:,-1])
    return q

def train(bank,base,seed,arm):
    torch.manual_seed(seed);net=Predictor()
    if arm=="hybrid":net.out.weight.data.zero_()
    elif arm!="ordered":raise ValueError(arm)
    init=p.p.digest_state(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.004)
    x,m,t,y,mask,_,_=bank;rng=np.random.default_rng(seed)
    for epoch in range(1,5):
        net.train();losses=[]
        for ix in np.array_split(rng.permutation(len(x)),math.ceil(len(x)/64)):
            a,mm,c=map(torch.from_numpy,(x[ix],m[ix],t[ix]))
            q=net(a,mm,c,"visual")
            if arm=="hybrid":q=q+torch.from_numpy(base[ix])
            loss=masked_loss(q,torch.from_numpy(y[ix]),torch.from_numpy(mask[ix]))
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            losses.append(float(loss.detach()))
        emit("EPOCH",{"seed":seed,"arm":arm,"epoch":epoch,"fit_windows":len(x),"loss":float(np.mean(losses))})
    emit("FROZEN",{"seed":seed,"arm":arm,"initial_sha256":init,"weights_sha256":p.p.digest_state(net),"parameters":sum(v.numel() for v in net.parameters())})
    return net

@torch.inference_mode()
def predict(net,x,m,t,base=None):
    net.eval();out=[]
    for i in range(0,len(x),64):
        sl=slice(i,i+64)
        q=net(torch.from_numpy(x[sl]),torch.from_numpy(m[sl]),torch.from_numpy(t[sl]),"visual").numpy()
        if base is not None:q=q+base[sl]
        out.append(q)
    return np.concatenate(out)

def result(arm,seed,condition,pred,bank,pairs,change=None,elapsed=None):
    r=b.measure(pred,bank,pairs)
    if condition=="zero":
        assert not pred.any() and r["reciprocal_prediction"]["strict"]==0
    emit("RESULT",{"arm":arm,"seed":seed,"condition":condition,"intervention":change,"inference_seconds":elapsed,**r})

def smoke():
    rr=k.smoke();torch.set_num_threads(1);torch.manual_seed(701203)
    n=4;x=np.zeros((n,12,104,2),np.float32);m=np.ones(x.shape[:-1],bool)
    t=np.broadcast_to(np.arange(12,dtype=np.float32)/16,(n,12)).copy()
    x[:,:,:,0]=t[:,:,None]
    y=np.zeros((n,4,42,2),np.float32);mask=np.ones(y.shape[:-1],bool)
    for i,h in enumerate(k.H):y[:,i,:,0]=h/16
    model=k.fit(x,m,t,y,mask);q=k.predict(model,x,m,t,"multilag")
    net=Predictor();net.out.weight.data.zero_()
    assert np.array_equal(predict(net,x,m,t,q),q)
    assert not predict(net,np.zeros_like(x),m,t,k.predict(model,np.zeros_like(x),m,t,"multilag")).any()
    for kind in CONDS:
        z=view(x,m,kind);assert z.shape==x.shape
    emit("SMOKE",{**rr,"hybrid_zero_initialization":True,"scope":"software fixtures only"})

def main():
    smoke();torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    p.p.DL.rate=3.
    fitrows,holdrows=p.plan(p.p.DL.fetch(p.p.data.SOURCE["lsat"]["annotations"],24*1024*1024).body,geometry_only=True)
    digest=p.p.sha(json.dumps([[r["id"] for r in fitrows],[r["id"] for r in holdrows]]).encode())
    assert digest==PLAN and len(fitrows)==278 and len(holdrows)==192
    emit("PROTOCOL",{"source_run":47145529905,"plan_sha256":digest,"historical_diagnostic_only":True,
        "fit_clips":278,"holdout_clips":192,"fit_recordings":3,"holdout_recordings":3,
        "kinematics":{"lags":k.LAGS,"groups":"wrists and non-wrist manual points; shared x/y coefficients; own and wrist velocities","damping":"FIT weighted median per horizon/group clipped to [0,h]","multilag":"12 fixed IRLS steps with ridge .001 and smooth absolute loss; no intercept","nominal_clock":16},
        "neural":{"seeds":SEEDS,"epochs":4,"arms":["ordered","hybrid"],"hybrid":"multilag fixed plus zero-initialized recurrent residual","selection":"fixed hyperparameters and epochs, no holdout tuning"},
        "controls":CONDS,"official_test_opened":False,"script_sha256":p.p.sha(pathlib.Path(__file__).read_bytes()),
        "core_sha256":p.p.sha(pathlib.Path(__file__).with_name("t70_kinematics.py").read_bytes())})
    fit=acquire(fitrows,"fit");fb,stats=p.forecast_bank(fit,fitrows)
    assert stats["windows"]==2151 and stats["targets_by_horizon"]==[160734,155148,146454,130242]
    emit("FIT_BANK",stats)
    x,m,t,y,mask,_,_=fb;start=time.perf_counter();km=k.fit(x,m,t,y,mask)
    emit("KINEMATICS_FROZEN",{"weights_sha256":digest_kinetic(km),"fit_seconds":time.perf_counter()-start,"coefficient_count":sum(a.size for a in km)})
    fitted=k.predict(km,x,m,t,"multilag")
    nets={}
    for seed in SEEDS:
        for arm in ("ordered","hybrid"):nets[seed,arm]=train(fb,fitted,seed,arm)
    del fit,fb,fitted,x,m,t,y,mask
    emit("ALL_FROZEN",{"neural_models":len(nets),"kinematic_models":2,"holdout_geometry_opened":False})
    hold=acquire(holdrows,"holdout");hb,stats=p.forecast_bank(hold,holdrows,with_ids=True)
    pairs=b.make_pairs(hb,stats)
    assert stats["windows"]==2065 and stats["targets_by_horizon"]==[159264,154980,147588,135996]
    assert len(pairs)==94 and sum(r[4] for r in pairs)==92
    emit("HOLDOUT_BANK",{**{key:v for key,v in stats.items() if not key.startswith("window_")},"pairs":94,"admitted_pairs":92})
    x,m,t,y,mask,cv,rec=hb
    result("persistence",None,"original",np.zeros_like(y),hb,pairs)
    result("historical_cv_future_clock",None,"original",cv,hb,pairs)
    # Deployable raw constant velocity: actual past dt, nominal future horizon.
    f=k.features(x,m,t)
    result("nominal_cv_clipped",None,"original",(f[...,0][:,None]*np.array(k.H)[None,:,None,None]).astype(np.float32),hb,pairs)
    del f
    for condition in CONDS:
        # Use the original T68B seeded-by-batch perturbation contract.
        q=np.concatenate([view_chunk(x[i:i+64],m[i:i+64],condition,i) for i in range(0,len(x),64)],0)
        change={"changed_points":int(((q!=x).any(-1)&m).sum()),"observed_points":int(m.sum()),"mask_clock_preserved":True}
        bases={}
        for arm in ("damped","multilag"):
            start=time.perf_counter();z=k.predict(km,q,m,t,arm);elapsed=time.perf_counter()-start;bases[arm]=z
            result(arm,None,condition,z,hb,pairs,change,elapsed)
        for seed in SEEDS:
            for arm in ("ordered","hybrid"):
                start=time.perf_counter();z=predict(nets[seed,arm],q,m,t,bases["multilag"] if arm=="hybrid" else None);elapsed=time.perf_counter()-start
                result(arm,seed,condition,z,hb,pairs,change,elapsed)
    emit("COMPLETE",{"models":6,"official_test_opened":False,"promotion":False,"weights_or_corpus_export":False,
        "scope":"historical geometry diagnostic only; no caption supervision or translation evaluation"})

def view_chunk(x,m,kind,start):
    if kind not in ("reverse","shuffle"):return view(x,m,kind)
    q=x.copy();q[:,:-1]=input_view(q[:,:-1],m[:,:-1],kind,681000+start)
    assert np.array_equal(q[~m],x[~m]) and np.array_equal(q[:,-1],x[:,-1])
    return q

if __name__=="__main__":
    if "--smoke" in sys.argv:smoke()
    else:main()
