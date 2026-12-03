"""T68: causal self-supervised motion prediction and frozen caption probes.
TRAIN only, old evaluation intervals quarantined, separate recording groups.
No data, captions or weights exported. Not a free translation test.
"""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections,hashlib,json,math,pathlib,random,sys,time
import numpy as np
import torch
from torch.nn import functional as F
import t60_causal_alignment as p
from t62_unit_evidence import text_embedding
import t62_train_evidence as ctl
from t68_core import *

SEEDS=(681203,681204)
PRETRAIN=("ordered","shuffled_context","nuisance")
ARMS=("ordered","shuffled_context","scratch","nuisance","raw")
EPOCHS=4
ALPHAS=(.1,1.,10.)
CONDS=("original","static","reverse","shuffle","track_shuffle","zero","empty")
CAP=800
OLD_HASHES={"T63":"c643f393c7680c2a2a4859b17db0a53bf772aedfd5f0aadd860f3fb7a3463a64",
            "T64":"c3f07eb1461281250e1e6b8269a4c46ab68815b3394cbbe715f485c83733c8e1",
            "T67":"f63e45f1948708d2f66df64ef48cef87daf1c7842ebc6112ea33fcc22111f065"}
SIGNED_CAND={"65f7b9eba79f5dad","77bb26d8103a5207","ce67537e3a6759ae","d241ad24b3fc6a73","ee95e46f7dc8bcb8","f5a1b41199f3dc14","f9e7021b07d1853a","fa47af0f446ad8ce"}
def emit(tag,obj):p.emit("T68_"+tag,obj)
def h(s):return p.sha(s.encode())
def ids(pp):return {s:[r["id"] for pair in v for r in pair["members"]] for s,v in pp.items()}
def digest_plan(pp):return p.sha(json.dumps(ids(pp),sort_keys=True).encode())
def select(rr,groups,limits,seed):
    out={};seen=set()
    for stage,n in limits:
        out[stage]=p.old.pair_select([r for r in rr if r["video_ref"] in groups[stage]],n,seed+len(seen),seen)
        seen.update(r["text_hash"] for pair in out[stage] for r in pair["members"])
    return out

def plan(raw,geometry_only=False):
    assert p.sha(raw)==p.old.ANNOT_SHA
    rr=[q for r in p.data.read_t(raw) if r["split"]=="train" and (q:=p.old.eligible(r)) is not None]
    counts=collections.Counter(r["video_ref"] for r in rr)
    keys=sorted(k for k,n in counts.items() if n>=30);random.Random(p.old.SEED).shuffle(keys)
    retired=set()
    for k in keys:
        retired.add(k)
        if len(retired)>=6 and sum(counts[e] for e in retired)>=440:break
    g60=sorted(set(counts)-retired,key=lambda k:h("T60"+k))
    g62=sorted(set(g60[12:]),key=lambda k:h("T62"+k))
    pool=set(g62[12:])
    g63=sorted(pool,key=lambda k:h("T63"+k));g64=sorted(pool,key=lambda k:h("T64"+k))
    cand=sorted((k for k in pool if h(k)[:16] in SIGNED_CAND),key=lambda k:h("T67"+k));assert len(cand)==8
    split63={"holdout":set(g63[:5]),"cal":set(g63[5:10]),"fit":set(g63[10:])}
    split64={"holdout":set(g64[:4]),"cal":set(g64[4:8]),"fit":set(g64[8:])}
    split67={"holdout":set(cand[:4]),"cal":set(cand[4:]),"fit":pool-set(cand)}
    old63=select(rr,split63,(("holdout",30),("cal",30),("fit",144)),631200)
    old64=select(rr,split64,(("holdout",24),("cal",24),("fit",180)),641200)
    old67=select(rr,split67,(("holdout",24),("cal",24),("fit",180)),671200)
    for tag,pp in (("T63",old63),("T64",old64),("T67",old67)):
        assert digest_plan(pp)==OLD_HASHES[tag],"historical quarantine replay mismatch:"+tag
    recurrent_groups=sorted({q["episode"] for q in old64["fit"]},key=lambda k:h("T67"+k))
    recurrence_val=set(recurrent_groups[:max(3,len(recurrent_groups)//3)])
    recurrent=[q for q in old64["fit"] if q["episode"] in recurrence_val];assert len(recurrent)==59
    quarantine=collections.defaultdict(list)
    for pairs in [old63["holdout"],old63["cal"],old67["holdout"],old67["cal"],recurrent]:
        for pair in pairs:
            for r in pair["members"]:quarantine[r["video_ref"]].append((r["id"],r["a"],r["b"]))
    def clear(r):
        return all(r["id"]!=i and (r["b"]+1<=a or b+1<=r["a"]) for i,a,b in quarantine[r["video_ref"]])
    pool_rows=[r for r in rr if r["video_ref"] in split64["fit"]]
    eligible=[r for r in pool_rows if clear(r) and float(r["fps"])>=16 and int(r["n_frames"])/float(r["fps"])>=(L+max(H))/16]
    counts2=collections.Counter(r["video_ref"] for r in eligible)
    groups=sorted((k for k,n in counts2.items() if n>=20),key=lambda k:h("T68"+k));assert len(groups)>=9
    gs={"holdout":set(groups[:3]),"cal":set(groups[3:6]),"fit":set(groups[6:])}
    assert sum(map(len,gs.values()))==len(set.union(*gs.values()))
    pp=select(eligible,gs,(("holdout",24),("cal",24),("fit",160)),681200)
    emit("PAIR_FEASIBILITY",{"planned":{s:len(v) for s,v in pp.items()},
       "required":{"holdout":16,"cal":16,"fit":80},
       "eligible_rows_by_split":{s:sum(counts2[k] for k in v) for s,v in gs.items()},
       "recordings_by_split":{s:len(v) for s,v in gs.items()},
       "remaining_after_quarantine":len(eligible),
       "quarantined_rows":sum(len(v) for v in quarantine.values())})
    if geometry_only:
        def balanced(group,cap):
            buckets={k:collections.deque(sorted((r for r in eligible if r["video_ref"]==k),key=lambda r:h("T68B"+r["id"]))) for k in group}
            ordered=sorted(buckets,key=lambda k:h("T68B-REC"+k));out=[]
            while len(out)<cap:
                progress=0
                for k in ordered:
                    if buckets[k] and len(out)<cap:out.append(buckets[k].popleft());progress+=1
                if not progress:break
            return out
        fitrows=balanced(gs["fit"],CAP);holdrows=balanced(gs["holdout"],192)
        assert len(fitrows)>=80 and len(holdrows)>=48 and all(clear(r) for r in fitrows+holdrows)
        assert not {r["video_ref"] for r in fitrows}&{r["video_ref"] for r in holdrows}
        emit("GEOMETRY_PROTOCOL",{"fit_clips":len(fitrows),"holdout_clips":len(holdrows),"cal_unused":True,
          "recordings":{"fit":sorted({h(r["video_ref"])[:16] for r in fitrows}),"holdout":sorted({h(r["video_ref"])[:16] for r in holdrows})},
          "plan_sha256":p.sha(json.dumps([[r["id"] for r in fitrows],[r["id"] for r in holdrows]]).encode()),
          "old_replayed_plan_sha256":OLD_HASHES,"same_quarantine":True,"clearance_seconds":1,
          "historical_train_only":True,"not_global_blind":True,"seed":SEEDS,"epochs":EPOCHS,
          "scope":"geometry-only; no caption heads, no language claims; fixed epochs before holdout acquisition"})
        return fitrows,holdrows
    assert len(pp["holdout"])>=16 and len(pp["cal"])>=16 and len(pp["fit"])>=80,"insufficient fresh development pair support"
    headfit={r["id"]:r for pair in pp["fit"] for r in pair["members"]}
    candidates=sorted((r for r in eligible if r["video_ref"] in gs["fit"] and r["id"] not in headfit),key=lambda r:h("T68-FIT"+r["id"]))
    fitrows=list(headfit.values())+candidates[:max(0,CAP-len(headfit))]
    assert len(fitrows)>=2*len(pp["fit"]) and len({r["id"] for r in fitrows})==len(fitrows)
    assert all(clear(r) for r in fitrows+[r for pair in pp["cal"]+pp["holdout"] for r in pair["members"]])
    emit("PROTOCOL",{"historical_train_only":True,"not_global_blind":True,"earlier_group_exposure":True,
      "source_revision":p.old.REV,"annotation_sha256":p.old.ANNOT_SHA,
      "old_replayed_plan_sha256":OLD_HASHES,"excluded_original_T30_T60_T62_and_T64_eval_groups":len(set(counts)-split64["fit"]),
      "quarantined_rows":sum(len(v) for v in quarantine.values()),"interval_clearance_seconds":1,
      "rows_in_T64_fit_groups":len(pool_rows),"remaining_after_quarantine_and_clock":len(eligible),
      "recordings":{s:sorted(h(k)[:16] for k in v) for s,v in gs.items()},
      "pairs":{s:len(v) for s,v in pp.items()},"caption_plan_sha256":digest_plan(pp),
      "ssl_fit_clips":len(fitrows),"ssl_fit_plan_sha256":p.sha(json.dumps([r["id"] for r in fitrows]).encode()),
      "seeds":SEEDS,"pretrain_arms":PRETRAIN,"caption_arms":ARMS,"epochs":EPOCHS,"alpha":ALPHAS,
      "sample_hz":16,"context_frames":L,"future_sample_steps":H,"pretrain_window_cap_per_clip":16,
      "selection":"fixed SSL epochs; separate ridge heads on FIT; CAL strict then MSE then alpha; holdout geometry after all freeze",
      "scope":"new clip intervals in historical TRAIN, not new recordings globally; no official DEV/TEST geometry, no caption text in SSL objective",
      "script_sha256":p.sha(pathlib.Path(__file__).read_bytes()),"core_sha256":p.sha(pathlib.Path(__file__).with_name("t68_core.py").read_bytes())})
    return pp,fitrows

def sampled(raw):
    out={}
    for ident,(x,m,fps) in raw.items():
        out[ident]=sample(x,m,fps)
    return out

def forecast_bank(raw,rows,with_ids=False):
    pieces=[];frames=0;short=0;clip_keys=[];anchors=[]
    for r in rows:
        x,m,t=raw[r["id"]];frames+=len(x)
        a=np.arange(L-1,len(x)-max(H),8,dtype=int)
        if not len(a):short+=1;continue
        # Deterministic cap, independent of future values; the complete clip is not
        # rescaled in the input representation.
        if len(a)>16:
            a=np.sort(np.random.default_rng(int(h(r["id"])[:8],16)).choice(a,16,replace=False))
        xx,mm,tt=windows(x,m,t,a);y,ym,cv=future(x,m,t,a)
        ym[:,:,:21]&=ym[:,:,0:1];ym[:,:,21:]&=ym[:,:,21:22]
        good=admitted(torch.from_numpy(mm)).numpy() & (ym.sum((1,2))>=5)
        good &= np.array([(np.diff(t[i-L+1:i+max(H)+1])<=.15+1e-6).all() for i in a])
        if good.any():
            rec=np.array([h(r["video_ref"])[:16]]*int(good.sum()))
            pieces.append((xx[good],mm[good],tt[good],y[good],ym[good],cv[good],rec))
            if with_ids:clip_keys.extend([h(r["id"])[:16]]*int(good.sum()));anchors.extend(a[good].tolist())
    assert pieces,"no forecast support"
    bank=tuple(np.concatenate([q[k] for q in pieces],0) for k in range(7))
    stats={"clips":len(rows),"sampled_frames":frames,"short_clips":short,"windows":len(bank[0]),"targets_by_horizon":(2*bank[4].sum((0,2))).tolist(),"recordings":len(set(bank[6]))}
    if with_ids:
        assert len(clip_keys)==len(anchors)==len(bank[0])
        stats["window_clip_keys"]=clip_keys;stats["window_anchors"]=anchors
    return bank,stats

def train_ssl(bank,seed,arm):
    torch.manual_seed(seed);net=Predictor();init=p.digest_state(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.004)
    x,m,t,y,mask,_,_=bank
    rng=np.random.default_rng(seed)
    mode="nuisance" if arm=="nuisance" else "visual"
    for epoch in range(1,EPOCHS+1):
        net.train();losses=[];changed=0;observed=0
        for ix in np.array_split(rng.permutation(len(x)),math.ceil(len(x)/64)):
            q=x[ix].copy()
            if arm=="shuffled_context":
                # Keep the current pose and timestamp fixed; shuffle only past context.
                q[:,:-1]=input_view(q[:,:-1],m[ix,:-1],"shuffle",seed+epoch+int(ix[0]))
            changed+=int(((q!=x[ix]).any(-1)&m[ix]).sum());observed+=int(m[ix].sum())
            a,b,c=[torch.from_numpy(v) for v in (q,m[ix],t[ix])]
            pred=net(a,b,c,mode);loss=masked_loss(pred,torch.from_numpy(y[ix]),torch.from_numpy(mask[ix]))
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            losses.append(float(loss.detach()))
        emit("SSL_EPOCH",{"seed":seed,"arm":arm,"epoch":epoch,"windows":len(x),"loss":float(np.mean(losses)),"changed_observations":changed,"observed_input_points":observed,"effective_zero_input":arm=="nuisance"})
    emit("SSL_FROZEN",{"seed":seed,"arm":arm,"initial_sha256":init,"weights_sha256":p.digest_state(net)})
    return net

@torch.inference_mode()
def forecast_eval(net,bank,arm,kind):
    x,m,t,y,mask,cv,rec=bank
    mode="nuisance" if arm=="nuisance" else "visual"
    z=[];net.eval();changed=0;observed=0
    for start in range(0,len(x),64):
        sl=slice(start,start+64)
        q=x[sl].copy()
        if kind in ("shuffle","reverse"):
            q[:,:-1]=input_view(q[:,:-1],m[sl,:-1],kind,123+start)
        elif kind!="original":q=input_view(q,m[sl],kind,123+start)
        changed+=int(((q!=x[sl]).any(-1)&m[sl]).sum());observed+=int(m[sl].sum())
        z.append(net(torch.from_numpy(q),torch.from_numpy(m[sl]),torch.from_numpy(t[sl]),mode).numpy())
    pred=np.concatenate(z);losses={}
    for name,val in (("model",pred),("persistence",np.zeros_like(y)),("constant_velocity",cv)):
        err=np.abs(val-y)*mask[...,None]
        def stat(ix):
            denom=2*mask[ix].sum((0,2));num=err[ix].sum((0,2,3))
            return {"absolute_error_sum":num.tolist(),"denominator":denom.tolist(),
                "mae":[float(a/b) if b else None for a,b in zip(num,denom)]}
        losses[name]={"all":stat(np.ones(len(x),bool)),"by_recording":{r:stat(rec==r) for r in sorted(set(rec))}}
    return {**losses,"intervention":{"changed_observations":changed,"observed_input_points":observed,"mask_clock_preserved":True,"effective_zero_input":arm=="nuisance"}}

@torch.inference_mode()
def clip_features(net,raw,pairs,arm,kind):
    out=[];ad=[];changes=0;points=0;frames=0
    mode="nuisance" if arm=="nuisance" else "visual"
    for pair in pairs:
        for r in pair["members"]:
            x,m,t=raw[r["id"]]
            q=ctl.control(x,m,kind,r["id"])
            changes+=int(((q!=x).any(-1)&m).sum());points+=int(m.sum());frames+=len(x)
            anchors=np.arange(L-1,len(x),4,dtype=int)
            width=6*K if arm=="raw" else 2*WIDTH
            if len(anchors)==0:out.append(np.zeros(width,np.float32));ad.append(False);continue
            xx,mm,tt=windows(q,m,t,anchors)
            a,b,c=[torch.from_numpy(v) for v in (xx,mm,tt)]
            ok=admitted(b)&((c[:,1:]-c[:,:-1])<=.15+1e-6).all(1)
            if not ok.any():out.append(np.zeros(width,np.float32));ad.append(False);continue
            if arm=="raw":
                f=tensor_features(a[ok],b[ok],c[ok]);pos=f[:,-1,:2*K];vel=f[:,-1,3*K:5*K]
                z=torch.cat((pos.mean(0),vel.mean(0),vel.abs().mean(0)))
            else:
                net.eval();z0=net.embedding(a[ok],b[ok],c[ok],mode)
                z=torch.cat((z0.mean(0),z0.square().mean(0).sqrt()))
            out.append(z.numpy());ad.append(True)
    return np.stack(out).astype(np.float64),np.array(ad,bool),{"changed_points":changes,"observed_points":points,"sampled_frames":frames,"mask_clock_preserved":True}

def fit_ridge(features,target,alpha):
    X,obs,_=features;y,sup=target
    ok=sup&obs.reshape(-1,2).all(1);ix=np.repeat(ok,2);assert ix.sum()>=40
    x=X[ix];z=y[ix]
    scale=np.sqrt(np.mean(x*x,axis=0)).clip(1e-4)
    x=x/scale
    if len(x)<x.shape[1]:
        w=x.T@np.linalg.solve(x@x.T+alpha*np.eye(len(x)),z)
    else:
        w=np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@z)
    return scale,w

def evaluate(model,features,target,pairs,details=False):
    scale,w=model;X,obs,change=features;y,sup=target
    q=(X/scale)@w;score=np.einsum("biv,bjv->bij",q.reshape(-1,2,q.shape[-1]),y.reshape(-1,2,y.shape[-1]))
    aa,ab,ba,bb=score[:,0,0],score[:,0,1],score[:,1,0],score[:,1,1]
    gaps=np.stack((aa-ab,bb-ba,aa-ba,bb-ab),1);ok=sup&obs.reshape(-1,2).all(1)
    strict=(gaps>EPS).all(1)&ok;margin=(gaps[:,0]+gaps[:,1])/2
    win=(margin>EPS)&ok;tie=(abs(margin)<=EPS)&ok;wrong=(margin< -EPS)&ok
    assert int((win|tie|wrong).sum())==int(ok.sum())
    by={}
    for i,pair in enumerate(pairs):
        r=by.setdefault(h(pair["episode"])[:16],{"pairs":0,"admitted":0,"strict":0,"assigned":0})
        for k,v in (("pairs",1),("admitted",ok[i]),("strict",strict[i]),("assigned",win[i])):r[k]+=int(v)
    z={"pairs":len(pairs),"supported":int(sup.sum()),"admitted_pairs":int(ok.sum()),"strict":int(strict.sum()),
       "assigned":int(win.sum()),"ties":int(tie.sum()),"wrong":int(wrong.sum()),"clips":len(X),"observed_clips":int(obs.sum()),
       "mse":float(np.mean((q[np.repeat(ok,2)]-y[np.repeat(ok,2)])**2)) if ok.any() else None,
       "mean_margin":float(margin[ok].mean()) if ok.any() else None,"mean_abs_evidence":float(abs(q).mean()),"intervention":change,"by_recording":by}
    if details:
        z["pair_rows"]=[{"pair":i,"recording":h(pair["episode"])[:16],"supported":bool(sup[i]),"admitted":bool(ok[i]),"scores":score[i].tolist()} for i,pair in enumerate(pairs)]
    return z

def smoke_all():
    result=smoke()
    rng=np.random.default_rng(13);rows=[{"id":str(i),"video_ref":str(i//2)} for i in range(4)]
    raw={}
    for r in rows:
        x=rng.normal(0,.1,(65,K,2)).astype("float32");m=np.ones((65,K),bool);t=np.arange(65,dtype=np.float32)/16
        raw[r["id"]]=(x,m,t)
    b,report=forecast_bank(raw,rows);assert report["windows"]>0
    pairs=[{"episode":"e"+str(i),"members":rows[2*i:2*i+2]} for i in range(2)]
    net=Predictor()
    for arm in ("ordered","raw","nuisance"):
        ff=clip_features(net,raw,pairs,arm,"original");zz=clip_features(net,raw,pairs,arm,"zero")
        assert ff[1].all() and np.array_equal(ff[1],zz[1])
        if arm!="nuisance":assert not zz[0].any()
        else:assert np.array_equal(ff[0],zz[0])
    emit("SMOKE",{**result,"pipeline_smoke":True})

def main():
    smoke_all();torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    pp,fitrows=plan(p.DL.fetch(p.data.SOURCE["lsat"]["annotations"],24*1024*1024).body)
    words,idf=p.vocab(pp["fit"]);_,z0,_=p.targets(pp["fit"],words,idf);center=z0.mean(0)
    targets={}
    for s,pairs in pp.items():
        y,_,sup=p.targets(pairs,words,idf);z=text_embedding(y,idf,center)
        sup=sup&((z[::2]-z[1::2]).norm(dim=-1)>EPS)
        targets[s]=(z.numpy().astype(np.float64),sup.numpy())
        assert int(sup.sum())>=({"fit":60,"cal":12,"holdout":12}[s]),s
    emit("TEXT_SUPPORT",{"vocab":len(words),"supported":{s:int(v[1].sum()) for s,v in targets.items()}})
    fit=sampled(p.acquire([{"members":fitrows}],"T68_ssl_fit"))
    fb,stats=forecast_bank(fit,fitrows);assert len(fb[0])>=256
    emit("SSL_BANK",stats);nets={}
    for seed in SEEDS:
        for arm in PRETRAIN:nets[(seed,arm)]=train_ssl(fb,seed,arm)
        torch.manual_seed(seed);nets[(seed,"scratch")]=Predictor()
    del fb
    cal=sampled(p.acquire(pp["cal"],"T68_cal"))
    heads={}
    for seed in SEEDS:
        for arm in ARMS:
            net=nets.get((seed,arm));f=clip_features(net,fit,pp["fit"],arm,"original");c=clip_features(net,cal,pp["cal"],arm,"original")
            best=None
            for alpha in ALPHAS:
                model=fit_ridge(f,targets["fit"],alpha);r=evaluate(model,c,targets["cal"],pp["cal"])
                emit("CAL",{"seed":seed,"arm":arm,"alpha":alpha,**r})
                assert r["admitted_pairs"]>=12
                key=(r["strict"],-r["mse"],-alpha)
                if best is None or key>best[0]:best=(key,model,alpha)
            heads[(seed,arm)]=best[1]
            emit("HEAD_FROZEN",{"seed":seed,"arm":arm,"alpha":best[2],"head_sha256":p.sha(b"".join(v.tobytes() for v in best[1]))})
    del fit,cal
    emit("ALL_FROZEN",{"heads":len(heads),"holdout_geometry_opened":False,"official_test_opened":False})
    hold=sampled(p.acquire(pp["holdout"],"T68_holdout"))
    hb,stats=forecast_bank(hold,[r for pair in pp["holdout"] for r in pair["members"]]);emit("FORECAST_HOLDOUT_BANK",stats)
    for seed in SEEDS:
        for arm in PRETRAIN:
            for kind in ("original","static","shuffle","zero"):
                emit("FORECAST_RESULT",{"seed":seed,"arm":arm,"condition":kind,"metrics":forecast_eval(nets[(seed,arm)],hb,arm,kind)})
        for arm in ARMS:
            for kind in CONDS:
                if kind=="empty":r={"pairs":len(pp["holdout"]),"strict":0,"assigned":0,"observed_clips":0,"no_forward":True}
                else:
                    f=clip_features(nets.get((seed,arm)),hold,pp["holdout"],arm,kind);r=evaluate(heads[(seed,arm)],f,targets["holdout"],pp["holdout"],True)
                    if kind=="zero" and arm!="nuisance":assert r["mean_abs_evidence"]==0 and r["strict"]==0 and r["assigned"]==0
                emit("RESULT",{"seed":seed,"arm":arm,"condition":kind,**r})
    emit("COMPLETE",{"ssl_models":len(SEEDS)*len(PRETRAIN),"caption_heads":len(heads),"official_test_opened":False,"promotion":False,
        "scope":"predictive geometry and weak caption pairing; no translation claim","weights_or_corpus_export":False})

if __name__=="__main__":
    if "--smoke" in sys.argv:smoke_all()
    else:main()
