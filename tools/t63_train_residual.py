"""T63: matched residual comparison, new recording split within historical TRAIN.
Reuse pinned T62 training loop; no access to official DEV/TEST geometry.
"""
import collections,random,json,sys,pathlib
import t62_train_evidence as p
from t63_residual import Residual,ARMS,view
import torch
from t62_unit_evidence import pair_objective

old=p.old; data=p.data; sha=p.sha; old_emit=p.emit
p.emit=lambda tag,value:old_emit(tag.replace("T62_","T63_"),value)
p.ARMS=ARMS;p.Evidence=Residual;p.SEEDS=(631203,631204);p.EPOCHS=5
p.CONDS=("original","static","reverse","shuffle","track_shuffle","zero","empty")

def plan(raw):
    assert sha(raw)==old.ANNOT_SHA
    rr=[q for r in data.read_t(raw) if r["split"]=="train" and (q:=old.eligible(r)) is not None]
    counts=collections.Counter(r["video_ref"] for r in rr)
    keys=sorted(k for k,n in counts.items() if n>=30);random.Random(old.SEED).shuffle(keys)
    retired=set()
    for k in keys:
        retired.add(k)
        if len(retired)>=6 and sum(counts[e] for e in retired)>=440:break
    g60=sorted(set(counts)-retired,key=lambda k:sha(("T60"+k).encode()))
    g62=sorted(set(g60[12:]),key=lambda k:sha(("T62"+k).encode()))
    excluded=retired|set(g60[:12])|set(g62[:12])
    g63=sorted(set(g62[12:]),key=lambda k:sha(("T63"+k).encode()))
    assert len(g63)>=20
    gs={"holdout":set(g63[:5]),"cal":set(g63[5:10]),"fit":set(g63[10:])}
    assert all(not (g&excluded) for g in gs.values())
    assert sum(map(len,gs.values()))==len(set.union(*gs.values()))
    pp={};seen=set()
    for s,lim in (("holdout",30),("cal",30),("fit",144)):
        pp[s]=old.pair_select([r for r in rr if r["video_ref"] in gs[s]],lim,631200+len(seen),seen)
        assert len(pp[s])>=({"holdout":24,"cal":24,"fit":110}[s]),s
        seen.update(r["text_hash"] for pair in pp[s] for r in pair["members"])
    ids={s:[r["id"] for pair in v for r in pair["members"]] for s,v in pp.items()}
    assert len(set(sum(ids.values(),[])))==sum(map(len,ids.values()))
    p.emit("T62_PROTOCOL",{"source_revision":old.REV,"annotation_sha256":old.ANNOT_SHA,
        "plan_sha256":sha(json.dumps(ids,sort_keys=True).encode()),"pairs":{s:len(v) for s,v in pp.items()},
        "recordings":{s:len({pair["episode"] for pair in v}) for s,v in pp.items()},
        "recording_hashes":{s:sorted({sha(pair["episode"].encode())[:16] for pair in v}) for s,v in pp.items()},
        "excluded_T30_CAL_T60_and_T62_CAL_holdout_groups":len(excluded),
        "historical_train_only":True,"not_global_blind":True,"seeds":p.SEEDS,"epochs":p.EPOCHS,"arms":ARMS,
        "selection":"max CAL strict then min CAL loss then earliest; same model initialization per seed",
        "intervention":"shared encoder full/null or velocity-only/null; same masks/clock; residual exact zero if geometry absent",
        "limitations":"no guarantee against geometry by nuisance interactions; motion-only excludes static form; full-clip research inference, not measured live",
        "script_sha256":sha(pathlib.Path(__file__).read_bytes())})
    return pp

def smoke():
    torch.set_num_threads(3);torch.manual_seed(p.SEEDS[0])
    x=torch.randn(2,8,873);x[:,:,208:312]=1;x[:,:,520:624]=1;x[:,:,-1]=1
    valid=torch.ones(2,8,dtype=torch.bool)
    for arm in ARMS:
        net=Residual(4,arm);out,info=net(x,valid)
        loss,*_=pair_objective(out,torch.eye(4)[:2],torch.tensor([True]),info["obs"])
        assert torch.isfinite(loss);loss.backward()
        if arm!="baseline":
            q,_=net(view(x,"null"),valid);assert not q.any()
        if arm=="motion_residual":
            x0=x.clone();x0[:,:,312:520]=0
            q,_=net(x0,valid);assert not q.any()
    counts=[sum(w.numel() for w in Residual(4,arm).parameters()) for arm in ARMS]
    assert len(set(counts))==1 and p.parameter_count(4)==counts[0]
    p.emit("T62_SMOKE",{"passed":True,"synthetic_only":True,"arms":ARMS,"trainer_parameter_count":counts[0]})

p.plan=plan;p.smoke=smoke
if __name__=="__main__":
    if "--smoke" in sys.argv:smoke()
    else:p.main()
