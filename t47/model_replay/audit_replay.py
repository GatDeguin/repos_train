"""Independent arithmetic audit of emitted rankings, not a replay of feature inference."""
import collections,datetime,hashlib,itertools,json,pathlib
ROOT=pathlib.Path(__file__).resolve().parent
path=ROOT/"output/replay.json";d=json.loads(path.read_text())
checks=[]
def check(name,value):
    assert value,name
    checks.append(name)
ids=[f"{c:03}_{s:03}_002" for c in range(1,65) for s in (7,8)]
check("source_panel_pin",d["protocol"]["input_panel_sha256"]=="eae839931cd720b9559949a2531b35dda30e6e91e65fd877a7b30440df9e2501")
check("exact128_read_no_test",d["execution"]["pose_arrays_read"]==128 and d["execution"]["test_pose_arrays_read"]==0)
check("script_unchanged_since_inference",hashlib.sha256((ROOT/"replay_cal128.py").read_bytes()).hexdigest()==d["script_sha256"])
models=d["models"]
for name,views in models.items():
    for view,r in views.items():
        rows=r["rows"];g=r["global"]
        check(name+"/"+view+"/exact_cohort",[x["id"] for x in rows]==ids)
        emitted=sum(bool(x["top5"]) for x in rows)
        hit={k:sum(x["expected"] in x["top5"][:k] for x in rows) for k in (1,3,5)}
        check(name+"/"+view+"/top1",hit[1]==g["top1_count"])
        check(name+"/"+view+"/top3",hit[3]/128==g["top3"])
        check(name+"/"+view+"/top5",hit[5]/128==g["top5"])
        check(name+"/"+view+"/coverage",emitted==g["classified"] and 128-emitted==g["abstentions"])
        confusion=collections.Counter((x["expected"],x["top5"][0] if x["top5"] else 0) for x in rows)
        f1=[]
        for label in range(1,65):
            tp=confusion[label,label]
            fp=sum(v for (y,p),v in confusion.items() if p==label and y!=label)
            fn=2-tp
            f1.append(2*tp/(2*tp+fp+fn))
            check(name+"/"+view+"/class"+str(label),r["by_class"][str(label)]["top1_count"]==tp and r["by_class"][str(label)]["n"]==2)
        check(name+"/"+view+"/f1",abs(sum(f1)/64-r["macro_f1_present_reference_classes"])<1e-12)
        for signer in (7,8):
            rr=[x for x in rows if x["signer"]==signer]
            check(name+"/"+view+"/signer"+str(signer),len(rr)==64 and sum(x["expected"] in x["top5"][:1] for x in rr)==r["by_signer"][str(signer)]["top1_count"])
pairs={}
for a,b in itertools.combinations(models,2):
    ar=models[a]["real"]["rows"];br=models[b]["real"]["rows"]
    outcomes=collections.Counter((x["expected"] in x["top5"][:1],y["expected"] in y["top5"][:1]) for x,y in zip(ar,br))
    pairs[a+" vs "+b]={"both_correct":outcomes[True,True],"a_only":outcomes[True,False],"b_only":outcomes[False,True],"neither_correct":outcomes[False,False]}
summary={name:{"real":v["real"]["global"],"f1":v["real"]["macro_f1_present_reference_classes"],"per_signer":v["real"]["by_signer"],"control_top1":{mode:r["global"]["top1_count"] for mode,r in v.items()}} for name,v in models.items()}
repair=json.loads((ROOT/"output/integrity_replay.json").read_text())
check("repair_parent_replay_hash",repair["original_replay_sha256"]==hashlib.sha256(path.read_bytes()).hexdigest())
check("repair_source_hash",repair["frozen_function_sha256"]=="eb40435ea9333a3ee4c3acab16e63ebf3aca86eb738bf67ccd1f634f44170a62")
for name,views in repair["results"].items():
    for view,v in views.items():
        rr=v["after"]["rows"];g=v["after"]["global"]
        check(name+"/repair/"+view+"/cohort",[x["id"] for x in rr]==ids)
        check(name+"/repair/"+view+"/coverage",g["classified"]==sum(bool(x["top5"]) for x in rr))
        check(name+"/repair/"+view+"/accuracy",g["top1_count"]==sum(x["expected"] in x["top5"][:1] for x in rr))
        if view=="no_geometry":check(name+"/repair/zero_abstention",g["classified"]==0 and v["changed_decisions"]==121)
        else:check(name+"/repair/"+view+"/unchanged",rr==models[name][view]["rows"] and v["changed_decisions"]==0)
out={"status":"pass","check_count":len(checks),"checks":checks,"audit_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"scope":"Independent count/F1/cohort audit of stored predictions; no reinference, no fitting, no new validation bank.","replay_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"summary":summary,"paired":pairs}
(ROOT/"output/arithmetic_audit.json").write_text(json.dumps(out,indent=2))
print(json.dumps({"status":out["status"],"check_count":out["check_count"],"paired":pairs,"per_signer":{n:{s:r["top1_count"] for s,r in v["per_signer"].items()} for n,v in summary.items()}},indent=2))

