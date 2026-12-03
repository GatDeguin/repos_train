import argparse, pathlib, zipfile, json, hashlib, itertools
import numpy as np
p=argparse.ArgumentParser();p.add_argument("zip");a=p.parse_args()
root=pathlib.Path(__file__).resolve().parent; zpath=pathlib.Path(a.zip)
digest=hashlib.sha256(zpath.read_bytes()).hexdigest()
assert digest=="b9846e455ec96b2ff3babdcb309dbbf6058f1a9e91d5589c784fe1dfc3926f4c",digest
out=root/"artifact";out.mkdir(exist_ok=True)
with zipfile.ZipFile(zpath) as z:
    assert z.testzip() is None
    for n in z.namelist():
        q=pathlib.PurePosixPath(n); assert not q.is_absolute() and ".." not in q.parts
    z.extractall(out)
read=lambda p:json.loads(p.read_text())
manifest=read(out/"SHA256SUMS.json")
assert all(hashlib.sha256((out/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
report=read(out/"report.json"); metrics=report["metrics"];errors=report["window_errors"]
wr=read(out/"dev_windows.json")["rows"]
frozen=read(out/"frozen.json");protocol=read(out/"protocol.json")
assert hashlib.sha256((out/"protocol.json").read_bytes()).hexdigest()==frozen["protocol_sha256"]
assert hashlib.sha256((out/"fit_windows.json").read_bytes()).hexdigest()==frozen["fit_windows_sha256"]
assert hashlib.sha256((out/"cal_windows.json").read_bytes()).hexdigest()==frozen["cal_windows_sha256"]
seeds=[432202,432203,432204]; eps=sorted(set(r["episode"] for r in wr));checks=0
for k,v in metrics.items():
    er=np.array(errors[k]["mae"]); assert len(er)==len(wr)
    assert abs(er.mean()-v["mae"])<1e-6;checks+=1
    for ep,d in v["by_episode"].items():
        ix=np.array([r["episode"]==ep for r in wr]);assert int(ix.sum())==d["windows"];assert abs(er[ix].mean()-d["mae"])<1e-6; checks+=2
    assert abs(np.mean([x["mae"] for x in v["by_episode"].values()])-v["macro_mae"])<1e-6;checks+=1
for k,mod in frozen["models"].items():
    assert hashlib.sha256((out/(k+".safetensors")).read_bytes()).hexdigest()==mod["sha256"]
    hist=mod["history"];best=min(hist,key=lambda r:r["cal_mae"])
    assert mod["epoch"]==best["epoch"];checks+=2
rng=np.random.default_rng(432205);boot=rng.integers(0,len(eps),(50000,len(eps)))
rel=np.mean([errors[f"{s}_relation_original"]["mae"] for s in seeds],axis=0)
comparisons={};windows=np.array([sum(r["episode"]==ep for r in wr) for ep in eps])
byrecord={}
for kind in ("raw","nuisance","persistence","velocity","static","lag","zero"):
    if kind in ("persistence","velocity"):base=np.array(errors[kind]["mae"])
    elif kind in ("static","lag","zero"):base=np.mean([errors[f"{s}_relation_{kind}"]["mae"] for s in seeds],axis=0)
    else:base=np.mean([errors[f"{s}_{kind}_original"]["mae"] for s in seeds],axis=0)
    diff=base-rel; means=np.array([diff[[r["episode"]==ep for r in wr]].mean() for ep in eps])
    for ep,d in zip(eps,means):byrecord.setdefault(ep,{"windows":int(windows[eps.index(ep)])})[kind+"_minus_relation"]=float(d)
    bd=means[boot]; bw=windows[boot]
    bs_macro=bd.mean(1);bs_micro=(bd*bw).sum(1)/bw.sum(1)
    sign=np.array(list(itertools.product((-1,1),repeat=len(eps))))
    signs=(sign*means).mean(1)
    pval=float((np.abs(signs)>=abs(means.mean())-1e-15).mean())
    comparisons[kind]={"gain_mae_micro":float(diff.mean()),"gain_mae_macro":float(means.mean()),"relative_micro_reduction":float(1-rel.mean()/base.mean()),"bootstrap95_macro":np.quantile(bs_macro,[.025,.975]).tolist(),"bootstrap95_micro":np.quantile(bs_micro,[.025,.975]).tolist(),"episodes_better":int((means>0).sum()),"episodes":len(eps),"descriptive_signflip_two_sided":pval,"windows_better_mean_seed_prediction_error":int((diff>0).sum()),"n_windows":len(wr)}
per_seed={}
for seed in seeds:
    a=metrics[f"{seed}_relation_original"]
    per_seed[str(seed)]={"relation_mae":a["mae"],"relation_macro_mae":a["macro_mae"],"comparators":{}}
    for mode in ("raw","nuisance"):
        b=metrics[f"{seed}_{mode}_original"]
        per_seed[str(seed)]["comparators"][mode]={"mae":b["mae"],"macro_mae":b["macro_mae"],"gain_mae":b["mae"]-a["mae"],"relative_reduction":1-a["mae"]/b["mae"],"recording_gains":{ep:b["by_episode"][ep]["mae"]-a["by_episode"][ep]["mae"] for ep in eps}}
result={"artifact_sha256":digest,"bytes":zpath.stat().st_size,"manifest_entries_verified":len(manifest),"arithmetic_checks":checks,"episodes":eps,"window_counts":{s:len(read(out/(s+"_windows.json"))["rows"]) for s in ("fit","cal","dev")},"selected_epochs":{k:v["epoch"] for k,v in frozen["models"].items()},"per_seed":per_seed,"comparisons_mean_across_three_seeds":comparisons,"by_recording":byrecord,"scope":"post hoc descriptive paired analysis of artificial occlusion; reused DEV, seven recordings, no independent signer or semantics inference","uncertainty":{"seed":432205,"draws":50000,"unit":"recording cluster, three trained seeds held fixed; paired mean errors, no new selection","limitation":"seven records and historical reused DEV; not a population guarantee or preregistered confirmatory test"}}
(root/"artifact_audit.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))

