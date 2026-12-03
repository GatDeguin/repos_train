"""Read-only arithmetic/provenance audit. No model execution or data acquisition."""
import argparse, collections, hashlib, json, math, pathlib, struct, zipfile
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument("--zip",type=pathlib.Path,default=pathlib.Path(__file__).parent/"materialized/t49-unbounded-and-proxy-audit.zip")
parser.add_argument("--t43c",type=pathlib.Path,default=pathlib.Path("/workspace/scratch/a2269b678626/t43c_closed/artifact"))
args=parser.parse_args()
root=pathlib.Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
read=lambda p:json.loads(p.read_text())
checks=0
def check(c,message):
    global checks
    checks+=1
    if not bool(c):raise AssertionError(message)
def close(a,b,message,tol=1e-9):
    check(np.isclose(a,b,rtol=tol,atol=tol),message)
blob=args.zip.read_bytes()
check(sha(blob)=="eb7566d7e3d7cde28caf85d5fdabdfb6315cb306489b6d59747fb14f90428017","ZIP SHA")
check(len(blob)==4192122,"ZIP bytes")
out=root/"artifact";out.mkdir(exist_ok=True)
with zipfile.ZipFile(args.zip) as z:
    check(z.testzip() is None,"ZIP CRC")
    for n in z.namelist():
        q=pathlib.PurePosixPath(n);check(not q.is_absolute() and ".." not in q.parts,"ZIP path")
    z.extractall(out)
manifest_checks={}
for directory in ("audit_t49","audit_t49c"):
    p=out/directory;manifest=read(p/"SHA256SUMS.json")
    for name,d in manifest.items():check(sha((p/name).read_bytes())==d,"payload "+name)
    manifest_checks[directory]=len(manifest)
p=out/"audit_t49";r=read(p/"report.json");f=read(p/"frozen.json");protocol=read(p/"protocol.json")
check(sha((p/"protocol.json").read_bytes())==f["protocol_sha256"],"protocol freeze")
check(sha((p/"schedules.json").read_bytes())==f["schedule_sha256"],"schedule freeze")
episode_sets={};ids={}
for split in ("fit","cal","dev"):
    rows=[x for x in read(p/(split+"_acquisition.json")) if x["status"]=="admitted"]
    ids[split]={x["id"] for x in rows};episode_sets[split]={x["episode"] for x in rows}
    check(len(rows)==protocol["cohort"][split],"cohort count")
    check(len(episode_sets[split])==protocol["episodes"][split],"episode count")
for a,b in (("fit","cal"),("fit","dev"),("cal","dev")):
    check(not(ids[a]&ids[b]),"split ID separation");check(not(episode_sets[a]&episode_sets[b]),"recording separation")
parameters={}
for key,v in f["models"].items():
    best=min(v["history"],key=lambda h:h["cal_nll"])
    check(v["epoch"]==best["epoch"],"CAL selection "+key);close(v["cal_nll"],best["cal_nll"],"CAL NLL "+key)
    b=(p/(key+".safetensors")).read_bytes();check(sha(b)==v["sha256"],"weight hash")
    length=struct.unpack("<Q",b[:8])[0];header=json.loads(b[8:8+length])
    n=sum(math.prod(t["shape"]) for name,t in header.items() if name!="__metadata__")
    check(n==v["trainable_parameters"],"trainable parameter count")
    parameters[key]=n
for seed in protocol["seeds"]:
    check(f["models"][f"{seed}_visual_ce"]["initial_state_sha256"]==f["models"][f"{seed}_nuisance_ce"]["initial_state_sha256"],"matched initialization")
check(len(set(parameters.values()))==1,"matched capacity")
gsummary={};genrows={};reference=None;matrix_count=0
for key,v in r["results"].items():
    g=v["generation"];rr=g["rows"];by={x["id"]:x for x in rr};genrows[key]=by
    check(len(rr)==g["clips"]==238,"generation count")
    check(set(by)==ids["dev"],"generation source IDs")
    cur={x["id"]:(x["ref_sha256"],x["ref_words"]) for x in rr}
    if reference is None:reference=cur
    check(cur==reference,"identical references across arms")
    den=sum(x["ref_words"] for x in rr);ed=sum(x["edit"] for x in rr)
    check(den==3627,"WER denominator")
    close(ed/den,g["wer"],"WER arithmetic")
    for field in ("exact","eos"):check(sum(x[field] for x in rr)==g[field],field+" arithmetic")
    check(len({x["pred_sha256"] for x in rr})==g["distinct_predictions"],"distinct prediction hashes")
    for x in rr:check(x["exact"]==(x["pred_sha256"]==x["ref_sha256"]),"exact/hash agreement")
    for ep,stat in g["by_episode"].items():
        sub=[x for x in rr if x["episode"]==ep]
        check(len(sub)==stat["clips"],"episode generation count")
        close(sum(x["edit"] for x in sub)/sum(x["ref_words"] for x in sub),stat["wer"],"episode WER")
        for field in ("exact","eos","generated_words"):check(sum(x[field] for x in sub)==stat[field],"episode "+field)
    close(np.mean([s["wer"] for s in g["by_episode"].values()]),g["macro_wer"],"macro WER")
    gs={k:g[k] for k in ("clips","wer","macro_wer","bleu4","chrfpp","cer","distinct_predictions","exact","eos","sys_len","ref_len")}
    gs.update(word_edits=ed,reference_words=den,generated_words=sum(x["generated_words"] for x in rr))
    if "matrices" in v:
        a=np.array(v["matrices"],dtype=float);check(a.shape==(119,2,2),"matrix denominator")
        aa,bb,cc,dd=a[:,0,0],a[:,0,1],a[:,1,0],a[:,1,1];j=aa+dd-bb-cc
        mm={"strict":int((np.minimum(aa,dd)>np.maximum(bb,cc)+1e-6).sum()),"assigned":int((j>1e-6).sum()),"ties":int((np.abs(j)<=1e-6).sum()),"correct_diagonal_nll":float(-(aa+dd).mean()/2),"mean_joint":float(j.mean())}
        for k,x in mm.items():close(x,v["association"][k],"matrix "+k)
        gs["association"]=mm;matrix_count+=len(a)
    gsummary[key]=gs
# Paired descriptive recording bootstrap. Positive WER delta means visual is worse.
eps=sorted(episode_sets["dev"]);seeds=protocol["seeds"];rng=np.random.default_rng(501203)
bootstrap=rng.integers(0,len(eps),(50000,len(eps)))
paired={}
for seed in seeds:
    a=genrows[f"{seed}_visual_ce_original"];b=genrows[f"{seed}_nuisance_ce_zero"]
    paired[str(seed)]={}
    for ep in eps:
        ii=[i for i,x in a.items() if x["episode"]==ep]
        den=sum(a[i]["ref_words"] for i in ii);delta=sum(a[i]["edit"]-b[i]["edit"] for i in ii)
        paired[str(seed)][ep]={"clips":len(ii),"ref_words":den,"visual_minus_nuisance_edits":delta,"visual_minus_nuisance_wer":delta/den}
mean_ed=np.array([np.mean([paired[str(s)][ep]["visual_minus_nuisance_edits"] for s in seeds]) for ep in eps])
word_den=np.array([paired[str(seeds[0])][ep]["ref_words"] for ep in eps])
rate=mean_ed/word_den
boot_micro=mean_ed[bootstrap].sum(1)/word_den[bootstrap].sum(1)
boot_macro=rate[bootstrap].mean(1)
wer_compare={"visual_minus_nuisance_wer":float(mean_ed.sum()/word_den.sum()),"macro_delta":float(rate.mean()),"bootstrap95_micro":np.quantile(boot_micro,[.025,.975]).tolist(),"bootstrap95_macro":np.quantile(boot_macro,[.025,.975]).tolist(),"recordings_visual_worse":int((rate>0).sum()),"recordings":len(eps),"per_seed_by_recording":paired,"method":"Post hoc paired recording bootstrap, 50000 draws seed501203, 7 historical recording clusters; two trained seeds held fixed. Positive delta is worse. Not blind or signer population inference."}
prediction_changes={}
for seed in seeds:
    base=genrows[f"{seed}_visual_ce_original"];prediction_changes[str(seed)]={}
    for kind in ("zero","static","shuffle","reverse","without_prior"):
        other=genrows[f"{seed}_visual_ce_{kind}"]
        prediction_changes[str(seed)][kind]=sum(base[i]["pred_sha256"]!=other[i]["pred_sha256"] for i in base)
# Anatomical-proxy audit arithmetic and original-recording comparisons.
pc=out/"audit_t49c";cr=read(pc/"report.json");cp=read(pc/"protocol.json");mask=read(pc/"mask_audit.json")
wr=read(pc/"dev_before_windows.json")["rows"];check(len(wr)==826,"proxy window count")
digits=np.array([x["digit"] for x in wr]);no_proxy=np.isin(digits,[2,3,7,8]);check(int(no_proxy.sum())==296,"negative-control window count")
ceps=sorted({x["episode"] for x in wr});check(len(ceps)==7,"proxy recording count")
for policy,m in mask.items():
    rr=m["per_window"];check(len(rr)==826,"mask receipts")
    check(sum(bool(x["proxy_indices"]) for x in rr)==m["windows_with_proxy_channel"],"proxy eligible count")
    check(sum(x["mask_changed"] for x in rr)==m["windows_mask_changed"],"mask changed count")
    check(sum(x["observed_proxy_steps_removed"] for x in rr)==m["observed_proxy_steps_removed"],"removed steps")
for key,v in cr["metrics"].items():
    errors=np.array(cr["window_errors"][key]["mae"])
    check(len(errors)==826,"proxy per-window errors");close(errors.mean(),v["mae"],"proxy MAE")
    for ep,g in v["by_recording"].items():
        ix=np.array([x["episode"]==ep for x in wr]);check(int(ix.sum())==g["windows"],"proxy recording count");close(errors[ix].mean(),g["mae"],"proxy recording MAE")
    for d,g in v["by_digit"].items():
        ix=digits==int(d);check(int(ix.sum())==g["windows"],"digit count");close(errors[ix].mean(),g["mae"],"digit MAE")
for seed in cp["seeds"]:
    for mode in ("relation","raw","nuisance"):
        a=np.array(cr["window_errors"][f"{seed}_{mode}_before"]["mae"]);b=np.array(cr["window_errors"][f"{seed}_{mode}_target_homologue"]["mae"])
        check(np.array_equal(a[no_proxy],b[no_proxy]),"unchanged middle/ring")
proxy_summary={};proxy_comparisons={}
for mode in ("relation","raw","nuisance"):
    for policy in ("before","target_homologue","same_hand_all"):
        key=mode+"_"+policy
        er=np.mean([cr["window_errors"][f"{s}_{mode}_{policy}"]["mae"] for s in cp["seeds"]],axis=0)
        base=np.mean([cr["window_errors"][f"{s}_{mode}_before"]["mae"] for s in cp["seeds"]],axis=0)
        close(er.mean(),cr["aggregated"][key]["mae"],"aggregate proxy MAE")
        close((er-base).mean(),cr["aggregated"][key]["delta_mae_vs_before"],"proxy delta")
        proxy_summary[key]={"mae":float(er.mean()),"delta_vs_before":float((er-base).mean()),"relative_delta_vs_before":float(er.mean()/base.mean()-1)}
for policy in ("before","target_homologue","same_hand_all"):
    a=np.mean([cr["window_errors"][f"{s}_relation_{policy}"]["mae"] for s in cp["seeds"]],axis=0)
    proxy_comparisons[policy]={}
    for cmp in ("raw","nuisance"):
        b=np.mean([cr["window_errors"][f"{s}_{cmp}_{policy}"]["mae"] for s in cp["seeds"]],axis=0)
        delta=b-a
        record=np.array([delta[[x["episode"]==ep for x in wr]].mean() for ep in ceps])
        close(delta.mean(),cr["contrasts"][policy][cmp]["all"]["comparator_minus_relation_mae"],"proxy comparator delta")
        proxy_comparisons[policy][cmp]={"mean_gain":float(delta.mean()),"relative_reduction":float(1-a.mean()/b.mean()),"recordings_better":int((record>0).sum()),"recordings":len(ceps),"recording_gains":dict(zip(ceps,record.tolist()))}
old_compare=None
if (args.t43c/"report.json").is_file():
    oldr=read(args.t43c/"report.json");oldm=read(args.t43c/"SHA256SUMS.json")
    check(sha((args.t43c/"report.json").read_bytes())==oldm["report.json"],"old T43 report hash")
    drift=[]
    for seed in cp["seeds"]:
        for mode in ("relation","raw","nuisance"):
            before=np.array(cr["window_errors"][f"{seed}_{mode}_before"]["mae"]);old=np.array(oldr["window_errors"][f"{seed}_{mode}_original"]["mae"])
            check(np.allclose(before,old,atol=1e-5,rtol=1e-5),"before drift vs original")
            drift.append(float(np.abs(before-old).max()))
    old_compare={"max_mae_difference":max(drift),"comparisons":9*826,"parent_report_sha256":oldm["report.json"]}
for file,digest_key in (("tools/t49c_proxy_audit.py","audit_source_sha256"),("tools/t43c_native.py","native_source_sha256")):
    check(sha((root/"source"/file).read_bytes())==cp[digest_key],"proxy source hash")
result={"producer_commit":"e913d90a6b88d175428322f7b434ca5724f39172","run_id":47027163645,"artifact_id":15683015974,"artifact_sha256":sha(blob),"artifact_bytes":len(blob),"payload_hashes_verified":manifest_checks,"checks_passed":checks,"generated_rows_audited":sum(len(v) for v in genrows.values()),"matrices_audited":matrix_count,"trainable_parameters":parameters,"frozen":f["models"],"generation":gsummary,"prediction_changes_vs_original":prediction_changes,"interventions_reported":r["interventions"],"paired_wer":wer_compare,"proxy":{"rows":826,"recordings":7,"mask_audit":{k:{a:b for a,b in v.items() if a!="per_window"} for k,v in mask.items()},"summary":proxy_summary,"comparisons":proxy_comparisons,"original_t43_comparison":old_compare,"producer_verification":cr["verification"]},"limits":"No model reinference in this audit. WER arithmetic uses stored edit counts; complete references/hypotheses and CER/chrF sufficient statistics absent, so cannot independently re-tokenize or audit facts. Two seeds and reused historical DEV; no TEST, no new signers, no physical camera. No semantic improvement/promotion."}
(root/"AUDIT_RESULTS.json").write_text(json.dumps(result,indent=2))
print(json.dumps({"checks_passed":checks,"payload_hashes_verified":manifest_checks,"generated_rows_audited":result["generated_rows_audited"],"matrices_audited":matrix_count,"parameters":parameters,"generation":{k:v for k,v in gsummary.items() if k.endswith("_original") or "_nuisance_" in k or k=="t42_language"},"paired_wer":{k:v for k,v in wer_compare.items() if k!="per_seed_by_recording"},"prediction_changes":prediction_changes,"proxy_summary":proxy_summary,"old_compare":old_compare},indent=2))

