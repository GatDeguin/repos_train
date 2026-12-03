"""T48/T49R independent recovery and arithmetic audit, no fitting/inference/data downloads."""
import collections,hashlib,importlib.util,io,json,math,pathlib,re,struct,sys,unittest
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
ART=ROOT/"artifact"
checks=[]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(name,ok):
    if not ok:raise AssertionError(name)
    checks.append(name)
def canon(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(",",":")).encode()).hexdigest()
for r in read(ROOT/"source_registry.json"):
    p=ROOT/r["name"];b=p.read_bytes()
    check("source_sha:"+r["name"],hashlib.sha256(b).hexdigest()==r["sha256"])
    if r["blob_sha"]:check("source_git_blob:"+r["name"],hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==r["blob_sha"])
    if p.suffix==".py":compile(b,p.name,"exec")
check("artifact_archive_sha",sha(ROOT/"T49R_recovered.zip")=="46c6c0c31af9c49a351c54cbc2e0a340b52cad67dc42e3c3fbc6be9ab7d12073")
manifest=read(ART/"SHA256SUMS.json")
for name,h in manifest.items():check("artifact:"+name,sha(ART/name)==h)
check("artifact_complete_members",set(manifest)=={p.name for p in ART.iterdir() if p.name!="SHA256SUMS.json"})
pr=read(ART/"protocol.json");fr=read(ART/"frozen.json");sm=read(ART/"summary.json")
check("protocol_parent_hash",sha(ART/"protocol.json")==fr["protocol_sha256"])
check("eight_trained_models",sm["models_trained"]==len(fr["models"])==8)
check("cohort_counts",tuple(pr[k] for k in ("fit","cal","dev"))==(1023,144,238))
check("closed_test",not pr["test_used"] and not fr["test_used"] and not sm["test_used"])
check("dev_reuse_disclosed",pr["dev_reused"])
receipts={s:read(ART/(s+"_acquisition.json")) for s in ("fit","cal","dev")}
ids={s:{r["id"] for r in rr} for s,rr in receipts.items()}
episodes={s:{r["episode"] for r in rr} for s,rr in receipts.items()}
for stage,rr in receipts.items():
    check(stage+":all_admitted",len(rr)==len(ids[stage])==pr[stage] and all(r["status"]=="admitted" for r in rr))
    check(stage+":source_hash_identity",all(r["sha256"]==r["expected_sha256"] for r in rr))
    check(stage+":recording_count",len(episodes[stage])==pr["recordings"][stage])
    check(stage+":split",all(r["split"]==("dev" if stage=="dev" else "train") for r in rr))
for a,b in (("fit","cal"),("fit","dev"),("cal","dev")):
    check(a+"/"+b+":no_id_overlap",not(ids[a]&ids[b]))
    check(a+"/"+b+":no_recording_overlap",not(episodes[a]&episodes[b]))
agenda=read(ART/"schedules.json")
for seed,v in agenda.items():
    check(seed+":agenda_hash",canon(v)==pr["agenda_sha256"][seed])
    check(seed+":four_epochs",len(v)==4)
    for ep,groups in enumerate(v):
        flattened=sum(groups,[])
        check(seed+":"+str(ep)+":fit_exact",len(flattened)==1023 and set(flattened)==ids["fit"])
        check(seed+":"+str(ep)+":batches",len(groups)==43 and all(len(x)<=24 for x in groups))
def weights(path):
    raw=path.read_bytes();n=struct.unpack("<Q",raw[:8])[0];head=json.loads(raw[8:8+n]);out={}
    for k,x in head.items():
        if k=="__metadata__":continue
        check(path.name+":"+k+":dtype",x["dtype"]=="F32")
        a,b=x["data_offsets"]
        tensor=np.frombuffer(raw[8+n+a:8+n+b],dtype="<f4").reshape(x["shape"])
        check(path.name+":"+k+":finite",bool(np.isfinite(tensor).all()))
        out[k]=tensor
    return head.get("__metadata__",{}),out
for label,f in fr["models"].items():
    check(label+":weight_hash",sha(ART/(label+".safetensors"))==f["sha256"])
    check(label+":initial_hash",sha(ART/f"initial_{f['seed']}.safetensors")==f["initial_sha256"])
    check(label+":cal_selection",f["selected_epoch"]==min(f["history"],key=lambda h:(h["cal_token_nll"],h["epoch"]))["epoch"])
    check(label+":epochs_updates",len(f["history"])==4 and f["updates"]==172)
    meta,ww=weights(ART/(label+".safetensors"))
    check(label+":metadata_cap",float(meta["cap"])==f["cap"])
    check(label+":parameter_count",sum(x.size for x in ww.values())==f["trainable_parameters"]==205824)
    check(label+":no_lm_weights",not any(n.startswith("lm.") for n in ww))
    first,second=f["initial_gradients"]
    check(label+":initial_output_only",first["norms"]["out.weight"]>0 and all(v==0 for k,v in first["norms"].items() if k!="out.weight"))
    check(label+":connected_source",second["norms"]["src.weight"]>0 and second["norms"]["temporal.weight"]>0)
    check(label+":reload_reported_exact",f["reload_exact"])
for seed in pr["seeds"]:weights(ART/f"initial_{seed}.safetensors")
events={}
for experiment in ("T48","T49R"):
    ev=[]
    for line in (ROOT/(experiment+"_log.log")).read_text().splitlines():
        m=re.search(r"\b("+experiment+r"_[A-Z_]+) (\{.*\})",line)
        if m:ev.append({"tag":m.group(1),"value":json.loads(m.group(2))})
    events[experiment]=ev
    check(experiment+":complete_logged",any(x["tag"]==experiment+"_COMPLETE" for x in ev))
(ROOT/"parsed_events.json").write_text(json.dumps(events,indent=2))
models=fr["models"]
check("freeze_logs_before_dev",max(i for i,x in enumerate(events["T49R"]) if x["tag"]=="T49R_FROZEN_MODEL")<min(i for i,x in enumerate(events["T49R"]) if x["tag"]=="T49R_DEV"))
dev_episode={r["id"]:r["episode"] for r in receipts["dev"]}
originals={label:read(ART/(label+"_original.json")) for label in models}
reference={r["id"]:r["ref_sha256"] for r in read(ART/"t42_language.json")["rows"]}
generation_files=[]
total_rows=0
for p in sorted(ART.glob("*.json")):
    obj=read(p)
    if not isinstance(obj,dict) or not {"summary","rows","by_episode"}<=obj.keys():continue
    generation_files.append(p.name);rows=obj["rows"];summary=obj["summary"];total_rows+=len(rows)
    check(p.name+":cohort",len(rows)==238 and {r["id"] for r in rows}==ids["dev"])
    check(p.name+":reference_hashes",all(r["ref_sha256"]==reference[r["id"]] for r in rows))
    edits=sum(r["edit"] for r in rows);words=sum(r["ref_words"] for r in rows)
    check(p.name+":word_denominator",words==3627)
    check(p.name+":wer",abs(summary["wer"]-edits/words)<1e-14)
    check(p.name+":distinct_predictions",summary["distinct_predictions"]==len({r["pred_sha256"] for r in rows}))
    check(p.name+":eos",summary["eos"]==sum(r["eos"] for r in rows))
    check(p.name+":exact",summary["exact"]==sum(r["exact"] for r in rows))
    check(p.name+":exact_hashes",all(r["exact"]==(r["pred_sha256"]==r["ref_sha256"]) for r in rows))
    for ep,metrics in obj["by_episode"].items():
        rr=[r for r in rows if dev_episode[r["id"]]==ep]
        check(p.name+":"+ep+":counts",metrics["clips"]==len(rr))
        check(p.name+":"+ep+":wer",abs(metrics["wer"]-sum(r["edit"] for r in rr)/sum(r["ref_words"] for r in rr))<1e-14)
    if "predictions_changed_from_original" in summary:
        label=next(m for m in models if p.name.startswith(m+"_"))
        ori={r["id"]:r["pred_sha256"] for r in originals[label]["rows"]}
        check(p.name+":changed_predictions",summary["predictions_changed_from_original"]==sum(r["pred_sha256"]!=ori[r["id"]] for r in rows))
check("generation_files33",len(generation_files)==33)
for label,original in originals.items():check(label+":summary_agreement",original["summary"]==sm["models"][label])
partners=read(ART/"wrong_clip_pairs.json")
check("wrongclip_plan_hash",canon(partners["partners"])==partners["sha256"])
check("wrongclip_same_recording",all(i!=j and dev_episode[i]==dev_episode[j] for i,j in partners["partners"].items()))
for p in ART.glob("*_wrong_clip_nll.json"):
    r=read(p);rr=r["rows"]
    check(p.name+":cohort",len(rr)==238 and {x["id"] for x in rr}==ids["dev"])
    check(p.name+":margins",all(abs(x["margin"]-(x["wrong_token_nll"]-x["correct_token_nll"]))<1e-14 for x in rr))
    check(p.name+":mean",abs(r["mean_margin"]-sum(x["margin"] for x in rr)/len(rr))<1e-14)
    check(p.name+":better",r["correct_better"]==sum(x["margin"]>1e-6 for x in rr))
t48={e["value"]["split"]:e["value"] for e in events["T48"] if e["tag"]=="T48_RESULT"}
for stage,r in t48.items():
    check("T48:"+stage+":counts",r["clips"]==(1023 if stage=="fit" else 144))
    counts=[x["impossible_sequences"] for k,x in sorted(r["caps"].items(),key=lambda x:float(x[0]))]
    check("T48:"+stage+":monotonic",counts==sorted(counts,reverse=True))
    check("T48:"+stage+":cap8_no_local_barrier",r["caps"]["8.0"]["impossible_tokens"]==r["caps"]["8.0"]["impossible_sequences"]==0)
# Execute the exact seven scalar contract tests, without importing Torch/network code.
s=importlib.util.spec_from_file_location("t49_cap_rules",ROOT/"T49R_rules.py")
module=importlib.util.module_from_spec(s);s.loader.exec_module(module);sys.modules["t49_cap_rules"]=module
s=importlib.util.spec_from_file_location("test_t49_cap_rules",ROOT/"T49R_tests.py")
tests=importlib.util.module_from_spec(s);s.loader.exec_module(tests)
stream=io.StringIO();test=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(tests))
check("seven_scalar_contract_tests",test.wasSuccessful() and test.testsRun==7)
(ROOT/"scalar_contract_tests.log").write_text(stream.getvalue())
deltas={}
for seed in pr["seeds"]:
    a=originals[f"s{seed}_visual_cap2"];b=originals[f"s{seed}_visual_cap8"]
    aa={r["id"]:r for r in a["rows"]};bb={r["id"]:r for r in b["rows"]}
    deltas[str(seed)]={"wer_delta":b["summary"]["wer"]-a["summary"]["wer"],"additional_word_errors":sum(bb[i]["edit"]-aa[i]["edit"] for i in aa),
      "chrfpp_delta":b["summary"]["chrfpp"]-a["summary"]["chrfpp"],
      "predictions_changed":sum(aa[i]["pred_sha256"]!=bb[i]["pred_sha256"] for i in aa),
      "per_recording":{ep:{"wer_delta":b["by_episode"][ep]["wer"]-a["by_episode"][ep]["wer"],"chrfpp_delta":b["by_episode"][ep]["chrfpp"]-a["by_episode"][ep]["chrfpp"]} for ep in a["by_episode"]}}
out={"status":"pass","checks_passed":len(checks),"checks":checks,"artifact_members_verified":len(manifest),"generation_reports_audited":len(generation_files),"generation_rows_audited":total_rows,
     "scalar_tests":7,"T48":t48,"T49R_originals":{k:v["summary"] for k,v in originals.items()},"cap8_minus_cap2_visual":deltas,
     "weights_recovered":8,"initial_states_recovered":2,"parent_LM_and_tokenizer_in_artifact":False,
     "parent_required":{"lm_sha256":pr["parent_lm_sha256"],"tokenizer_sha256":pr["parent_tokenizer_sha256"]},
     "limits":["No new inference, source acquisition or training.","WER, EOS, exact hashes, prediction counts/changes, selected epochs and tensor integrity independently verified.",
               "CER/chrF++ cannot be recalculated from these receipts: character edits/lengths and n-gram sufficient statistics absent; literal text intentionally absent.",
               "T49R has no FIT free-generation or small-fit memorization test. Train loss is sequence-mean, CAL/T48 oracle loss token-weighted; do not compare numerically as one objective.",
               "Test closed; DEV reused. No semantic-fact annotations, BERTScore or end-to-end camera timing.",
               "Residual checkpoints need frozen T42 language model, tokenizer and parent source chain."] }
(ROOT/"audit_results.json").write_text(json.dumps(out,indent=2,allow_nan=False))
print(json.dumps({k:v for k,v in out.items() if k in ("status","checks_passed","artifact_members_verified","generation_reports_audited","generation_rows_audited","scalar_tests","weights_recovered","initial_states_recovered","cap8_minus_cap2_visual")},indent=2))

