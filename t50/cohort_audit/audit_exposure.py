"""Audit pinned LSA-T exposure from recorded metadata only; no text/pose acquisition.

Known exposure is a lower bound. Missing receipts never certify blindness.
The complete catalog has only metadata, including empty signer fields.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import zipfile

REV = "2d50746aac2d6640a5d955e26264424b93401a28"
ANNOT_SHA = "4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"


def sha(data): return hashlib.sha256(data).hexdigest()
def read(path): return json.loads(path.read_text(encoding="utf-8"))
def dump(path, obj): path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    a = p.parse_args(); root=a.workspace.resolve(); out=a.out.resolve(); inp=out/"input"
    receipts=read(inp/"source_receipts.json")
    for r in receipts["local_snapshots"]:
        assert sha((inp/r["copy"]).read_bytes())==r["sha256"]
    t31source=(inp/"t31_units.py").read_bytes()
    assert sha(t31source)==receipts["t31_source"]["sha256"]
    assert hashlib.sha1(b"blob "+str(len(t31source)).encode()+b"\0"+t31source).hexdigest()==receipts["t31_source"]["git_blob_sha1"]
    raw=(inp/"catalog_lsat.json").read_bytes(); cat=json.loads(raw)
    assert sha(raw)==receipts["catalog"]["sha256"]
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==receipts["catalog"]["git_blob_sha1"]
    assert cat["revision"]==REV and cat["source_annotation_sha256"]==ANNOT_SHA
    rows=cat["rows"]; by={r["id"]:r for r in rows}; assert len(by)==len(rows)==8459
    assert not any("text" in r or "caption" in r for r in rows)
    assert collections.Counter(r["split"] for r in rows)=={"train":6747,"dev":898,"test":814}
    split_ids={s:{r["id"] for r in rows if r["split"]==s} for s in ("train","dev","test")}
    split_eps={s:{by[i]["video_ref"] for i in ids} for s,ids in split_ids.items()}
    assert all(not(split_eps[s]&split_eps[t]) for s in split_eps for t in split_eps if s<t)
    assert all("" not in v for v in split_eps.values())
    evidence={}; stages={}; integrity=[]

    def add(stage, part, record_list):
        key=stage+"/"+part
        state={"requested":set(),"source_observed":set(),"admitted":set()}
        for r in record_list:
            if "members" in r:
                ids={x["id"] for x in r["members"]}
                observed={x["id"] for x in r.get("files",[]) if x.get("sha256") or x.get("source_sha256")}
                admitted=ids if r.get("status")=="admitted" else set()
            else:
                ids={r["id"]}
                observed=ids if r.get("sha256") or r.get("source_sha256") else set()
                admitted=ids if r.get("status")=="admitted" or (stage.startswith("bridge") and "error" not in r) else set()
            assert ids<=by.keys(),key
            assert not ids&split_ids["test"], "TEST acquisition receipt unexpectedly present"
            for label,values in (("requested",ids),("source_observed",observed),("admitted",admitted)):
                state[label]|=values
            for ident in ids:
                ep=by[ident]["video_ref"]
                if r.get("episode"):assert r["episode"]==ep
                rec=evidence.setdefault(ident,{"requested_by":[],"source_observed_by":[],"admitted_by":[],"training_admitted_by":[]})
                rec["requested_by"].append(key)
                if ident in observed:rec["source_observed_by"].append(key)
                if ident in admitted:
                    rec["admitted_by"].append(key)
                    if part=="fit":rec["training_admitted_by"].append(key)
        stages[key]=state

    for r in receipts["artifacts"]:
        path=inp/r["file"]; data=path.read_bytes();assert sha(data)==r["sha256"]
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            hashes=json.loads(z.read("SHA256SUMS.json")) if "SHA256SUMS.json" in z.namelist() else None
            if hashes:assert all(sha(z.read(n))==h for n,h in hashes.items())
            if "frozen.json" in z.namelist():
                frozen=json.loads(z.read("frozen.json"));assert sha(z.read("protocol.json"))==frozen["protocol_sha256"]
                if r["stage"]=="t41":assert sha(z.read("cohort.json"))==frozen["cohort_sha256"]
            for name in z.namelist():
                if name.endswith("_acquisition.json"):
                    add(r["stage"],name.removesuffix("_acquisition.json"),json.loads(z.read(name)))
                elif name=="lsat_pose_bridge_audit.json":
                    add(r["stage"],"inspection",json.loads(z.read(name))["rows"])
            integrity.append({"stage":r["stage"],"archive_sha256":sha(data),"crc":"pass",
                              "internal_hash_manifest_entries_verified":len(hashes) if hashes else None,
                              "note":"No internal manifest in original artifact" if not hashes else None})
    p42=inp/"t42_frozen"
    hashes42=read(p42/"SHA256SUMS.json")
    for part in ("fit","cal","dev"):
        path=p42/(part+"_acquisition.json");assert sha(path.read_bytes())==hashes42[path.name]
        records=read(path);add("t42",part,records)
        # T46 source explicitly reacquires exact T42 receipts and freezes independently.
        add("t46_exact_t42_receipts",part,records)
    p43=inp/"t43c"; hashes43=read(p43/"SHA256SUMS.json")
    for part in ("fit","cal","dev"):
        path=p43/(part+"_acquisition.json");assert sha(path.read_bytes())==hashes43[path.name]
        add("t43c",part,read(path))
    source43=(inp/"sources/t43c_native.py").read_bytes()
    source46=(inp/"sources/t46_residual.py").read_bytes()
    assert 'for s in ("fit","cal","dev")' in source46.decode()
    assert 'assert list(map(len,(expected["fit"],expected["cal"],expected["dev"])))==[1023,144,238]' in source46.decode()
    # Alias provenance is explicit; it does not pretend independently exported T46 receipts exist.
    stage_summary={}
    for key,state in stages.items():
        stage_summary[key]={}
        for label,ids in state.items():
            stage_summary[key][label+"_clips"]=len(ids)
            stage_summary[key][label+"_recordings"]=len({by[i]["video_ref"] for i in ids})
    observed={i for i,v in evidence.items() if v["source_observed_by"]}
    admitted={i for i,v in evidence.items() if v["admitted_by"]}
    trained={i for i,v in evidence.items() if v["training_admitted_by"]}
    requested=set(evidence)
    missing=split_ids["train"]-observed
    eps_observed={by[i]["video_ref"] for i in observed if by[i]["split"]=="train"}
    eps_trained={by[i]["video_ref"] for i in trained if by[i]["split"]=="train"}
    untouched_train_eps=split_eps["train"]-eps_observed
    assert not untouched_train_eps, "observed evidence changed: investigate before proposing reserve"
    # Recovery priority is a transport-only failure, not model quality or held-out metrics.
    t31fit=read(inp/"t31/fit_acquisition.json")
    transport=[r for r in t31fit if r.get("status")!="admitted" and "HTTP Error 429" in r.get("error","")]
    low_support=[r for r in t31fit if r.get("status")!="admitted" and "insufficient manual support" in r.get("error","")]
    transport_ids={r["id"] for r in transport}
    ep_transport=collections.Counter(r["episode"] for r in transport)
    t41fit=stages["t41/fit"]["admitted"]
    t31admitted=stages["t31/fit"]["admitted"]
    cal_eps=set(read(inp/"t31/protocol.json")["calibration_episodes"])
    assert len(cal_eps)==6
    fit_catalog={i for i in split_ids["train"] if by[i]["video_ref"] not in cal_eps}
    cal_catalog=split_ids["train"]-fit_catalog
    missing_fit=fit_catalog-observed
    model_specific_unseen_eps=split_eps["train"]-{by[i]["video_ref"] for k in ("t42/fit","t42/cal") for i in stages[k]["admitted"]}
    replication_ids={i for i in split_ids["train"] if by[i]["video_ref"] in model_specific_unseen_eps}
    replication={
        "name":"historical_recording_replication_only", "status":"proposed, not acquired or evaluated in this audit",
        "recordings":sorted(model_specific_unseen_eps),"ids":sorted(replication_ids),"count":len(replication_ids),
        "project_blind":False,"new_signers":False,"geometry_seen_before":True,
        "eligible_parent_families":"Only states whose entire weight/tokenizer/scaler lineage proves no training on these recordings, such as exact T42/T46; verify later T49 lineage separately.",
        "incompatible_parent_families":"T30 weights and any descendants or statistics fitted on its relevant clips; T31/T34 warm-start lineage must be audited, not assumed independent.",
        "rule":"Freeze model/checkpoint/policy on existing FIT/CAL before any replay. Do not tune with this panel; report as reused project data and recording-held-out only for a verified model lineage.",
    }
    no_source_rows=[]
    for ident in sorted(missing):
        r=by[ident]
        no_source_rows.append({k:r[k] for k in ("id","split","video_ref","signer","start","end","fps","n_frames","pose_file","video_file")}|
                             {"historical_calibration_recording":r["video_ref"] in cal_eps,
                              "known_prior_request":ident in requested,"transport429_in_t31":ident in transport_ids,
                              "claim":"No source receipt in audited inputs; history incomplete, not certified unseen"})
    episode_table=[]
    for ep in sorted(split_eps["train"]):
        ids={i for i in split_ids["train"] if by[i]["video_ref"]==ep}
        episode_table.append({"recording":ep,"catalog_count":len(ids),"is_historical_calibration":ep in cal_eps,
                              "known_source_observed":len(ids&observed),"known_training_admitted":len(ids&trained),
                              "known_requested":len(ids&requested),"no_known_source_receipt":len(ids-observed),
                              "T31_transport429":len(ids&transport_ids),"T41_fit_admitted":len(ids&t41fit)})
    summary={
        "source_revision":REV,"annotation_sha256":ANNOT_SHA,"catalog_sha256":sha(raw),
        "catalog_counts":{s:len(v) for s,v in split_ids.items()},"catalog_recording_counts":{s:len(v) for s,v in split_eps.items()},
        "nonempty_signer_ids":sum(bool(r.get("signer")) for r in rows),
        "known_train_recordings_source_observed":len(eps_observed),"known_train_recordings_training_admitted":len(eps_trained),
        "untouched_train_recordings_in_audited_union":sorted(untouched_train_eps),
        "known_train_source_observed_clips":len(observed&split_ids["train"]),
        "known_train_training_admitted_clips":len(trained&split_ids["train"]),
        "train_no_known_source_receipt":len(missing),"fit_catalog_excluding_cal_recordings":len(fit_catalog),
        "historical_calibration_recordings":len(cal_eps),"cal_catalog_reserved_clips":len(cal_catalog),"fit_no_known_source_receipt":len(missing_fit),
        "T31":{"eligible_fit_requested":len(t31fit),"admitted":len(t31admitted),
               "transport429":len(transport),"low_manual_support":len(low_support),
               "transport429_by_recording":dict(ep_transport),"transport_ids_already_observed_elsewhere":len(transport_ids&observed),
               "transport_ids_without_any_source_receipt":len(transport_ids-observed),
               "T31_admitted_absent_T41_fit":len(t31admitted-t41fit)},
        "replication_proposal_recordings":len(model_specific_unseen_eps),"replication_proposal_clips":len(replication_ids),
        "new_blind_reserve_available_from_TRAIN_recordings":False,
        "new_TEST_geometry_or_text_downloaded":False,"new_TRAIN_geometry_or_text_downloaded":False,
        "stage_summary":stage_summary,"integrity":integrity,
        "verified_lineage_source_sha256":{"t43c_native.py":sha(source43),"t46_residual.py":sha(source46)},
        "exposure_history_complete":False,
        "limit":"Audited receipts are a lower bound; earlier runs and other workspaces may add exposure. All 51 TRAIN recordings already have source exposure: 45 have FIT admission and 6 are historical CAL recordings. This disproves an untouched TRAIN recording reserve in this pinned catalog; it does not certify any other ID as unseen.",
        "interpretation":"Recover data omitted by transport and broaden training while preserving historical CAL recordings. Do not turn previously failed downloads into claims of new signers or blind evidence.",
    }
    dump(out/"exposure_summary.json",summary)
    dump(out/"train_recording_exposure.json",episode_table)
    dump(out/"clip_exposure_ledger.json",{i:{"split":by[i]["split"],"recording":by[i]["video_ref"],**evidence[i]} for i in sorted(evidence)})
    dump(out/"train_without_known_source_receipt.json",no_source_rows)
    dump(out/"transport429_recovery_ids.json",{"source":"T31 fit acquisition, no new data accessed","ids":sorted(transport_ids),"count":len(transport_ids),"already_source_observed_elsewhere":sorted(transport_ids&observed),"without_source_receipt":sorted(transport_ids-observed),"cal_recording_overlap":sorted({by[i]["video_ref"] for i in transport_ids}&cal_eps)})
    dump(out/"replication_bank_proposal.json",replication)
    dump(out/"historical_calibration_recordings.json",{"recordings":sorted(cal_eps),"all_catalog_ids":sorted(cal_catalog),"count":len(cal_catalog),"rule":"Preserve entire recording exclusion from FIT; expansion of CAL requires a new declared calibration protocol, not backfill into training."})
    dump(out/"fit_catalog_acquisition_manifest.json",{"revision":REV,"catalog_sha256":sha(raw),"ids":sorted(fit_catalog),"count":len(fit_catalog),"existing_admitted_T41":len(t41fit),"no_known_source_receipt":len(missing_fit),"source_rows":[{k:by[i][k] for k in ("id","split","video_ref","start","end","fps","n_frames","pose_file")} for i in sorted(fit_catalog)],"policy":"Metadata manifest only. Acquire from pinned source with paced transport and record full denominator; distinguish transport failure from quality rejection. No acquisition executed."})
    dump(out/"cohort_deltas.json",{
        "T31_admitted_absent_T41_fit":sorted(t31admitted-t41fit),
        "T32_admitted_absent_T42_fit":sorted(stages["t32/fit"]["admitted"]-stages["t42/fit"]["admitted"]),
        "T42_fit_absent_T32_admitted":sorted(stages["t42/fit"]["admitted"]-stages["t32/fit"]["admitted"]),
        "T43C_fit_symmetric_difference_T42":sorted(stages["t43c/fit"]["admitted"]^stages["t42/fit"]["admitted"]),
        "meaning":"Cohort membership only. Absence from a later model is not absence from project exposure. Causes of the 16 T31-to-T41 exclusions are not inferred from IDs alone."
    })
    dev_without_episode_receipt=[]
    for ep in sorted(split_eps["dev"]-{by[i]["video_ref"] for i in observed&split_ids["dev"]}):
        ids=sorted(i for i in split_ids["dev"] if by[i]["video_ref"]==ep)
        dev_without_episode_receipt.append({"recording":ep,"ids":ids,"count":len(ids),
            "catalog_native_duration_seconds":{i:float(by[i]["n_frames"])/float(by[i]["fps"]) for i in ids},
            "blindness_certified":False,"reason":"No receipt in audited history; earlier runs are incomplete. A single recording cannot establish robust across-recording generalization."})
    dump(out/"dev_without_recording_receipt.json",dev_without_episode_receipt)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("stage_summary","integrity","verified_lineage_source_sha256")},sort_keys=True))


if __name__=="__main__":main()
