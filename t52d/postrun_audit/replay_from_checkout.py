"""Replay the immutable T52D auditor from a checkout and a private evidence ZIP.

Standard library only. No network, source corpus, arrays, captions or training.
The original auditor and its frozen hash manifest are never rewritten.
"""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile


EXPECTED_AUDIT_SHA = "5b0e2b83fb7523fd38fa2449156254dfd28054f31505afe72a6d7c8b1a1ddfce"
FROZEN_MANIFEST_SHA = "795d8d07a099ad1d2f2fa53283512c62b791c74b1eb386370b75b81e2d4d24ba"
PUBLIC_MAPPING = {
    "t50/active_t49/source/tools/lsat_pose_bridge.py": "tools/lsat_pose_bridge.py",
    "t50/active_t49/source/tools/t41_temporal_downloads.py": "tools/t41_temporal_downloads.py",
    "t50/active_t49/source/tools/train_data.py": "tools/train_data.py",
    "t50/cohort_audit/input/catalog_lsat.json": "docs/catalog/lsat.json",
    "t51/data_closure/T50D_DATA_STATE.json": "t51/data_closure/T50D_DATA_STATE.json",
    "t52d/repo_files/.github/workflows/t52d-fit-coverage.yml": ".github/workflows/t52d-fit-coverage.yml",
    "t52d/repo_files/tools/t52d_body_budget.py": "tools/t52d_body_budget.py",
    "t52d/repo_files/tools/t52d_excluded_t51_selection.json": "tools/t52d_excluded_t51_selection.json",
    "t52d/repo_files/tools/t52d_pending_fit_manifest.json": "tools/t52d_pending_fit_manifest.json",
    "t52d/repo_files/tools/t52d_recovery_plan.json": "tools/t52d_recovery_plan.json",
    "t52d/repo_files/tools/t52d_transport_recovery.py": "tools/t52d_transport_recovery.py",
}
PRIVATE_MAPPING = {
    "t50/cohort_audit/clip_exposure_ledger.json": "private_inputs/clip_exposure_ledger.json",
    "t50/transport_recovery/completed/receipts.json": "private_inputs/t50d_receipts.json",
}
EVIDENCE_SHA256 = {
    "job.log":"a22d9bcc46213dde75badfce1dd82e0eb01efa3f3817069d0cc6af4799f02acc",
    "run_final.json":"73a38ce6da59f172ca0ab69bdd9c9145918c3ca5a48bec7d04fe03b18104fa7a",
    "job_final.json":"61191892f63db347d814a04b02d748d53eea2adc2b5b0685fb133252736b6728",
    "artifact_listing.json":"fb09a9699b26ad536855bb4263ff01baa31a107d9af48b348e96cb4a9eb2b8d9",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked_bytes(path, expected):
    raw=path.read_bytes()
    if sha(raw)!=expected:
        raise ValueError("input hash differs from frozen contract: "+path.name)
    return raw


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout",type=pathlib.Path,required=True)
    parser.add_argument("--evidence",type=pathlib.Path,required=True)
    parser.add_argument("--out",type=pathlib.Path,required=True)
    args=parser.parse_args()
    if os.linesep!="\n":
        raise RuntimeError("byte-identical replay of the unchanged auditor requires LF-native Python, for example Linux/WSL")
    checkout,evidence,out=(p.resolve() for p in (args.checkout,args.evidence,args.out))
    if out.exists():
        raise ValueError("output directory must not exist")
    if not checkout.is_dir() or not evidence.is_dir():
        raise ValueError("checkout and extracted evidence directories are required")
    here=pathlib.Path(__file__).resolve().parent
    frozen_raw=checked_bytes(here/"FROZEN_AUDITOR_SHA256SUMS.json",FROZEN_MANIFEST_SHA)
    frozen=json.loads(frozen_raw)
    if set(frozen)!={"audit_completed_logs.py","audit_contract.json","pre_log_verification.json"}:
        raise ValueError("unexpected frozen auditor file set")
    for name,digest in frozen.items():
        checked_bytes(here/name,digest)
    contract=json.loads((here/"audit_contract.json").read_bytes())
    if (set(PUBLIC_MAPPING)&set(PRIVATE_MAPPING)
            or set(PUBLIC_MAPPING)|set(PRIVATE_MAPPING)!=set(contract["input_sha256"])):
        raise ValueError("explicit mapping does not cover the exact frozen input set")
    inputs=evidence/"inputs"
    input_hashes={name:sha(checked_bytes(inputs/name,digest)) for name,digest in EVIDENCE_SHA256.items()}
    copied=[]
    with tempfile.TemporaryDirectory(prefix="t52d_replay_workspace_") as temp:
        workspace=pathlib.Path(temp)
        for role,source_root,mapping in (("public_checkout",checkout,PUBLIC_MAPPING),("private_evidence",evidence,PRIVATE_MAPPING)):
            for target_rel,source_rel in mapping.items():
                expected=contract["input_sha256"][target_rel]
                raw=checked_bytes(source_root/source_rel,expected)
                target=workspace/target_rel
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(raw)
                if sha(target.read_bytes())!=expected:
                    raise ValueError("temporary workspace copy failed integrity check")
                copied.append({"role":role,"source":source_rel,"workspace_target":target_rel,
                               "bytes":len(raw),"sha256":expected})
        command=[sys.executable,str(here/"audit_completed_logs.py"),"--workspace",str(workspace),
                 "--plan",str(workspace/"t52d/repo_files/tools/t52d_recovery_plan.json"),
                 "--input-dir",str(inputs),"--out",str(out)]
        result=subprocess.run(command,check=False)
        if result.returncode:
            raise RuntimeError("frozen auditor returned a nonzero status")
        actual=sha((out/"audit_report.json").read_bytes())
        if actual!=EXPECTED_AUDIT_SHA:
            raise ValueError("replayed audit_report differs from the original audited result")
    if workspace.exists():
        raise RuntimeError("temporary replay workspace was not removed")
    receipt={"stage":"T52D_checkout_replay","adapter_sha256":sha(pathlib.Path(__file__).read_bytes()),
             "producer_commit":contract["producer_commit"],"producer_tree":contract["producer_tree"],
             "frozen_auditor_manifest_sha256":FROZEN_MANIFEST_SHA,
             "frozen_auditor_sha256":frozen["audit_completed_logs.py"],
             "frozen_contract_sha256":frozen["audit_contract.json"],
             "public_input_count":len(PUBLIC_MAPPING),"private_input_count":len(PRIVATE_MAPPING),
             "copied_inputs":copied,"normalized_evidence_sha256":input_hashes,
             "auditor_exit_code":result.returncode,"audit_report_sha256":actual,
             "original_audit_report_sha256":EXPECTED_AUDIT_SHA,"byte_identical_audit_report":True,
             "temporary_workspace_removed":True,"network_calls":0,
             "corpus_or_arrays_opened":False,"captions_opened":False,"training_or_inference":False,
             "checkout_identity_scope":"Explicit published inputs matched frozen content hashes; a .git directory is not required"}
    dump(out/"checkout_replay_receipt.json",receipt)
    print(json.dumps({k:receipt[k] for k in ("stage","audit_report_sha256","byte_identical_audit_report",
                                            "public_input_count","private_input_count","temporary_workspace_removed")},sort_keys=True))


if __name__=="__main__":
    main()
