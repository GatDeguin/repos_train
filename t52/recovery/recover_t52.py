"""Recover one private T52 log envelope and attest transport, never print text/key.

Run with the exact producer's tools directory on --tools-dir. A complete envelope
can contain a failed experiment; job status and T52's markers are checked separately.
"""
import argparse
import hashlib
import importlib
import io
import json
import pathlib
import sys
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def records(text, tag):
    out = []
    for line in text.splitlines():
        pos = line.find(tag + " ")
        if pos >= 0:
            out.append(json.loads(line[pos + len(tag) + 1:]))
    return out


def store_exact(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("refuse to overwrite a differing recovered file")
    else:
        path.write_bytes(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=pathlib.Path, required=True)
    ap.add_argument("--job-json", type=pathlib.Path, required=True)
    ap.add_argument("--tools-dir", type=pathlib.Path, required=True)
    ap.add_argument("--parent-tools-dir", type=pathlib.Path, required=True)
    ap.add_argument("--private-key", type=pathlib.Path, required=True)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    ap.add_argument("--producer-sha", required=True)
    ap.add_argument("--run-id", type=int, required=True)
    ap.add_argument("--job-id", type=int, required=True)
    ap.add_argument("--log-provenance", default="exact UTF-8 encoding of connector-returned text; original wire encoding not independently attested")
    args = ap.parse_args()
    sys.path[:0] = [str(args.tools_dir.resolve()), str(args.parent_tools_dir.resolve())]
    envelope = importlib.import_module("t52_private_envelope")
    rawlog = args.log.read_bytes()
    log = rawlog.decode("utf-8", errors="strict")
    if "\ufffd" in log:
        raise ValueError("replacement character in recovered log")
    jobs = json.loads(args.job_json.read_text())
    if "structuredContent" in jobs:
        jobs = jobs["structuredContent"]
    job = next(j for j in jobs["jobs"] if j["id"] == args.job_id)
    if job["run_id"] != args.run_id or job["status"] != "completed":
        raise ValueError("wrong or unfinished job")
    transfers = records(log, "T52_TRANSFER")
    completes = records(log, "T52_COMPLETE")
    failures = records(log, "T52_FAILURE")
    if len(transfers) != 1:
        raise ValueError("expected one private transfer")
    transfer = transfers[0]
    if transfer["status"] not in ("complete", "partial_failure"):
        raise ValueError("unrecognized experiment export status")
    is_complete = transfer["status"] == "complete"
    if is_complete:
        if len(completes) != 1 or failures or job["conclusion"] != "success":
            raise ValueError("complete transfer without complete successful experiment")
    elif completes:
        raise ValueError("partial export incorrectly marked complete")
    meta, chunks = envelope.parse_log(log)
    plaintext = envelope.unpack(meta, chunks, args.private_key.read_bytes())
    if transfer["artifact_sha256"] != digest(plaintext) or transfer["artifact_bytes"] != len(plaintext):
        raise ValueError("transfer and plaintext disagree")
    if is_complete and (completes[0]["artifact_sha256"] != digest(plaintext)
                        or completes[0]["artifact_bytes"] != len(plaintext)):
        raise ValueError("completion and plaintext disagree")
    with zipfile.ZipFile(io.BytesIO(plaintext)) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or any(pathlib.PurePosixPath(n).name != n for n in names):
            raise ValueError("duplicate or non-flat archive paths")
        if any(n.endswith((".npz", ".npy", ".pose", ".pem", ".mp4", ".avi")) for n in names):
            raise ValueError("unexpected source arrays, corpus media, or key in evidence")
        payload = {n: archive.read(n) for n in names}
    manifest = json.loads(payload["SHA256SUMS.json"])
    if set(manifest) != set(payload) - {"SHA256SUMS.json"}:
        raise ValueError("manifest membership mismatch")
    for name, expected in manifest.items():
        if digest(payload[name]) != expected:
            raise ValueError("payload digest mismatch")
    export = json.loads(payload["export_status.json"])
    if export["status"] != transfer["status"] or export["cache_exported"] is not False:
        raise ValueError("archive export status mismatch")
    if "protocol.json" in payload:
        protocol = json.loads(payload["protocol.json"])
        if protocol.get("github_sha") != args.producer_sha:
            raise ValueError("producer commit mismatch")
    elif is_complete:
        raise ValueError("complete experiment missing protocol")
    artifact_name = "SLT_LSA_T52_CAL_pesos_evidencia_privada.zip" if is_complete else "SLT_LSA_T52_evidencia_parcial_privada.zip"
    store_exact(args.output / artifact_name, plaintext)
    for name, content in payload.items():
        store_exact(args.output / "artifact" / name, content)
    receipt = {
        "stage": "T52", "run_id": args.run_id, "job_id": args.job_id,
        "producer_sha": args.producer_sha, "job_conclusion": job["conclusion"],
        "experiment_status": transfer["status"], "complete_experiment_verified": is_complete,
        "log_sha256": digest(rawlog), "log_utf8_bytes": len(rawlog),
        "log_provenance": args.log_provenance,
        "artifact_name": artifact_name, "artifact_sha256": digest(plaintext),
        "artifact_bytes": len(plaintext), "ciphertext_sha256": meta["ciphertext_sha256"],
        "recipient_public_sha256": meta["recipient_public_sha256"],
        "envelope_chunks": len(chunks), "payload_files_verified": len(manifest),
        "payload_manifest_sha256": digest(payload["SHA256SUMS.json"]),
        "cache_exported": False, "private_key_copied": False,
        "metrics_verified_by_recovery": False, "promoted": False,
    }
    store_exact(args.output / "recovery_receipt.json", (json.dumps(receipt, indent=2) + "\n").encode())
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
