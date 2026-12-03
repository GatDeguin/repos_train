"""Synthetic encryption/size check for the T51 wrapper; no private key needed."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-files", type=Path, default=root/"t51/repo_files")
    parser.add_argument("--public-key", type=Path,
                        default=root/"t50/fit_probe/repo_files/requests/t50_recipient_public.pem")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("envelope_prelaunch.json"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo_files/"tools"))
    import t51_private_envelope as envelope
    assert envelope.MAX_LOG_BYTES == 16_000_000
    public = args.public_key.read_bytes()
    assert digest(public) == envelope.PUBLIC_SHA256
    reports = []
    for count in (101, 11_000_000):
        # A synthetic byte pattern, never real corpus/model data.
        data = bytes((i % 251 for i in range(251)))*(count//251) + bytes(range(count % 251))
        assert len(data) == count
        meta, chunks = envelope.pack(data, public)
        assert meta["plaintext_bytes"] == count and meta["plaintext_sha256"] == digest(data)
        assert meta["ciphertext_bytes"] == count+16
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            envelope.emit_envelope(meta, chunks)
        logged = log.getvalue()
        pm, pc = envelope.parse_log(logged)
        assert pm == meta and pc == chunks
        actual = len(logged.encode())
        assert actual <= envelope.MAX_LOG_BYTES
        assert actual <= meta["estimated_log_bytes"]
        reports.append({"synthetic_plaintext_bytes": count, "ciphertext_bytes": meta["ciphertext_bytes"],
                        "actual_emitted_log_bytes": actual, "estimated_log_bytes": meta["estimated_log_bytes"],
                        "chunks": meta["chunks"], "parse_roundtrip": True})
    oversize_rejected = False
    try:
        envelope.pack(b"x"*12_000_000, public)
    except ValueError as error:
        oversize_rejected = "16 MB log budget" in str(error)
    assert oversize_rejected
    report = {"status": "PASS", "scope": "synthetic payload transport only",
              "declared_log_ceiling": envelope.MAX_LOG_BYTES, "cases": reports,
              "twelve_million_plaintext_bytes_rejected": True,
              "no_private_key_read": True, "no_corpus_or_model_payload_read": True,
              "recipient_public_sha256": digest(public),
              "wrapper_sha256": digest((args.repo_files/"tools/t51_private_envelope.py").read_bytes()),
              "parent_sha256": digest((args.repo_files/"tools/t50_private_envelope.py").read_bytes()),
              "limits": ["No decryption check was performed; owner private key was not accessed.",
                         "The actual final model evidence ZIP must still pass the wrapper budget.",
                         "This does not audit any other stdout produced by training or workflow."]}
    payload = (json.dumps(report, indent=2, sort_keys=True)+"\n").encode()
    args.output.write_bytes(payload)
    print(json.dumps({"status": "PASS", "output": str(args.output), "sha256": digest(payload),
                      "private_key_accessed": False, "real_data_used": False}))


if __name__ == "__main__":
    main()
