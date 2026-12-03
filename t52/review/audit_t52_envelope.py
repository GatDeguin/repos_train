"""Independent synthetic transfer-budget check; never reads a private key/corpus."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main():
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-files", type=Path, default=root / "t52/repo_files")
    ap.add_argument("--parent-tools", type=Path, default=root / "t51/repo_files/tools")
    ap.add_argument("--public-key", type=Path,
                    default=root / "t50/fit_probe/repo_files/requests/t50_recipient_public.pem")
    ap.add_argument("--output", type=Path, default=Path(__file__).with_name("envelope_prelaunch.json"))
    args = ap.parse_args()
    sys.path[:0] = [str(args.repo_files / "tools"), str(args.parent_tools)]
    import t52_private_envelope as envelope
    import t52_log_relay as relay
    import t50_private_envelope as parent
    assert envelope.MAX_LOG_BYTES == 24_000_000
    assert relay.MAX_SOURCE_BYTES == 32_000_000
    assert relay.PARTS == 8
    public = args.public_key.read_bytes()
    assert sha(public) == envelope.PUBLIC_SHA256
    reports = []
    for count in (101, 17_500_000):
        # Explicit synthetic plaintext. No actual weights, captions or poses.
        data = bytes(range(251)) * (count // 251) + bytes(range(count % 251))
        assert len(data) == count
        parent.MAX_LOG_BYTES = 16_000_000
        meta, chunks = envelope.pack(data, public)
        assert parent.MAX_LOG_BYTES == 24_000_000
        assert meta["plaintext_bytes"] == count and meta["plaintext_sha256"] == sha(data)
        assert meta["ciphertext_bytes"] == count + 16
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            envelope.emit_envelope(meta, chunks)
        log = stream.getvalue()
        parsed_meta, parsed_chunks = envelope.parse_log(log)
        assert parsed_meta == meta and parsed_chunks == chunks
        actual = len(log.encode())
        assert actual <= meta["estimated_log_bytes"] <= envelope.MAX_LOG_BYTES
        # Runner timestamps are outside the envelope's declared emitted-byte cap.
        # The fixed timestamp-like prefix is an explicit synthetic fixture.
        prefix = "2026-12-03T00:00:00.0000000Z FIXTURE______ "
        timestamped = "".join(prefix + line + "\n"
                              for line in log.splitlines()).encode()
        assert len(timestamped) < relay.MAX_SOURCE_BYTES
        source = {"repository": relay.REPOSITORY, "source_run": 1,
                  "source_run_attempt": 1, "source_commit": "0" * 40,
                  "source_job": 2, "source_job_name": relay.PRODUCER_NAME,
                  "source_job_conclusion": "success"}
        import base64
        pieces = []
        shard_sizes = []
        previous = 0
        for index in range(relay.PARTS):
            m, c = relay.shard(timestamped, index, source)
            piece = base64.b64decode("".join(c), validate=True)
            assert m["byte_start"] == previous
            assert sha(piece) == m["piece_sha256"] and sha(timestamped) == m["source_sha256"]
            previous = m["byte_end"]
            pieces.append(piece)
            shard_sizes.append({"opaque_piece_bytes": len(piece), "base64_chars": m["base64_chars"],
                                "chunks": len(c)})
        assert previous == len(timestamped) and b"".join(pieces) == timestamped
        reports.append({"synthetic_plaintext_bytes": count,
                        "actual_emitted_log_bytes": actual,
                        "estimated_log_bytes": meta["estimated_log_bytes"],
                        "timestamp_fixture_source_bytes": len(timestamped),
                        "timestamp_fixture_prefix_bytes_per_line": len(prefix.encode()),
                        "envelope_chunks": len(chunks), "shard_sizes": shard_sizes,
                        "parse_and_shard_roundtrips": True,
                        "parent_budget_reset_at_pack": True})
    rejected = False
    try:
        envelope.pack(b"x" * 18_000_000, public)
    except ValueError as error:
        rejected = "24 MB log budget" in str(error)
    assert rejected
    report = {"status": "PASS", "scope": "synthetic software transfer and capacity contracts",
              "cases": reports, "declared_envelope_bytes": envelope.MAX_LOG_BYTES,
              "declared_relay_source_bytes": relay.MAX_SOURCE_BYTES,
              "eighteen_million_plaintext_bytes_rejected": True,
              "private_key_read": False, "corpus_or_model_data_read": False,
              "recipient_public_sha256": sha(public),
              "source_hashes": {"wrapper": sha((args.repo_files / "tools/t52_private_envelope.py").read_bytes()),
                                "relay": sha((args.repo_files / "tools/t52_log_relay.py").read_bytes()),
                                "parent": sha(Path(parent.__file__).read_bytes())},
              "limits": ["No actual finished T52 archive exists in this test.",
                         "Final archive must still satisfy pack() before emission; no truncation is allowed.",
                         "The relay bounds the entire producer log including training output and timestamps.",
                         "No connector transfer size limit is inferred from this local test.",
                         "No decryption test: the owner's private key is never read."]}
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    print(json.dumps({"status": "PASS", "output": str(args.output), "sha256": sha(payload),
                      "real_data_used": False, "private_key_accessed": False}))


if __name__ == "__main__":
    main()
