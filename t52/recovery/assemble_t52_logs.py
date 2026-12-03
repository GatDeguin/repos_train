"""Verify all eight opaque T52R log shards and reconstruct original job bytes."""
import argparse
import base64
import hashlib
import json
import pathlib


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parse(path):
    raw = path.read_bytes()
    rows = {"T52R_LOG_META": [], "T52R_LOG_CHUNK": [], "T52R_LOG_COMPLETE": []}
    for line in raw.decode("utf-8", errors="strict").splitlines():
        for tag in rows:
            pos = line.find(tag + " ")
            if pos >= 0:
                rows[tag].append(json.loads(line[pos + len(tag) + 1:]))
    assert len(rows["T52R_LOG_META"]) == len(rows["T52R_LOG_COMPLETE"]) == 1
    meta, end = rows["T52R_LOG_META"][0], rows["T52R_LOG_COMPLETE"][0]
    assert meta["source_job"] == 144025057087 and meta["source_run"] == 47039823279
    assert meta["source_commit"] == "0362510b6bc07471b1bec4161e3aef3bb889c45d"
    assert meta["parts"] == 8 and 0 <= meta["part"] < 8
    assert meta["schema"] == 1 and meta["stage"] == "T52R"
    assert meta["repository"] == "GatDeguin/repos_train"
    assert meta["source_run_attempt"] == 1 and meta["source_job_name"] == "T52 research"
    assert meta["source_job_conclusion"] in ("success", "failure", "cancelled", "timed_out")
    assert meta["source_bound_bytes"] == 32_000_000 and meta["artifact_or_cache_upload"] is False
    assert 0 < meta["source_bytes"] <= 32_000_000
    assert meta["chunk_chars"] == 4096
    assert all(meta[k] is False for k in ("training_executed", "corpus_acquired", "decryption_performed"))
    chunks = rows["T52R_LOG_CHUNK"]
    assert len(chunks) == meta["chunks"] and {r["i"] for r in chunks} == set(range(len(chunks)))
    assert all(0 < len(r["data"]) <= 4096 for r in chunks)
    encoded = "".join(r["data"] for r in sorted(chunks, key=lambda r: r["i"]))
    assert len(encoded) == meta["base64_chars"]
    data = base64.b64decode(encoded, validate=True)
    assert len(data) == meta["piece_bytes"] == meta["byte_end"] - meta["byte_start"]
    assert sha(data) == meta["piece_sha256"]
    for k in ("part", "source_job", "piece_sha256", "source_sha256", "chunks"):
        assert end[k] == meta[k]
    return meta, data, {"file": path.name, "sha256": sha(raw), "utf8_bytes": len(raw),
                        "part": meta["part"], "piece_sha256": sha(data)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=pathlib.Path, required=True)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    ap.add_argument("--receipt", type=pathlib.Path, required=True)
    args = ap.parse_args()
    parsed = [parse(p) for p in sorted(args.logs.glob("job_*.log"))]
    assert len(parsed) == 8
    parsed.sort(key=lambda r: r[0]["part"])
    assert [r[0]["part"] for r in parsed] == list(range(8))
    assert len({r[0]["source_sha256"] for r in parsed}) == len({r[0]["source_bytes"] for r in parsed}) == 1
    assert len({r[0]["source_job_conclusion"] for r in parsed}) == 1
    start = 0
    for meta, data, _ in parsed:
        assert meta["byte_start"] == start
        start = meta["byte_end"]
    source = b"".join(r[1] for r in parsed)
    assert len(source) == start == parsed[0][0]["source_bytes"]
    assert sha(source) == parsed[0][0]["source_sha256"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        assert args.output.read_bytes() == source
    else:
        args.output.write_bytes(source)
    receipt = {"source_job": 144025057087, "source_run": 47039823279,
               "source_sha256": sha(source), "source_bytes": len(source),
               "source_run_attempt": 1, "source_commit": "0362510b6bc07471b1bec4161e3aef3bb889c45d",
               "source_job_conclusion": parsed[0][0]["source_job_conclusion"],
               "eight_shards_verified": True, "contiguous_byte_coverage": True,
               "source_provenance": "Raw original GitHub job-log bytes copied by T52R authenticated GET, reconstructed from outer base64 with full and per-shard SHA256 checks.",
               "outer_logs": [r[2] for r in parsed]}
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
