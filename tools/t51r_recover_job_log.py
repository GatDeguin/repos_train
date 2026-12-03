"""Read-only sharding of an existing public workflow log; no key or model work.

The original log already contains ciphertext, not clear corpus predictions.
This copies its opaque bytes. It neither decrypts nor trains nor uploads artifacts.
"""
import argparse
import base64
import hashlib
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request

REPOSITORY = "GatDeguin/repos_train"
SOURCE_JOB = 144004839744
SOURCE_RUN = 47033788492
SOURCE_COMMIT = "e5b82fc3a8f65728b4c029cc2554be23a82adb0a"
PARTS = 8
MAX_SOURCE_BYTES = 32_000_000
CHUNK_CHARS = 4096


def sha(data):
    return hashlib.sha256(data).hexdigest()


def emit(tag, value):
    print(tag, json.dumps(value, sort_keys=True, separators=(",", ":")), flush=True)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_bounded(response):
    length = response.headers.get("Content-Length")
    if length is not None and int(length) > MAX_SOURCE_BYTES:
        raise ValueError("source exceeds declared byte bound")
    data = response.read(MAX_SOURCE_BYTES + 1)
    if not data or len(data) > MAX_SOURCE_BYTES:
        raise ValueError("empty or oversized source log")
    return data


def download_log():
    api = f"https://api.github.com/repos/{REPOSITORY}/actions/jobs/{SOURCE_JOB}/logs"
    request = urllib.request.Request(api, headers={
        "Authorization": "Bearer " + os.environ["T51R_GITHUB_TOKEN"],
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "SLT-LSA-T51R-read-only-log-recovery",
    })
    opener = urllib.request.build_opener(NoRedirect)
    try:
        with opener.open(request, timeout=60) as response:
            return read_bounded(response)
    except urllib.error.HTTPError as error:
        if error.code not in (302, 303, 307):
            raise
        location = error.headers["Location"]
        error.close()
    parsed = urllib.parse.urlparse(location)
    allowed = (".blob.core.windows.net", ".actions.githubusercontent.com", ".githubusercontent.com", ".amazonaws.com")
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
            or parsed.port not in (None, 443) or not any(parsed.hostname.endswith(s) for s in allowed)):
        raise ValueError("unexpected signed-log redirect host")
    # Create a fresh request without credentials, and do not follow more redirects.
    with opener.open(urllib.request.Request(location, headers={"User-Agent": "SLT-LSA-T51R"}), timeout=60) as response:
        return read_bounded(response)


def shard(data, part):
    if not 0 <= part < PARTS or not 0 < len(data) <= MAX_SOURCE_BYTES:
        raise ValueError("invalid shard or source length")
    size = math.ceil(len(data) / PARTS)
    start, end = part * size, min((part + 1) * size, len(data))
    piece = data[start:end]
    encoded = base64.b64encode(piece).decode("ascii")
    chunks = [encoded[i:i + CHUNK_CHARS] for i in range(0, len(encoded), CHUNK_CHARS)]
    meta = {"schema": 1, "source_job": SOURCE_JOB, "source_run": SOURCE_RUN,
            "source_commit": SOURCE_COMMIT, "source_bytes": len(data), "source_sha256": sha(data),
            "part": part, "parts": PARTS, "byte_start": start, "byte_end": end,
            "piece_bytes": len(piece), "piece_sha256": sha(piece), "chunks": len(chunks),
            "base64_chars": len(encoded), "chunk_chars": CHUNK_CHARS,
            "training_executed": False, "corpus_acquired": False, "decryption_performed": False}
    return meta, chunks


def selftest():
    data = bytes(range(256)) * 21 + b"UTF8-opaque-\xc3\xb1-end"
    parts = []
    for i in range(PARTS):
        meta, chunks = shard(data, i)
        piece = base64.b64decode("".join(chunks), validate=True)
        assert len(piece) == meta["piece_bytes"] and sha(piece) == meta["piece_sha256"]
        assert meta["source_sha256"] == sha(data)
        parts.append(piece)
    assert b"".join(parts) == data
    for bad in (-1, PARTS):
        try:
            shard(data, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid shard accepted")
    emit("T51R_SELFTEST", {"opaque_byte_roundtrip": True, "invalid_shards_rejected": True,
                          "network_calls": 0, "scope": "synthetic software contract"})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", type=int)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.part is None or not 0 <= args.part < PARTS:
        raise ValueError("part required")
    meta, chunks = shard(download_log(), args.part)
    emit("T51R_LOG_META", meta)
    for index, chunk in enumerate(chunks):
        emit("T51R_LOG_CHUNK", {"i": index, "data": chunk})
    emit("T51R_LOG_COMPLETE", {"part": args.part, "piece_sha256": meta["piece_sha256"],
                              "source_sha256": meta["source_sha256"], "chunks": len(chunks)})


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Signed redirect URLs and token-bearing request objects stay out of logs.
        emit("T51R_FAILURE", {"exception_class": type(exc).__name__,
                              "exception_repr_sha256": sha(repr(exc).encode())})
        raise SystemExit(1)
