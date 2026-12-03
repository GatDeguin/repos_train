"""Read-only relay of the completed T52 producer's opaque log in eight shards.

This runs after the producer in the same workflow. It verifies the current run,
commit, attempt and unique producer job before copying that existing log. It
does not acquire corpus data, train, decrypt, upload artifacts or use a private
key. The producer is responsible for keeping corpus text/weights encrypted.
"""
import argparse
import base64
import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

REPOSITORY = "GatDeguin/repos_train"
PRODUCER_NAME = "T52 research"
PARTS = 8
MAX_SOURCE_BYTES = 32_000_000
MAX_METADATA_BYTES = 2_000_000
CHUNK_CHARS = 4096
LOG_ATTEMPTS = 3
LOG_RETRY_SECONDS = 10
USER_AGENT = "SLT-LSA-T52-read-only-log-relay"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def emit(tag, value):
    print(tag, json.dumps(value, sort_keys=True, separators=(",", ":")), flush=True)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def context_from_env(env=None):
    env = os.environ if env is None else env
    if env.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise ValueError("unexpected repository")
    run, attempt, commit = (env.get(k, "") for k in
                            ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_SHA"))
    if not re.fullmatch(r"[1-9][0-9]*", run) or not re.fullmatch(r"[1-9][0-9]*", attempt):
        raise ValueError("invalid run identity")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("invalid commit identity")
    return {"repository": REPOSITORY, "source_run": int(run),
            "source_run_attempt": int(attempt), "source_commit": commit}


def api_request(path, token):
    # The host and repository cannot come from redirects, corpus URLs or a caller.
    if not path.startswith("/actions/") or "//" in path or "#" in path:
        raise ValueError("invalid GitHub API path")
    if not isinstance(token, str) or not token or "\n" in token or "\r" in token:
        raise ValueError("missing or malformed read-only token")
    return urllib.request.Request("https://api.github.com/repos/" + REPOSITORY + path,
        headers={"Authorization": "Bearer " + token,
                 "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28", "User-Agent": USER_AGENT})


def read_bounded(response, limit):
    if response.getcode() != 200:
        raise ValueError("unexpected response status")
    declared = response.headers.get("Content-Length")
    length = int(declared) if declared is not None else None
    if length is not None and not 0 < length <= limit:
        raise ValueError("invalid or oversized response length")
    data = response.read(limit + 1)
    if not data or len(data) > limit or (length is not None and len(data) != length):
        raise ValueError("empty, truncated or oversized response")
    return data


def get_json(path, token, opener):
    # NoRedirect also applies to API metadata; credentials never follow redirects.
    with opener.open(api_request(path, token), timeout=60) as response:
        value = json.loads(read_bounded(response, MAX_METADATA_BYTES))
    if not isinstance(value, dict):
        raise ValueError("unexpected metadata schema")
    return value


def discover_source(context, token, opener=None):
    opener = opener or urllib.request.build_opener(NoRedirect)
    run_id, commit, attempt = (context[k] for k in
                              ("source_run", "source_commit", "source_run_attempt"))
    if context.get("repository") != REPOSITORY:
        raise ValueError("unexpected source repository")
    run = get_json(f"/actions/runs/{run_id}", token, opener)
    if (run.get("id") != run_id or run.get("head_sha") != commit
            or run.get("run_attempt") != attempt
            or run.get("repository", {}).get("full_name") != REPOSITORY):
        raise ValueError("run identity differs from workflow environment")
    # The enclosing run is still in progress while the relay jobs execute.
    page = get_json(f"/actions/runs/{run_id}/jobs?filter=latest&per_page=100", token, opener)
    jobs, total = page.get("jobs"), page.get("total_count")
    if (not isinstance(jobs, list) or type(total) is not int
            or total < 1 or total > 100 or len(jobs) != total
            or any(not isinstance(job, dict) for job in jobs)):
        raise ValueError("incomplete or oversized job listing")
    candidates = [job for job in jobs if job.get("name") == PRODUCER_NAME]
    if len(candidates) != 1:
        raise ValueError("producer job is missing or ambiguous")
    job = candidates[0]
    if (type(job.get("id")) is not int or job["id"] < 1
            or job.get("run_id") != run_id or job.get("head_sha") != commit
            or job.get("run_attempt", attempt) != attempt
            or job.get("status") != "completed" or not job.get("completed_at")
            or not isinstance(job.get("conclusion"), str) or not job["conclusion"]):
        raise ValueError("producer is unfinished or has mismatched identity")
    # Success and failure are both recoverable; failure evidence is valuable too.
    return {**context, "source_job": job["id"], "source_job_name": PRODUCER_NAME,
            "source_job_conclusion": job["conclusion"]}


def validate_signed_location(location):
    parsed = urllib.parse.urlparse(location)
    allowed = (".blob.core.windows.net", ".actions.githubusercontent.com",
               ".githubusercontent.com", ".amazonaws.com")
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username
            or parsed.password or parsed.port not in (None, 443) or parsed.fragment
            or not any(parsed.hostname.endswith(suffix) for suffix in allowed)):
        raise ValueError("unexpected signed-log redirect host")
    return location


def download_log_once(source, token, opener):
    request = api_request(f"/actions/jobs/{source['source_job']}/logs", token)
    try:
        with opener.open(request, timeout=60) as response:
            return read_bounded(response, MAX_SOURCE_BYTES)
    except urllib.error.HTTPError as error:
        if error.code not in (302, 303, 307):
            raise
        location = error.headers.get("Location", "")
        error.close()
    validate_signed_location(location)
    # A newly constructed request has no Authorization header. NoRedirect rejects
    # any second redirect instead of forwarding credentials or widening hosts.
    anonymous = urllib.request.Request(location, headers={"User-Agent": USER_AGENT})
    with opener.open(anonymous, timeout=60) as response:
        return read_bounded(response, MAX_SOURCE_BYTES)


def download_log(source, token, opener=None, sleep=time.sleep):
    opener = opener or urllib.request.build_opener(NoRedirect)
    for attempt in range(LOG_ATTEMPTS):
        try:
            return download_log_once(source, token, opener)
        except urllib.error.HTTPError as error:
            # A completed job's log may briefly return 404. This bounded wait only
            # retries that existing log; it cannot launch or redo producer work.
            retry = error.code == 404 and attempt + 1 < LOG_ATTEMPTS
            error.close()
            if not retry:
                raise
            sleep(LOG_RETRY_SECONDS)
    raise AssertionError("unreachable log retry state")


def shard(data, part, source):
    if (type(part) is not int or not 0 <= part < PARTS
            or not isinstance(data, bytes) or not 0 < len(data) <= MAX_SOURCE_BYTES):
        raise ValueError("invalid shard or source length")
    size = math.ceil(len(data) / PARTS)
    # Empty tail pieces for tiny test sources still have valid contiguous bounds.
    start, end = min(part * size, len(data)), min((part + 1) * size, len(data))
    piece = data[start:end]
    encoded = base64.b64encode(piece).decode("ascii")
    chunks = [encoded[i:i + CHUNK_CHARS] for i in range(0, len(encoded), CHUNK_CHARS)]
    meta = {"schema": 1, "stage": "T52R",
            **{key: source[key] for key in ("repository", "source_run", "source_run_attempt",
                "source_commit", "source_job", "source_job_name", "source_job_conclusion")},
            "source_bytes": len(data), "source_sha256": sha(data), "part": part,
            "parts": PARTS, "byte_start": start, "byte_end": end,
            "piece_bytes": len(piece), "piece_sha256": sha(piece), "chunks": len(chunks),
            "base64_chars": len(encoded), "chunk_chars": CHUNK_CHARS,
            "source_bound_bytes": MAX_SOURCE_BYTES, "training_executed": False,
            "corpus_acquired": False, "decryption_performed": False,
            "artifact_or_cache_upload": False}
    return meta, chunks


def selftest():
    source = {"repository": REPOSITORY, "source_run": 1, "source_run_attempt": 1,
              "source_commit": "0" * 40, "source_job": 2,
              "source_job_name": PRODUCER_NAME, "source_job_conclusion": "success"}
    for data in (b"x", b"1234567", bytes(range(256)) * 21 + b"opaque-\xc3\xb1-end"):
        pieces, previous_end = [], 0
        for part in range(PARTS):
            meta, chunks = shard(data, part, source)
            piece = base64.b64decode("".join(chunks), validate=True)
            assert meta["byte_start"] == previous_end
            assert len(piece) == meta["piece_bytes"] and sha(piece) == meta["piece_sha256"]
            assert meta["source_sha256"] == sha(data)
            previous_end = meta["byte_end"]
            pieces.append(piece)
        assert previous_end == len(data) and b"".join(pieces) == data
    for part in (-1, PARTS, True, 1.5):
        try:
            shard(b"fixture", part, source)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid shard accepted")
    emit("T52R_SELFTEST", {"opaque_byte_roundtrip": True, "tiny_source_bounds": True,
                          "invalid_shards_rejected": True, "network_calls": 0,
                          "scope": "synthetic software contract"})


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
    context = context_from_env()
    token = os.environ["T52_RELAY_GITHUB_TOKEN"]
    source = discover_source(context, token)
    meta, chunks = shard(download_log(source, token), args.part, source)
    # All bounds, source identity and complete source hashes are checked before
    # emitting any payload. Only opaque base64 bytes and metadata are emitted.
    emit("T52R_LOG_META", meta)
    for index, chunk in enumerate(chunks):
        emit("T52R_LOG_CHUNK", {"i": index, "data": chunk})
    emit("T52R_LOG_COMPLETE", {"part": args.part, "source_job": meta["source_job"],
                              "piece_sha256": meta["piece_sha256"],
                              "source_sha256": meta["source_sha256"], "chunks": len(chunks)})


def entrypoint():
    try:
        main()
    except Exception as exc:
        # Signed URLs, token-bearing requests and response bodies never appear in
        # failure text. The hash retains a reproducible error fingerprint only.
        emit("T52R_FAILURE", {"exception_class": type(exc).__name__,
                              "exception_repr_sha256": sha(repr(exc).encode())})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(entrypoint())
