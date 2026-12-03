"""Real stdlib software contracts; network responses below are explicit fixtures."""
import base64
import contextlib
import copy
import importlib.util
import io
import json
import pathlib
import unittest
from unittest import mock
import urllib.error

PATH = pathlib.Path(__file__).resolve().parents[1] / "tools/t52_log_relay.py"
SPEC = importlib.util.spec_from_file_location("t52_log_relay", PATH)
relay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(relay)
TOKEN = "synthetic-secret-token"
COMMIT = "a" * 40
CONTEXT = {"repository": relay.REPOSITORY, "source_run": 123,
           "source_run_attempt": 2, "source_commit": COMMIT}
SOURCE = {**CONTEXT, "source_job": 456, "source_job_name": relay.PRODUCER_NAME,
          "source_job_conclusion": "success"}
RUN = {"id": 123, "head_sha": COMMIT, "run_attempt": 2,
       "repository": {"full_name": relay.REPOSITORY}, "status": "in_progress"}
JOB = {"id": 456, "run_id": 123, "run_attempt": 2, "head_sha": COMMIT,
       "name": relay.PRODUCER_NAME, "status": "completed", "conclusion": "success",
       "completed_at": "2026-12-03T00:00:00Z"}


class Response(io.BytesIO):
    def __init__(self, data, headers=None, status=200):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))} if headers is None else headers
        self.status = status

    def getcode(self):
        return self.status


class Opener:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def open(self, request, timeout):
        self.requests.append(request)
        result = self.replies.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def response(value):
    return Response(json.dumps(value).encode())


def redirect(url="https://logs.blob.core.windows.net/jobs/signed?sig=secret"):
    return urllib.error.HTTPError("https://api.github.com/fixture", 302,
                                  "fixture redirect", {"Location": url}, io.BytesIO())


class DiscoveryTests(unittest.TestCase):
    def discover(self, run=None, jobs=None, total=None):
        jobs = [copy.deepcopy(JOB)] if jobs is None else jobs
        opener = Opener([response(RUN if run is None else run),
                         response({"jobs": jobs, "total_count": len(jobs) if total is None else total})])
        result = relay.discover_source(CONTEXT, TOKEN, opener)
        return result, opener

    def test_current_run_may_remain_running_but_unique_producer_must_be_complete(self):
        result, opener = self.discover()
        self.assertEqual(result, SOURCE)
        self.assertTrue(all(r.get_header("Authorization") == "Bearer " + TOKEN for r in opener.requests))
        self.assertEqual(opener.requests[1].full_url,
                         "https://api.github.com/repos/GatDeguin/repos_train/actions/runs/123/jobs?filter=latest&per_page=100")

    def test_failed_producer_is_recoverable(self):
        job = {**JOB, "conclusion": "failure"}
        self.assertEqual(self.discover(jobs=[job])[0]["source_job_conclusion"], "failure")

    def test_run_identity_mismatch_rejected(self):
        for field, value in (("id", 999), ("head_sha", "b" * 40), ("run_attempt", 1),
                             ("repository", {"full_name": "wrong/repository"})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.discover(run={**RUN, field: value})

    def test_job_identity_state_and_ambiguity_rejected(self):
        changes = (("id", 0), ("run_id", 999), ("head_sha", "b" * 40),
                   ("run_attempt", 1), ("status", "in_progress"), ("completed_at", None),
                   ("name", "another job"), ("conclusion", None))
        for field, value in changes:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.discover(jobs=[{**JOB, field: value}])
        for jobs in ([], [JOB, {**JOB, "id": 457}]):
            with self.assertRaises(ValueError):
                self.discover(jobs=jobs)

    def test_pagination_or_incomplete_listing_rejected(self):
        for total in (0, 2, 101, "1", True):
            with self.subTest(total=total), self.assertRaises(ValueError):
                self.discover(total=total)

    def test_environment_must_match_pinned_repository_and_valid_identity(self):
        env = {"GITHUB_REPOSITORY": relay.REPOSITORY, "GITHUB_RUN_ID": "123",
               "GITHUB_RUN_ATTEMPT": "2", "GITHUB_SHA": COMMIT}
        self.assertEqual(relay.context_from_env(env), CONTEXT)
        for field, value in (("GITHUB_REPOSITORY", "other/repo"), ("GITHUB_RUN_ID", "0"),
                             ("GITHUB_RUN_ATTEMPT", "-1"), ("GITHUB_SHA", "not-sha")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                relay.context_from_env({**env, field: value})


class TransportTests(unittest.TestCase):
    def test_signed_redirect_uses_fresh_anonymous_request(self):
        opaque = bytes(range(256)) * 2
        opener = Opener([redirect(), Response(opaque)])
        self.assertEqual(relay.download_log(SOURCE, TOKEN, opener), opaque)
        self.assertEqual(opener.requests[0].get_header("Authorization"), "Bearer " + TOKEN)
        self.assertIsNone(opener.requests[1].get_header("Authorization"))
        self.assertNotIn(TOKEN, str(opener.requests[1].header_items()))
        self.assertEqual(opener.requests[0].host, "api.github.com")
        self.assertEqual(opener.requests[1].host, "logs.blob.core.windows.net")

    def test_second_redirect_is_rejected_without_third_request(self):
        opener = Opener([redirect(), redirect("https://else.githubusercontent.com/next")])
        with self.assertRaises(urllib.error.HTTPError):
            relay.download_log(SOURCE, TOKEN, opener)
        self.assertEqual(len(opener.requests), 2)
        self.assertIsNone(opener.requests[1].get_header("Authorization"))
        self.assertIsNone(relay.NoRedirect().redirect_request(None, None, 302, "", {}, "https://example.com"))

    def test_untrusted_redirect_hosts_are_rejected_before_network(self):
        for url in ("http://a.blob.core.windows.net/x", "https://evil.example/x",
                    "https://blob.core.windows.net.evil.example/x", "https://a.blob.core.windows.net:444/x",
                    "https://user:pw@a.blob.core.windows.net/x", "https://a.blob.core.windows.net/x#fragment"):
            with self.subTest(url=url):
                opener = Opener([redirect(url)])
                with self.assertRaises(ValueError):
                    relay.download_log(SOURCE, TOKEN, opener)
                self.assertEqual(len(opener.requests), 1)

    def test_404_retries_only_existing_log_with_finite_budget(self):
        errors = [urllib.error.HTTPError("https://api.github.com/fixture", 404, "not ready", {}, io.BytesIO())
                  for _ in range(3)]
        opener, waits = Opener(errors), []
        with self.assertRaises(urllib.error.HTTPError):
            relay.download_log(SOURCE, TOKEN, opener, sleep=waits.append)
        self.assertEqual(len(opener.requests), relay.LOG_ATTEMPTS)
        self.assertEqual(waits, [relay.LOG_RETRY_SECONDS] * (relay.LOG_ATTEMPTS - 1))
        self.assertTrue(all(r.full_url.endswith("/actions/jobs/456/logs") for r in opener.requests))

    def test_other_http_errors_do_not_retry(self):
        opener = Opener([urllib.error.HTTPError("https://api.github.com/fixture", 403, "forbidden", {}, io.BytesIO())])
        waits = []
        with self.assertRaises(urllib.error.HTTPError):
            relay.download_log(SOURCE, TOKEN, opener, sleep=waits.append)
        self.assertEqual(len(opener.requests), 1)
        self.assertFalse(waits)

    def test_response_bounds_status_and_declared_length(self):
        self.assertEqual(relay.read_bounded(Response(b"123", headers={}), 3), b"123")
        for result in (Response(b"1234"), Response(b"1234", headers={}), Response(b""),
                       Response(b"12", headers={"Content-Length": "3"}),
                       Response(b"123", status=206), Response(b"123", headers={"Content-Length": "-1"})):
            with self.assertRaises(ValueError):
                relay.read_bounded(result, 3)

    def test_api_path_cannot_select_external_host(self):
        for path in ("https://evil.example/", "//evil.example/", "/actions//evil", "/actions/jobs/1#fragment"):
            with self.assertRaises(ValueError):
                relay.api_request(path, TOKEN)
        for token in ("", "token\nsecret", "token\rsecret"):
            with self.assertRaises(ValueError):
                relay.api_request("/actions/jobs/1/logs", token)

    def test_failure_log_contains_only_error_class_and_hash(self):
        secret = "https://signed.example/?token=" + TOKEN
        stream = io.StringIO()
        with mock.patch.object(relay, "main", side_effect=ValueError(secret)), contextlib.redirect_stdout(stream):
            self.assertEqual(relay.entrypoint(), 1)
        log = stream.getvalue()
        self.assertIn("T52R_FAILURE", log)
        self.assertNotIn(TOKEN, log)
        self.assertNotIn("signed.example", log)
        payload = json.loads(log.split(" ", 1)[1])
        self.assertEqual(set(payload), {"exception_class", "exception_repr_sha256"})


class ShardTests(unittest.TestCase):
    def test_all_parts_reassemble_exactly_with_tiny_and_multichunk_sources(self):
        for data in (b"x", b"1234567", b"12345678", bytes(range(256)) * 501):
            pieces, previous = [], 0
            for part in range(relay.PARTS):
                meta, chunks = relay.shard(data, part, SOURCE)
                piece = base64.b64decode("".join(chunks), validate=True)
                self.assertEqual(meta["byte_start"], previous)
                self.assertGreaterEqual(meta["byte_end"], previous)
                self.assertLessEqual(meta["byte_end"], len(data))
                self.assertEqual(meta["piece_sha256"], relay.sha(piece))
                self.assertEqual(meta["source_sha256"], relay.sha(data))
                self.assertEqual(meta["piece_bytes"], len(piece))
                self.assertEqual(meta["chunks"], len(chunks))
                self.assertEqual(meta["base64_chars"], sum(map(len, chunks)))
                self.assertTrue(all(len(c) <= relay.CHUNK_CHARS for c in chunks))
                previous = meta["byte_end"]
                pieces.append(piece)
            self.assertEqual(previous, len(data))
            self.assertEqual(b"".join(pieces), data)

    def test_invalid_parts_and_byte_bounds_fail_before_payload(self):
        for part in (-1, 8, True, 0.5):
            with self.assertRaises(ValueError):
                relay.shard(b"data", part, SOURCE)
        for data in (b"", "data"):
            with self.assertRaises(ValueError):
                relay.shard(data, 0, SOURCE)
        with mock.patch.object(relay, "MAX_SOURCE_BYTES", 3), self.assertRaises(ValueError):
            relay.shard(b"1234", 0, SOURCE)

    def test_selftest_is_offline(self):
        with mock.patch.object(relay.urllib.request, "build_opener", side_effect=AssertionError("network forbidden")):
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                relay.selftest()
        self.assertIn('"network_calls":0', stream.getvalue())


if __name__ == "__main__":
    unittest.main()
