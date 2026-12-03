"""Mocked operational checks; no network, waits, data or LSA evidence."""
from email.message import Message
from email.utils import formatdate
import io
import unittest
from urllib.error import HTTPError
from urllib.request import Request

from t41_temporal_downloads import HTTPSOnlyRedirectHandler, PacedDownloader, provider_delay


class Clock:
    def __init__(self):
        self.value = 0.

    def now(self):
        return self.value

    def wall(self):
        return 1700000000. + self.value

    def sleep(self, delay):
        self.value += delay


def headers(**values):
    result = Message()
    for key, value in values.items():
        result[key.replace("_", "-")] = str(value)
    return result


class Response(io.BytesIO):
    def __init__(self, body=b"pose", response_headers=None, url="https://source.example/pinned.pose"):
        super().__init__(body)
        self.headers = response_headers or headers()
        self.url = url
        self.status = 200

    def geturl(self):
        return self.url


class DownloaderTests(unittest.TestCase):
    def make(self, outcomes, **options):
        clock = Clock()
        calls = []
        queue = list(outcomes)

        def opener(request, timeout):
            calls.append((clock.now(), request.full_url))
            outcome = queue.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        client = PacedDownloader(opener=opener, monotonic=clock.now,
                                 wall_clock=clock.wall, sleep=clock.sleep, **options)
        return client, clock, calls

    def error(self, status, **h):
        return HTTPError("https://source.example/pinned.pose", status, "mock", headers(**h), None)

    def test_global_pacing_is_preserved_across_distinct_downloads(self):
        client, clock, calls = self.make([Response() for _ in range(5)])
        for index in range(5):
            client.get(f"https://source.example/{index}", 10)
        self.assertEqual(len(calls), 5)
        for left, right in zip(calls, calls[1:]):
            self.assertGreaterEqual(right[0] - left[0], 1. / 6. - 1e-12)

    def test_retry_after_seconds_is_honored(self):
        client, clock, calls = self.make([self.error(429, Retry_After="23"), Response()])
        result = client.fetch("https://source.example/pinned.pose", 10)
        self.assertEqual(result.body, b"pose")
        self.assertEqual(result.attempts, 2)
        self.assertGreaterEqual(calls[1][0], 23.)

    def test_retry_after_http_date_is_honored(self):
        date = formatdate(1700000031., usegmt=True)
        client, clock, calls = self.make([self.error(503, Retry_After=date), Response()])
        client.get("https://source.example/pinned.pose", 10)
        self.assertGreaterEqual(calls[1][0], 31.)

    def test_huggingface_rate_limit_t_is_honored(self):
        client, clock, calls = self.make([
            self.error(429, RateLimit='"resolvers";r=0;t=119'), Response()])
        client.get("https://source.example/pinned.pose", 10)
        self.assertGreaterEqual(calls[1][0], 119.)

    def test_exhausted_request_leaves_cooldown_for_another_worker_task(self):
        client, clock, calls = self.make([
            self.error(429, RateLimit='"resolvers";r=0;t=47'), Response()], max_attempts=1)
        with self.assertRaises(HTTPError):
            client.get("https://source.example/first", 10)
        client.get("https://source.example/another", 10)
        self.assertGreaterEqual(calls[1][0], 47.)

    def test_success_with_zero_remaining_paces_next_request_to_reset(self):
        client, clock, calls = self.make([
            Response(response_headers=headers(RateLimit='"resolvers";r=0;t=19')), Response()])
        client.get("https://source.example/first", 10)
        client.get("https://source.example/second", 10)
        self.assertGreaterEqual(calls[1][0], 19.)

    def test_reset_header_and_retry_after_use_the_longest_delay(self):
        self.assertEqual(provider_delay(headers(Retry_After="7", X_RateLimit_Reset="1700000053"), 1700000000.), 53.)
        self.assertEqual(provider_delay(headers(RateLimit_Reset="41"), 1700000000.), 41.)

    def test_retry_budget_is_bounded(self):
        client, clock, calls = self.make([self.error(503, Retry_After="0") for _ in range(3)], max_attempts=3)
        with self.assertRaises(HTTPError):
            client.get("https://source.example/pinned.pose", 10)
        self.assertEqual(len(calls), 3)
        self.assertEqual(client.snapshot()["retries"], 2)

    def test_long_cooldown_fails_budget_without_retrying_early(self):
        client, clock, calls = self.make([self.error(429, Retry_After="100")], max_elapsed=20.)
        with self.assertRaises(TimeoutError):
            client.get("https://source.example/pinned.pose", 10)
        self.assertEqual(len(calls), 1)

    def test_fatal_http_status_is_not_retried(self):
        client, clock, calls = self.make([self.error(404)])
        with self.assertRaises(HTTPError):
            client.get("https://source.example/pinned.pose", 10)
        self.assertEqual(len(calls), 1)

    def test_advertised_oversize_is_rejected_without_retry(self):
        client, clock, calls = self.make([Response(response_headers=headers(Content_Length="11"))])
        with self.assertRaises(ValueError):
            client.get("https://source.example/pinned.pose", 10)
        self.assertEqual(len(calls), 1)

    def test_unadvertised_oversize_and_empty_are_rejected(self):
        for body in (b"01234567890", b""):
            client, clock, calls = self.make([Response(body)])
            with self.assertRaises(ValueError):
                client.get("https://source.example/pinned.pose", 10)
            self.assertEqual(len(calls), 1)

    def test_non_https_and_credentials_are_rejected_before_network(self):
        client, clock, calls = self.make([])
        for url in ("http://source.example/a", "file:///tmp/a", "https:///a", "https://user:pass@source.example/a"):
            with self.assertRaises(ValueError):
                client.get(url, 10)
        self.assertEqual(calls, [])

    def test_redirect_downgrade_is_rejected_before_following(self):
        with self.assertRaises(ValueError):
            HTTPSOnlyRedirectHandler().redirect_request(
                Request("https://source.example/a"), None, 302, "mock", headers(), "http://source.example/b")
        client, clock, calls = self.make([Response(url="http://source.example/b")])
        with self.assertRaises(ValueError):
            client.get("https://source.example/a", 10)

    def test_invalid_rate_and_byte_limit_are_rejected(self):
        for rate in (0., 9.):
            with self.assertRaises(ValueError):
                PacedDownloader(requests_per_second=rate)
        client, clock, calls = self.make([])
        for limit in (0, -1, True, 1.2):
            with self.assertRaises(ValueError):
                client.get("https://source.example/a", limit)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
