"""Bounded, centrally paced HTTPS transport for T41 source acquisition.

All worker threads share one instance. This changes transport only: callers
still verify pinned source bytes, annotation clocks and historical admission.
The injectable clock and opener support network-free regression tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import math
import re
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


def _https(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("HTTPS URL without embedded credentials required")
    # Accessing port validates its syntax and range.
    _ = parsed.port
    return url


class HTTPSOnlyRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _headers(headers):
    return {str(key).lower(): str(value).strip() for key, value in (headers or {}).items()}


def provider_delay(headers, wall_time):
    """Return the longest valid Retry-After/reset delay, or None if absent.

    Hugging Face: RateLimit: '"resolvers";r=0;t=120' (t is seconds).
    Retry-After accepts delta seconds or HTTP date. Common reset-after and
    absolute X-RateLimit-Reset headers are also supported without a dependency.
    """
    h = _headers(headers)
    delays = []

    def nonnegative(value):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return max(0., number) if math.isfinite(number) else None

    if "retry-after" in h:
        value = nonnegative(h["retry-after"])
        if value is None:
            try:
                value = max(0., parsedate_to_datetime(h["retry-after"]).timestamp() - wall_time)
            except (TypeError, ValueError, OverflowError):
                value = None
        if value is not None:
            delays.append(value)
    for key in ("ratelimit-reset-after", "x-ratelimit-reset-after"):
        value = nonnegative(h.get(key))
        if value is not None:
            delays.append(value)
    for key in ("ratelimit-reset", "x-ratelimit-reset"):
        value = nonnegative(h.get(key))
        if value is not None:
            if value > 1e12:  # Some providers use milliseconds since epoch.
                value /= 1000.
            delays.append(max(0., value - wall_time) if value >= 1e9 else value)
    for match in re.finditer(r"(?:^|[;,])\s*t\s*=\s*\"?(\d+(?:\.\d+)?)", h.get("ratelimit", ""), re.I):
        value = nonnegative(match.group(1))
        if value is not None:
            delays.append(value)
    return max(delays) if delays else None


def quota_exhausted(headers):
    h = _headers(headers)
    for key in ("ratelimit-remaining", "x-ratelimit-remaining"):
        try:
            if key in h and float(h[key]) <= 0:
                return True
        except ValueError:
            pass
    return bool(re.search(r"(?:^|[;,])\s*r\s*=\s*\"?0(?:\.0*)?(?:\"?(?:[;,]|$))",
                          h.get("ratelimit", ""), re.I))


@dataclass(frozen=True)
class Download:
    body: bytes
    attempts: int


class PacedDownloader:
    def __init__(self, requests_per_second=6., max_attempts=6, timeout=45.,
                 max_elapsed=900., opener=None, monotonic=time.monotonic,
                 wall_clock=time.time, sleep=time.sleep, reporter=None):
        if not 0 < requests_per_second <= 8:
            raise ValueError("request rate must be positive and at most 8/s")
        if max_attempts < 1 or timeout <= 0 or max_elapsed <= 0:
            raise ValueError("positive retry/time budgets required")
        self.rate = float(requests_per_second)
        self.max_attempts = int(max_attempts)
        self.timeout = float(timeout)
        self.max_elapsed = float(max_elapsed)
        self._open = opener or build_opener(HTTPSOnlyRedirectHandler()).open
        self._now, self._wall, self._sleep = monotonic, wall_clock, sleep
        self._report = reporter
        self._lock = threading.Lock()
        self._next_start = 0.
        self._cooldown_until = 0.
        self._counts = {"request_attempts": 0, "retries": 0, "cooldowns": 0,
                        "successful_downloads": 0, "wait_seconds": 0.}
        self._statuses = {}

    def snapshot(self):
        with self._lock:
            return {**self._counts, "http_statuses": dict(self._statuses),
                    "requests_per_second": self.rate, "max_attempts": self.max_attempts,
                    "per_download_retry_window_seconds": self.max_elapsed,
                    "socket_timeout_seconds": self.timeout}

    def _wait(self, delay, deadline):
        if self._now() + delay > deadline:
            raise TimeoutError("source download retry/cooldown budget exhausted")
        if delay > 0:
            with self._lock:
                self._counts["wait_seconds"] += delay
            self._sleep(delay)

    def _turn(self, deadline):
        while True:
            with self._lock:
                now = self._now()
                if now >= deadline:
                    raise TimeoutError("source download acquisition budget exhausted")
                delay = max(self._next_start, self._cooldown_until) - now
                if delay <= 0:
                    self._next_start = now + 1. / self.rate
                    self._counts["request_attempts"] += 1
                    return
            # Never hold the lock while sleeping: another worker can extend
            # the shared cooldown, which is rechecked on every wake-up.
            self._wait(delay, deadline)

    def _defer(self, delay, status):
        with self._lock:
            until = self._now() + delay
            if until > self._cooldown_until:
                self._cooldown_until = until
                self._counts["cooldowns"] += 1
        if self._report is not None:
            self._report(f"T41_SOURCE_COOLDOWN status={status} seconds={delay:.3f}")

    def fetch(self, url, limit):
        _https(url)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("positive integer byte limit required")
        deadline = self._now() + self.max_elapsed
        for attempt in range(1, self.max_attempts + 1):
            self._turn(deadline)
            request = Request(url, headers={"User-Agent": "repos_train/1.0 (research data access)"})
            try:
                with self._open(request, timeout=min(self.timeout, deadline - self._now())) as response:
                    _https(response.geturl())
                    headers = response.headers
                    # Publish an exhausted quota as soon as headers arrive;
                    # other workers must not start during a slow body read.
                    if quota_exhausted(headers):
                        delay = provider_delay(headers, self._wall())
                        if delay is not None:
                            self._defer(delay, getattr(response, "status", 200))
                    advertised = headers.get("Content-Length")
                    if advertised is not None and (int(advertised) < 0 or int(advertised) > limit):
                        raise ValueError("response Content-Length exceeds byte limit or is invalid")
                    body = response.read(limit + 1)
                    if not body or len(body) > limit:
                        raise ValueError("empty or oversized response")
                with self._lock:
                    self._counts["successful_downloads"] += 1
                return Download(body, attempt)
            except HTTPError as error:
                with self._lock:
                    key = str(error.code)
                    self._statuses[key] = self._statuses.get(key, 0) + 1
                if error.code not in (429, 500, 502, 503, 504):
                    error.close()
                    raise
                delay = provider_delay(error.headers, self._wall())
                if error.code in (429, 503):
                    # Preserve a cooldown even when this request exhausts its
                    # retries, so subsequent workers do not hammer the source.
                    self._defer(delay if delay is not None else min(60. * attempt, 300.), error.code)
                error.close()
                if attempt == self.max_attempts:
                    raise
                if error.code not in (429, 503):
                    self._wait(delay if delay is not None else min(2. ** attempt, 60.), deadline)
            except (URLError, TimeoutError, OSError):
                if attempt == self.max_attempts:
                    raise
                self._wait(min(2. ** attempt, 60.), deadline)
            with self._lock:
                self._counts["retries"] += 1
        raise AssertionError("unreachable retry state")

    def get(self, url, limit):
        return self.fetch(url, limit).body
