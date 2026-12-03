"""Hard shared budget for body reads, including reservations on failed reads.

Injected into the unchanged paced downloader. No requests occur in this module
without the caller's supplied opener. HTTP headers and unread error bodies are
outside this byte counter; request count/time limits bound those separately.
"""
import threading


class BodyBudgetExhausted(ValueError):
    pass


class BodyBudget:
    def __init__(self, limit, chunk_bytes=1024*1024):
        if type(limit) is not int or limit < 1 or type(chunk_bytes) is not int or chunk_bytes < 1:
            raise ValueError("positive integer body budget required")
        self.limit = limit
        self.chunk_bytes = chunk_bytes
        self._charged = 0
        self._returned = 0
        self._failed_reservations = 0
        self._lock = threading.Lock()

    def require_available(self):
        with self._lock:
            if self._charged >= self.limit:
                raise BodyBudgetExhausted("shared_response_body_budget_exhausted")

    def reserve(self, requested):
        with self._lock:
            amount = min(requested, self.chunk_bytes, self.limit-self._charged)
            if amount <= 0:
                raise BodyBudgetExhausted("shared_response_body_budget_exhausted")
            self._charged += amount
            return amount

    def finish(self, reserved, returned):
        if not 0 <= returned <= reserved:
            raise ValueError("reader returned more than reserved")
        with self._lock:
            self._charged -= reserved-returned
            self._returned += returned

    def failed(self, reserved):
        # A failed/partial read may have consumed bytes internally. Conservatively
        # keep its full reservation charged instead of reclaiming unseen traffic.
        with self._lock:
            self._failed_reservations += reserved

    def snapshot(self):
        with self._lock:
            return {"body_budget_bytes": self.limit, "body_bytes_charged": self._charged,
                    "body_bytes_returned": self._returned,
                    "failed_read_reservations_bytes": self._failed_reservations,
                    "remaining_body_budget_bytes": self.limit-self._charged,
                    "read_chunk_bytes": self.chunk_bytes,
                    "scope": "final source-response body reads through this wrapper, with conservative failed-read reservations; excludes headers/TLS and redirect/error bodies handled internally by urllib; not a total network-traffic bound"}


class BudgetedResponse:
    def __init__(self, response, budget):
        self.response, self.budget = response, budget

    def __getattr__(self, name):
        return getattr(self.response, name)

    def __enter__(self):
        self.response.__enter__()
        return self

    def __exit__(self, *args):
        return self.response.__exit__(*args)

    def read(self, size):
        if type(size) is not int or size < 0:
            raise ValueError("bounded response read required")
        declared = self.response.headers.get("Content-Length")
        # The parent downloader already rejects an oversized advertised body.
        # Respecting a known length also avoids an unnecessary EOF probe when a
        # complete response ends exactly at the shared budget boundary.
        expected = min(size, int(declared)) if declared is not None else None
        chunks, remaining = [], expected if expected is not None else size
        if remaining < 0:
            raise ValueError("negative advertised body length")
        while remaining:
            reserved = self.budget.reserve(remaining)
            try:
                chunk = self.response.read(reserved)
                if not isinstance(chunk, bytes) or len(chunk) > reserved:
                    raise ValueError("invalid response read result")
            except Exception:
                self.budget.failed(reserved)
                raise
            self.budget.finish(reserved, len(chunk))
            chunks.append(chunk)
            remaining -= len(chunk)
            if len(chunk) < reserved:
                break
        body = b"".join(chunks)
        if expected is not None and len(body) != expected:
            raise OSError("truncated advertised response body")
        return body


class BudgetedOpener:
    def __init__(self, opener, budget):
        self.opener, self.budget = opener, budget

    def __call__(self, request, **kwargs):
        self.budget.require_available()
        return BudgetedResponse(self.opener(request, **kwargs), self.budget)
