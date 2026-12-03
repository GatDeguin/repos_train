"""Meaningful software resource guards; all response bodies are synthetic."""
import concurrent.futures
import io
import unittest
from t52d_body_budget import BodyBudget, BodyBudgetExhausted, BudgetedOpener, BudgetedResponse


class Response:
    def __init__(self, body, advertised=True):
        self.file=io.BytesIO(body);self.headers={"Content-Length":str(len(body))} if advertised else {}
        self.read_sizes=[];self.closed=False
    def read(self,size):
        self.read_sizes.append(size);return self.file.read(size)
    def __enter__(self):return self
    def __exit__(self,*args):self.closed=True
    def geturl(self):return "https://example.invalid/synthetic"


class BodyBudgetTests(unittest.TestCase):
    def test_exact_budget_body_and_small_chunks(self):
        budget=BodyBudget(10,chunk_bytes=4);response=Response(b"0123456789")
        with BudgetedResponse(response,budget) as limited:
            self.assertEqual(limited.read(11),b"0123456789")
        self.assertEqual(response.read_sizes,[4,4,2]);self.assertTrue(response.closed)
        self.assertEqual(budget.snapshot()["body_bytes_returned"],10)
        self.assertEqual(budget.snapshot()["remaining_body_budget_bytes"],0)

    def test_612_successes_charge_actual_bytes_not_per_source_limit(self):
        bodies=[bytes(500+i) for i in range(612)]
        expected=sum(map(len,bodies));budget=BodyBudget(expected)
        for body in bodies:
            self.assertEqual(BudgetedResponse(Response(body),budget).read(32*1024*1024+1),body)
        self.assertEqual(budget.snapshot()["body_bytes_charged"],expected)
        self.assertEqual(budget.snapshot()["body_bytes_returned"],expected)
        self.assertEqual(budget.snapshot()["failed_read_reservations_bytes"],0)

    def test_oversized_global_body_stops_before_read_beyond_budget(self):
        budget=BodyBudget(7,chunk_bytes=4);response=Response(b"0123456789")
        with self.assertRaises(BodyBudgetExhausted):BudgetedResponse(response,budget).read(11)
        self.assertEqual(response.file.tell(),7)
        self.assertEqual(budget.snapshot()["body_bytes_charged"],7)

    def test_no_new_opener_call_after_exhaustion(self):
        budget=BodyBudget(1);n=budget.reserve(1);budget.finish(n,1);calls=[]
        opener=BudgetedOpener(lambda *a,**k:calls.append(True),budget)
        with self.assertRaises(BodyBudgetExhausted):opener("fixture")
        self.assertEqual(calls,[])

    def test_failed_read_keeps_reservation(self):
        class Broken(Response):
            def read(self,size):raise OSError("synthetic partial read")
        budget=BodyBudget(10,chunk_bytes=4)
        with self.assertRaises(OSError):BudgetedResponse(Broken(b"abcdefgh"),budget).read(9)
        self.assertEqual(budget.snapshot()["body_bytes_charged"],4)
        self.assertEqual(budget.snapshot()["failed_read_reservations_bytes"],4)
        self.assertEqual(budget.snapshot()["body_bytes_returned"],0)

    def test_short_read_refunds_unused_and_truncation_is_explicit(self):
        budget=BodyBudget(20,chunk_bytes=8);response=Response(b"abc",advertised=False)
        self.assertEqual(BudgetedResponse(response,budget).read(10),b"abc")
        self.assertEqual(budget.snapshot()["body_bytes_charged"],3)
        response=Response(b"abc");response.headers["Content-Length"]="9"
        with self.assertRaisesRegex(OSError,"truncated"):BudgetedResponse(response,budget).read(10)

    def test_two_workers_share_the_same_bound(self):
        budget=BodyBudget(100,chunk_bytes=7);responses=[Response(bytes(80)),Response(bytes(80))]
        def run(response):
            try:return len(BudgetedResponse(response,budget).read(81))
            except BodyBudgetExhausted:return None
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run,responses))
        self.assertEqual(sum(r.file.tell() for r in responses),100)
        self.assertEqual(budget.snapshot()["body_bytes_charged"],100)

    def test_actual_paced_downloader_retry_keeps_partial_read_accounting(self):
        from t41_temporal_downloads import PacedDownloader
        class Clock:
            t=0.
            def now(self):return self.t
            def sleep(self,seconds):self.t+=seconds
        class BrokenAfterOne(Response):
            def read(self,size):
                if self.read_sizes:raise OSError("explicit fixture interrupted body")
                return super().read(size)
        responses=[BrokenAfterOne(b"12345678"),Response(b"abcdefgh")]
        clock=Clock();budget=BodyBudget(16,chunk_bytes=4)
        def open_fixture(request,**kwargs):return responses.pop(0)
        paced=PacedDownloader(requests_per_second=2,max_attempts=2,timeout=4,max_elapsed=20,
             opener=BudgetedOpener(open_fixture,budget),monotonic=clock.now,wall_clock=clock.now,sleep=clock.sleep)
        result=paced.fetch("https://example.invalid/synthetic",32*1024*1024)
        self.assertEqual(result.body,b"abcdefgh");self.assertEqual(result.attempts,2)
        self.assertEqual(paced.snapshot()["retries"],1)
        self.assertEqual(budget.snapshot()["body_bytes_returned"],12)
        self.assertEqual(budget.snapshot()["failed_read_reservations_bytes"],4)
        self.assertEqual(budget.snapshot()["body_bytes_charged"],16)

    def test_unbounded_read_and_invalid_budget_refused(self):
        with self.assertRaises(ValueError):BodyBudget(-1)
        with self.assertRaises(ValueError):BodyBudget(True)
        with self.assertRaises(ValueError):BudgetedResponse(Response(b"x"),BodyBudget(2)).read(-1)


if __name__=="__main__":unittest.main()
