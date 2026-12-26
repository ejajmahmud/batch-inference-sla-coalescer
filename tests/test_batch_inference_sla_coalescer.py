"""Unit tests for batch-inference-sla-coalescer."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from batch_inference_sla_coalescer import (
    BatchCoalescerError,
    BatchRequest,
    CoalescerPolicy,
    coalesce_batch_requests,
)
from batch_inference_sla_coalescer.cli import main as cli_main


class TestBatchInferenceSLACoalescer(unittest.TestCase):
    def test_similar_requests_coalesce_with_50pct_savings(self):
        reqs = [
            BatchRequest("a", "m1", 1000, 200, 0, 100000, 0.04),
            BatchRequest("b", "m1", 1100, 220, 200, 100000, 0.04),
        ]
        plan = coalesce_batch_requests(reqs, CoalescerPolicy(batch_turnaround_ms=30000, batch_discount_rate=0.5))
        self.assertEqual(len(plan.batches), 1)
        self.assertEqual(plan.batched_requests, 2)
        self.assertAlmostEqual(plan.total_savings_usd, 0.04, places=6)
        self.assertAlmostEqual(plan.sla_compliance_rate, 1.0)

    def test_urgent_sla_routes_to_sync_fallback(self):
        reqs = [
            BatchRequest("urgent", "m1", 800, 100, 0, 5000, 0.02),
            BatchRequest("async", "m1", 800, 100, 0, 80000, 0.02),
        ]
        plan = coalesce_batch_requests(reqs, CoalescerPolicy(batch_turnaround_ms=30000))
        self.assertEqual(plan.sync_fallback_ids, ("urgent",))
        self.assertEqual(plan.batched_requests, 1)
        self.assertAlmostEqual(plan.sla_compliance_rate, 1.0)

    def test_length_spread_and_model_split_batches(self):
        reqs = [
            BatchRequest("short", "m1", 300, 100, 0, 90000, 0.01),
            BatchRequest("long", "m1", 3000, 500, 0, 90000, 0.05),
            BatchRequest("other", "m2", 300, 100, 0, 90000, 0.01),
        ]
        plan = coalesce_batch_requests(reqs, CoalescerPolicy(max_length_spread_ratio=2.0))
        self.assertEqual(len(plan.batches), 3)

    def test_wait_window_splits_distant_arrivals(self):
        reqs = [
            BatchRequest("r1", "m1", 500, 100, 0, 100000, 0.01),
            BatchRequest("r2", "m1", 500, 100, 20000, 100000, 0.01),
        ]
        plan = coalesce_batch_requests(reqs, CoalescerPolicy(max_wait_window_ms=3000))
        self.assertEqual(len(plan.batches), 2)

    def test_invalid_inputs_raise_error(self):
        with self.assertRaises(BatchCoalescerError):
            coalesce_batch_requests([])
        with self.assertRaises(BatchCoalescerError):
            BatchRequest("x", "m1", 100, 100, 1000, 500, 0.01)
        r = BatchRequest("dup", "m1", 100, 100, 0, 50000, 0.01)
        with self.assertRaises(BatchCoalescerError):
            coalesce_batch_requests([r, r])

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        demo = json.loads(buf.getvalue())
        self.assertTrue(demo["demo"])
        self.assertEqual(demo["plan"]["sync_fallback_ids"], ["req-4"])

        payload = {
            "requests": [
                {"request_id": "q1", "model": "m", "input_tokens": 500, "max_output_tokens": 100, "arrival_ms": 0, "sla_deadline_ms": 90000, "sync_cost_usd": 0.02},
                {"request_id": "q2", "model": "m", "input_tokens": 520, "max_output_tokens": 110, "arrival_ms": 100, "sla_deadline_ms": 90000, "sync_cost_usd": 0.02},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "batch.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            res = json.loads(out.getvalue())
            self.assertEqual(res["batched_requests"], 2)


if __name__ == "__main__":
    unittest.main()
