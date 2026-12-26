"""CLI entrypoint for batch-inference-sla-coalescer."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import BatchCoalescerError, BatchRequest, CoalescerPolicy, coalesce_batch_requests


def _demo_payload() -> Dict[str, Any]:
    return {
        "policy": {"batch_turnaround_ms": 30000, "batch_discount_rate": 0.50, "max_length_spread_ratio": 2.0},
        "requests": [
            {"request_id": "req-1", "model": "gpt-5-mini", "input_tokens": 950, "max_output_tokens": 200, "arrival_ms": 0, "sla_deadline_ms": 90000, "sync_cost_usd": 0.020},
            {"request_id": "req-2", "model": "gpt-5-mini", "input_tokens": 1100, "max_output_tokens": 250, "arrival_ms": 400, "sla_deadline_ms": 95000, "sync_cost_usd": 0.024},
            {"request_id": "req-3", "model": "gpt-5-mini", "input_tokens": 4200, "max_output_tokens": 600, "arrival_ms": 200, "sla_deadline_ms": 120000, "sync_cost_usd": 0.080},
            {"request_id": "req-4", "model": "gpt-5-mini", "input_tokens": 700, "max_output_tokens": 150, "arrival_ms": 100, "sla_deadline_ms": 5000, "sync_cost_usd": 0.015},
        ],
    }


def _run_from_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    reqs = [BatchRequest(**r) for r in data.get("requests") or []]
    pol = CoalescerPolicy(**(data.get("policy") or {}))
    return coalesce_batch_requests(reqs, pol).to_dict()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="batch-inference-sla-coalescer",
        description="Coalesce async LLM requests into SLA-aligned micro-batches.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in SLA coalescing demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with requests and optional policy")
    args = parser.parse_args(argv)

    if args.demo:
        print(json.dumps({"demo": True, "plan": _run_from_dict(_demo_payload())}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <file.json> or --demo")

    try:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise BatchCoalescerError("JSON root must be an object.")
        out = _run_from_dict(raw)
    except (OSError, json.JSONDecodeError, TypeError, BatchCoalescerError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
