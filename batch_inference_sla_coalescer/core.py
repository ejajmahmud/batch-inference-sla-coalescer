"""Size-, model-, and deadline-aligned LLM micro-batch coalescing with 50% batch savings."""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


class BatchCoalescerError(ValueError):
    """Raised when batch requests or coalescer policies contain invalid parameters."""


@dataclass(frozen=True)
class BatchRequest:
    """Single asynchronous LLM inference request with cost and deadline metadata."""

    request_id: str
    model: str
    input_tokens: int
    max_output_tokens: int
    arrival_ms: int
    sla_deadline_ms: int
    sync_cost_usd: float

    def __post_init__(self) -> None:
        if not self.request_id or not self.model:
            raise BatchCoalescerError("request_id and model must be non-empty.")
        if self.input_tokens <= 0 or self.max_output_tokens <= 0:
            raise BatchCoalescerError("input_tokens and max_output_tokens must be positive.")
        if self.arrival_ms < 0 or self.sla_deadline_ms <= self.arrival_ms:
            raise BatchCoalescerError("sla_deadline_ms must exceed arrival_ms (>= 0).")
        if self.sync_cost_usd < 0:
            raise BatchCoalescerError("sync_cost_usd cannot be negative.")

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.max_output_tokens


@dataclass(frozen=True)
class CoalescerPolicy:
    """Constraints governing micro-batch formation, padding, and SLA fallback."""

    batch_turnaround_ms: int = 30000
    batch_discount_rate: float = 0.50
    max_batch_requests: int = 64
    max_batch_tokens: int = 131072
    max_length_spread_ratio: float = 2.0
    max_wait_window_ms: int = 5000

    def __post_init__(self) -> None:
        if self.batch_turnaround_ms <= 0 or self.max_batch_requests < 1 or self.max_batch_tokens <= 0:
            raise BatchCoalescerError("Turnaround, max_batch_requests, and max_batch_tokens must be positive.")
        if not (0.0 <= self.batch_discount_rate < 1.0):
            raise BatchCoalescerError("batch_discount_rate must be in [0.0, 1.0).")
        if self.max_length_spread_ratio < 1.0 or self.max_wait_window_ms < 0:
            raise BatchCoalescerError("max_length_spread_ratio >= 1.0 and max_wait_window_ms >= 0 required.")


@dataclass(frozen=True)
class CoalescedBatch:
    """Single model- and deadline-aligned micro-batch ready for batch API submission."""

    batch_id: str
    model: str
    request_ids: Tuple[str, ...]
    dispatch_ms: int
    latest_safe_completion_ms: int
    estimated_completion_ms: int
    total_actual_tokens: int
    max_seq_tokens: int
    padding_efficiency: float
    sync_cost_usd: float
    batch_cost_usd: float
    savings_usd: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "model": self.model,
            "request_ids": list(self.request_ids),
            "dispatch_ms": self.dispatch_ms,
            "latest_safe_completion_ms": self.latest_safe_completion_ms,
            "estimated_completion_ms": self.estimated_completion_ms,
            "total_actual_tokens": self.total_actual_tokens,
            "max_seq_tokens": self.max_seq_tokens,
            "padding_efficiency": round(self.padding_efficiency, 4),
            "sync_cost_usd": round(self.sync_cost_usd, 6),
            "batch_cost_usd": round(self.batch_cost_usd, 6),
            "savings_usd": round(self.savings_usd, 6),
        }


@dataclass(frozen=True)
class CoalescedBatchPlan:
    """Full coalescing plan across all submitted async requests."""

    total_requests: int
    batched_requests: int
    sync_fallback_ids: Tuple[str, ...]
    batches: Tuple[CoalescedBatch, ...]
    baseline_sync_cost_usd: float
    projected_total_cost_usd: float
    total_savings_usd: float
    savings_pct: float
    mean_padding_efficiency: float
    sla_compliance_rate: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "batched_requests": self.batched_requests,
            "sync_fallback_ids": list(self.sync_fallback_ids),
            "batches": [b.to_dict() for b in self.batches],
            "baseline_sync_cost_usd": round(self.baseline_sync_cost_usd, 6),
            "projected_total_cost_usd": round(self.projected_total_cost_usd, 6),
            "total_savings_usd": round(self.total_savings_usd, 6),
            "savings_pct": round(self.savings_pct, 2),
            "mean_padding_efficiency": round(self.mean_padding_efficiency, 4),
            "sla_compliance_rate": round(self.sla_compliance_rate, 4),
        }


def _finalize_batch(
    batch_num: int,
    model: str,
    items: List[BatchRequest],
    policy: CoalescerPolicy,
) -> CoalescedBatch:
    dispatch_ms = max(r.arrival_ms for r in items)
    min_deadline = min(r.sla_deadline_ms for r in items)
    est_complete = dispatch_ms + policy.batch_turnaround_ms
    total_tokens = sum(r.total_tokens for r in items)
    max_seq = max(r.total_tokens for r in items)
    padded_tokens = max_seq * len(items)
    pad_eff = total_tokens / float(max(padded_tokens, 1))
    sync_cost = sum(r.sync_cost_usd for r in items)
    batch_cost = sync_cost * (1.0 - policy.batch_discount_rate)
    return CoalescedBatch(
        batch_id=f"batch-{batch_num:03d}",
        model=model,
        request_ids=tuple(r.request_id for r in items),
        dispatch_ms=dispatch_ms,
        latest_safe_completion_ms=min_deadline,
        estimated_completion_ms=est_complete,
        total_actual_tokens=total_tokens,
        max_seq_tokens=max_seq,
        padding_efficiency=pad_eff,
        sync_cost_usd=sync_cost,
        batch_cost_usd=batch_cost,
        savings_usd=sync_cost - batch_cost,
    )


def coalesce_batch_requests(
    requests: Sequence[BatchRequest],
    policy: Optional[CoalescerPolicy] = None,
) -> CoalescedBatchPlan:
    """Group requests into model-, size-, and SLA-aligned micro-batches."""
    if not requests:
        raise BatchCoalescerError("At least one BatchRequest is required.")
    seen_ids = set()
    for r in requests:
        if r.request_id in seen_ids:
            raise BatchCoalescerError(f"Duplicate request_id: {r.request_id}")
        seen_ids.add(r.request_id)

    pol = policy or CoalescerPolicy()
    sync_fallbacks: List[BatchRequest] = []
    by_model: Dict[str, List[BatchRequest]] = {}

    for r in requests:
        # Must fit turnaround SLA and single-batch token cap to qualify for batch API
        if (r.arrival_ms + pol.batch_turnaround_ms > r.sla_deadline_ms) or (r.total_tokens > pol.max_batch_tokens):
            sync_fallbacks.append(r)
        else:
            by_model.setdefault(r.model, []).append(r)

    batches: List[CoalescedBatch] = []
    batch_counter = 1

    for model in sorted(by_model.keys()):
        # Sort by (total_tokens, arrival_ms, sla_deadline_ms) so similar-length prompts coalesce cleanly
        pool = sorted(
            by_model[model],
            key=lambda r: (r.total_tokens, r.arrival_ms, r.sla_deadline_ms, r.request_id),
        )
        current: List[BatchRequest] = []
        for req in pool:
            if not current:
                current.append(req)
                continue

            cand = current + [req]
            min_len = min(x.total_tokens for x in cand)
            max_len = max(x.total_tokens for x in cand)
            sum_tokens = sum(x.total_tokens for x in cand)
            dispatch_ms = max(x.arrival_ms for x in cand)
            min_arrival = min(x.arrival_ms for x in cand)
            min_deadline = min(x.sla_deadline_ms for x in cand)

            fits_count = len(cand) <= pol.max_batch_requests
            fits_tokens = sum_tokens <= pol.max_batch_tokens
            fits_spread = (max_len / float(min_len)) <= pol.max_length_spread_ratio
            fits_wait = (dispatch_ms - min_arrival) <= pol.max_wait_window_ms
            fits_sla = (dispatch_ms + pol.batch_turnaround_ms) <= min_deadline

            if fits_count and fits_tokens and fits_spread and fits_wait and fits_sla:
                current = cand
            else:
                batches.append(_finalize_batch(batch_counter, model, current, pol))
                batch_counter += 1
                current = [req]

        if current:
            batches.append(_finalize_batch(batch_counter, model, current, pol))
            batch_counter += 1

    baseline_cost = sum(r.sync_cost_usd for r in requests)
    sync_cost = sum(r.sync_cost_usd for r in sync_fallbacks)
    batch_cost = sum(b.batch_cost_usd for b in batches)
    projected_cost = sync_cost + batch_cost
    total_savings = baseline_cost - projected_cost
    savings_pct = (total_savings / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

    mean_pad = (
        sum(b.padding_efficiency for b in batches) / len(batches)
        if batches
        else 1.0
    )
    sla_ok_count = len(sync_fallbacks) + sum(
        len(b.request_ids) for b in batches if b.estimated_completion_ms <= b.latest_safe_completion_ms
    )

    return CoalescedBatchPlan(
        total_requests=len(requests),
        batched_requests=sum(len(b.request_ids) for b in batches),
        sync_fallback_ids=tuple(r.request_id for r in sync_fallbacks),
        batches=tuple(batches),
        baseline_sync_cost_usd=baseline_cost,
        projected_total_cost_usd=projected_cost,
        total_savings_usd=total_savings,
        savings_pct=savings_pct,
        mean_padding_efficiency=mean_pad,
        sla_compliance_rate=sla_ok_count / float(len(requests)),
    )
