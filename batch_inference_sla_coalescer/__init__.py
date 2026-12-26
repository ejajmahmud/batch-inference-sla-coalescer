"""Batch Inference SLA Coalescer for cost-saving deadline-aligned micro-batching."""
from .core import (
    BatchCoalescerError,
    BatchRequest,
    CoalescedBatch,
    CoalescedBatchPlan,
    CoalescerPolicy,
    coalesce_batch_requests,
)

__version__ = "0.1.0"
__all__ = [
    "BatchCoalescerError",
    "BatchRequest",
    "CoalescedBatch",
    "CoalescedBatchPlan",
    "CoalescerPolicy",
    "coalesce_batch_requests",
]
