"""Benchmark case materialization used by the formal protocol.

Execution and aggregation are intentionally not imported here: formal runs use
the unified S/M/Q controller rather than a fixed workflow portfolio runner.
"""

from agentic_solver.benchmark.cases import BenchmarkCaseSpec, list_medium_suite, list_small_suite, list_suite, materialize_case
from agentic_solver.benchmark.paper320 import (
    audit_paper320_manifest,
    list_paper320_workload_contract_suite,
)
from agentic_solver.benchmark.schemas import BenchmarkRunRecord

__all__ = [
    "BenchmarkCaseSpec",
    "BenchmarkRunRecord",
    "audit_paper320_manifest",
    "list_medium_suite",
    "list_paper320_workload_contract_suite",
    "list_small_suite",
    "list_suite",
    "materialize_case",
]
