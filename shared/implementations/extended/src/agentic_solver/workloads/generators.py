"""Deterministic workload generators for V3 repeated linear solve experiments."""

from __future__ import annotations

from agentic_solver.benchmark.cases import BenchmarkCaseSpec, list_suite
from agentic_solver.schemas import ProblemMetadata
from agentic_solver.workloads.schemas import ExecutionBudget, LinearSolveWorkload, RHSInstance


def multi_rhs_workload_from_case_spec(
    case_spec: BenchmarkCaseSpec,
    rhs_seeds: list[int] | None = None,
    workload_id: str | None = None,
    family: str | None = None,
    metadata: ProblemMetadata | None = None,
    budget: ExecutionBudget | None = None,
) -> LinearSolveWorkload:
    """Create a repeated-RHS workload from an existing benchmark case spec."""
    seeds = list(rhs_seeds or [0, 1, 2, 3])
    if len(seeds) < 2:
        raise ValueError("multi-RHS workloads require at least two seeds")
    merged_metadata = metadata or _metadata_from_case_spec(case_spec, family=family)
    return LinearSolveWorkload(
        workload_id=workload_id or f"wl_multi_rhs_{case_spec.case_id}",
        family=family or str(merged_metadata.family or case_spec.case_id),
        sequence_type="multi_rhs",
        case_spec=case_spec,
        rhs_instances=[
            RHSInstance(rhs_id=f"rhs{index}", seed=int(seed), role="base" if index == 0 else "sample")
            for index, seed in enumerate(seeds)
        ],
        metadata=merged_metadata,
        budget=budget or ExecutionBudget(target_tolerance=float(merged_metadata.target_accuracy or 1e-8)),
        description="Same matrix, multiple deterministic RHS vectors; used to study setup amortization.",
    )


def multi_rhs_workloads_from_suite(
    suite: str = "multi_rhs",
    rhs_seeds: list[int] | None = None,
) -> list[LinearSolveWorkload]:
    """Convert an existing benchmark suite into V3 multi-RHS workloads."""
    return [
        multi_rhs_workload_from_case_spec(
            case_spec=case_spec,
            rhs_seeds=rhs_seeds,
            workload_id=f"wl_{suite}_{case_spec.case_id}",
            family=f"{suite}:{case_spec.case_id}",
        )
        for case_spec in list_suite(suite)
    ]


def _metadata_from_case_spec(case_spec: BenchmarkCaseSpec, family: str | None = None) -> ProblemMetadata:
    """Build workload metadata from benchmark metadata without losing user constraints."""
    payload = dict(case_spec.params.get("metadata") or {})
    payload.setdefault("source", "v3_workload_generator")
    payload["family"] = family or str(payload.get("family") or case_spec.case_id)
    payload["multiple_rhs"] = True
    return ProblemMetadata(**payload)
