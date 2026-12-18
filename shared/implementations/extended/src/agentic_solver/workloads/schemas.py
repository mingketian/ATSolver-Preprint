"""Typed V3 workload schemas for repeated sparse linear solve optimization."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.benchmark.schemas import MultiRHSRunRecord
from agentic_solver.schemas import ProblemMetadata, StrictModel

WorkloadSequenceType = Literal["single_rhs", "multi_rhs", "time_stepping", "parameter_sweep"]
SetupReuseMode = Literal["shared_setup", "no_reuse_rebuild_each_rhs"]
MemoryBudgetScope = Literal["total_solver_memory", "incremental_preconditioner_memory"]


class ExecutionBudget(StrictModel):
    """User and experiment constraints for a workload-level solve."""

    max_attempts: int | None = None
    max_total_time_sec: float | None = None
    max_setup_time_sec: float | None = None
    max_memory_bytes: int | None = None
    memory_budget_scope: MemoryBudgetScope = "total_solver_memory"
    target_tolerance: float = 1e-8
    allow_direct: bool | None = None
    prefer_iterative: bool | None = None


class RHSInstance(StrictModel):
    """One deterministic RHS member inside a repeated linear solve workload."""

    rhs_id: str
    seed: int
    role: Literal["base", "sample", "time_step", "parameter_sample"] = "sample"
    description: str | None = None


class LinearSolveWorkload(StrictModel):
    """A V3 scientific workload containing one matrix family and one or more solves."""

    workload_id: str
    family: str
    sequence_type: WorkloadSequenceType
    case_spec: BenchmarkCaseSpec | None = None
    matrix_source_type: Literal["benchmark", "direct", "matrix_file", "uri"] = "benchmark"
    matrix_uri: str | None = None
    rhs_uri: str | None = None
    natural_language_context: str | None = None
    rhs_instances: list[RHSInstance] = Field(default_factory=list)
    metadata: ProblemMetadata = Field(default_factory=ProblemMetadata)
    budget: ExecutionBudget = Field(default_factory=ExecutionBudget)
    description: str | None = None

    @model_validator(mode="after")
    def validate_workload_shape(self) -> "LinearSolveWorkload":
        """Require RHS members for repeated-RHS workloads."""
        if self.sequence_type == "multi_rhs" and len(self.rhs_instances) < 2:
            raise ValueError("multi_rhs workloads require at least two RHS instances")
        if self.sequence_type == "single_rhs" and not self.rhs_instances:
            self.rhs_instances = [RHSInstance(rhs_id="rhs0", seed=0, role="base")]
        if self.case_spec is None and self.matrix_source_type == "benchmark":
            raise ValueError("benchmark workloads require case_spec")
        if self.case_spec is None and self.matrix_source_type in {"matrix_file", "uri"} and not self.matrix_uri:
            raise ValueError("matrix_file/uri workloads require matrix_uri")
        return self

    @property
    def rhs_seeds(self) -> list[int]:
        """Return deterministic RHS seeds in execution order."""
        return [int(rhs.seed) for rhs in self.rhs_instances]

    @property
    def rhs_count(self) -> int:
        """Return the number of RHS vectors represented by this workload."""
        return len(self.rhs_instances)


class WorkloadRunSummary(StrictModel):
    """Cost and validation summary for one workflow on one workload."""

    workload_id: str
    workflow_id: str
    sequence_type: WorkloadSequenceType
    setup_reuse_mode: SetupReuseMode
    rhs_count: int
    accepted_rhs_count: int
    all_rhs_accepted: bool
    selection_time_sec: float = 0.0
    preprocess_total_sec: float = 0.0
    setup_total_sec: float = 0.0
    solve_total_sec: float = 0.0
    verify_total_sec: float = 0.0
    deployment_solver_time_sec: float = 0.0
    total_with_selection_time_sec: float = 0.0
    amortized_solver_sec_per_rhs: float = 0.0
    worst_true_relative_residual: float | None = None
    worst_residual_ratio_to_target: float | None = None
    primary_failure_counts: dict[str, int] = Field(default_factory=dict)
    preconditioner_handle_count: int = 0
    setup_reuse_observed: bool = False


class PreconditionerHandle(StrictModel):
    """Verifier-backed setup artifact that a workload policy may reuse or avoid."""

    handle_id: str
    cache_key: str
    workload_id: str
    workflow_id: str
    setup_reuse_mode: SetupReuseMode
    preconditioner_type: str
    scaling_type: str = "none"
    rhs_count: int
    valid_for_rhs_count: int
    accepted_rhs_count: int
    all_rhs_accepted: bool
    source_trace_id: str
    source_case_id: str
    setup_time_sec: float = 0.0
    preprocess_time_sec: float = 0.0
    memory_estimate_bytes: int | None = None
    incremental_preconditioner_memory_estimate_bytes: int | None = None
    factor_nnz: int | None = None
    fill_ratio: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PreconditionerCacheEntry(StrictModel):
    """Local evidence-memory entry derived only from validated workload execution."""

    handle: PreconditionerHandle
    positive_evidence_count: int = 0
    negative_evidence_count: int = 0
    best_amortized_solver_sec_per_rhs: float | None = None
    notes: list[str] = Field(default_factory=list)


class WorkloadRunResult(StrictModel):
    """Full workload run result with the existing per-RHS benchmark record attached."""

    workload: LinearSolveWorkload
    workflow_id: str
    setup_reuse_mode: SetupReuseMode
    multi_rhs_record: MultiRHSRunRecord
    summary: WorkloadRunSummary
    preconditioner_handles: list[PreconditionerHandle] = Field(default_factory=list)


class WorkloadReuseComparison(StrictModel):
    """Paired shared-setup vs no-reuse result for one workflow and workload."""

    workload_id: str
    workflow_id: str
    shared_setup: WorkloadRunResult
    no_reuse: WorkloadRunResult
    setup_time_saved_sec: float
    deployment_time_saved_sec: float
    amortized_time_saved_per_rhs_sec: float
    shared_setup_success: bool
    no_reuse_success: bool
