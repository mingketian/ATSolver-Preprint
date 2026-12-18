from __future__ import annotations

from pydantic import Field, model_validator

from agentic_solver.schemas import (
    ExecutionTrace,
    FailureLabel,
    MatrixProfile,
    ProblemMetadata,
    StrictModel,
    ValidationResult,
    WorkflowSpec,
)


class BenchmarkRunRecord(StrictModel):
    benchmark_id: str
    case_id: str
    workflow_id: str
    problem_metadata: ProblemMetadata = Field(default_factory=ProblemMetadata)
    matrix_profile: MatrixProfile
    workflow: WorkflowSpec
    execution_trace: ExecutionTrace
    validation_result: ValidationResult
    failure_label: FailureLabel
    execution_cost_sec: float = 0.0
    residual_history_summary: dict[str, float] = Field(default_factory=dict)
    cost_summary: dict[str, float | int | None] = Field(default_factory=dict)
    validator_residual: float | None = None
    residual_ratio_to_target: float | None = None
    accepted: bool = False
    primary_failure: str | None = None
    secondary_failures: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def populate_telemetry_fields(self) -> "BenchmarkRunRecord":
        trace = self.execution_trace
        residuals = [float(value) for value in trace.residual_history if value is not None]
        if not self.residual_history_summary:
            self.residual_history_summary = {
                "count": float(len(residuals)),
                "first": residuals[0] if residuals else 0.0,
                "last": residuals[-1] if residuals else 0.0,
                "min": min(residuals) if residuals else 0.0,
                "max": max(residuals) if residuals else 0.0,
            }
        self.execution_cost_sec = float(trace.total_time_sec or 0.0)
        if not self.cost_summary:
            self.cost_summary = {
                "preprocess_time_sec": trace.preprocess_time_sec,
                "setup_time_sec": trace.setup_time_sec,
                "solve_time_sec": trace.solve_time_sec,
                "verify_time_sec": trace.verify_time_sec,
                "solver_time_sec": trace.solver_time_sec,
                "total_time_sec": trace.total_time_sec,
                "matvec_count": trace.matvec_count,
                "preconditioner_apply_count": trace.preconditioner_apply_count,
                "memory_estimate_bytes": trace.memory_estimate_bytes,
                "factor_nnz": trace.factor_nnz,
                "fill_ratio": trace.fill_ratio,
            }
        self.validator_residual = trace.true_relative_residual
        self.residual_ratio_to_target = trace.residual_ratio_to_target
        self.accepted = bool(self.validation_result.accepted)
        self.primary_failure = self.failure_label.primary_failure
        self.secondary_failures = list(self.failure_label.secondary_failures)
        return self


class MultiRHSRunRecord(StrictModel):
    """Benchmark record for one matrix solved against multiple RHS vectors."""

    benchmark_id: str
    case_id: str
    workflow_id: str
    rhs_seeds: list[int]
    rhs_count: int
    problem_metadata: ProblemMetadata = Field(default_factory=ProblemMetadata)
    matrix_profile: MatrixProfile
    workflow: WorkflowSpec
    records: list[BenchmarkRunRecord]
    setup_reuse_mode: str = "actual_shared_setup"
    selection_time_sec: float = 0.0
    preprocess_once_sec: float = 0.0
    setup_once_sec: float = 0.0
    solve_total_sec: float = 0.0
    verify_total_sec: float = 0.0
    deployment_solver_time_sec: float = 0.0
    total_with_selection_time_sec: float = 0.0
    amortized_solver_sec_per_rhs: float = 0.0
    accepted_rhs_count: int = 0
    all_rhs_accepted: bool = False
    worst_true_relative_residual: float | None = None
    worst_residual_ratio_to_target: float | None = None
    failure_counts: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def populate_multi_rhs_summary(self) -> "MultiRHSRunRecord":
        self.rhs_count = int(self.rhs_count or len(self.records))
        self.accepted_rhs_count = sum(1 for record in self.records if record.accepted)
        self.all_rhs_accepted = self.accepted_rhs_count == self.rhs_count and self.rhs_count > 0
        if self.preprocess_once_sec == 0.0:
            self.preprocess_once_sec = sum(float(record.execution_trace.preprocess_time_sec or 0.0) for record in self.records)
        if self.setup_once_sec == 0.0:
            self.setup_once_sec = sum(float(record.execution_trace.setup_time_sec or 0.0) for record in self.records)
        if self.solve_total_sec == 0.0:
            self.solve_total_sec = sum(float(record.execution_trace.solve_time_sec or 0.0) for record in self.records)
        if self.verify_total_sec == 0.0:
            self.verify_total_sec = sum(float(record.execution_trace.verify_time_sec or 0.0) for record in self.records)
        self.deployment_solver_time_sec = self.preprocess_once_sec + self.setup_once_sec + self.solve_total_sec
        self.total_with_selection_time_sec = self.selection_time_sec + self.deployment_solver_time_sec
        if self.rhs_count > 0:
            self.amortized_solver_sec_per_rhs = self.deployment_solver_time_sec / self.rhs_count
        residuals = [
            float(record.execution_trace.true_relative_residual)
            for record in self.records
            if record.execution_trace.true_relative_residual is not None
        ]
        ratios = [
            float(record.execution_trace.residual_ratio_to_target)
            for record in self.records
            if record.execution_trace.residual_ratio_to_target is not None
        ]
        self.worst_true_relative_residual = max(residuals) if residuals else None
        self.worst_residual_ratio_to_target = max(ratios) if ratios else None
        if not self.failure_counts:
            counts: dict[str, int] = {}
            for record in self.records:
                key = record.primary_failure or "unknown"
                counts[key] = counts.get(key, 0) + 1
            self.failure_counts = counts
        return self
