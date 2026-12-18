"""Core strict data models for matrices, workflows, traces, and validation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    """Return timezone-aware UTC time for trace records."""
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    """Create a short unique id with a human-readable prefix."""
    return f"{prefix}_{uuid4().hex[:12]}"


class StrictModel(BaseModel):
    """Pydantic base class that rejects unknown fields for reproducible artifacts."""

    model_config = ConfigDict(extra="forbid")


class ProblemMetadata(StrictModel):
    """Optional user/problem metadata used for ranking but never for overriding validation."""

    source: str | None = None
    family: str | None = None
    domain: str | None = None
    pde_family: str | None = None
    pde_type: str | None = None
    discretization: str | None = None
    boundary_condition: str | None = None
    matrix_origin: str | None = None
    trust_level: Literal["high", "medium", "low", "unknown"] = "unknown"
    is_spd: bool | None = None
    is_symmetric: bool | None = None
    is_indefinite: bool | None = None
    is_graph_laplacian: bool | None = None
    expected_ill_conditioned: bool | None = None
    multiple_rhs: bool | None = None
    has_block_structure: bool | None = None
    has_nullspace: bool | None = None
    budget: int | None = None
    max_solver_time_sec: float | None = None
    memory_limit_bytes: int | None = None
    allow_direct: bool | None = None
    prefer_iterative: bool | None = None
    target_accuracy: float | None = None
    available_backends: list[str] = Field(default_factory=list)
    risk_tolerance: Literal["conservative", "balanced", "aggressive", "unknown"] = "unknown"
    notes: str | None = None


class MatrixCaseSpec(StrictModel):
    """Serializable reference to one matrix case and optional metadata."""

    case_id: str
    matrix_uri: str | None = None
    rhs_uri: str | None = None
    metadata: ProblemMetadata = Field(default_factory=ProblemMetadata)


class MatrixProfile(StrictModel):
    """Computed matrix features and confidence flags consumed by agents."""

    case_id: str
    n_rows: int | None = None
    n_cols: int | None = None
    nnz: int | None = None
    sparsity: float | None = None
    symmetry_error: float | None = None
    diagonal_dominance_score: float | None = None
    zero_diagonal_count: int | None = None
    near_zero_diagonal_fraction: float | None = None
    diagonal_min_abs: float | None = None
    diagonal_sign_pattern: str | None = None
    row_norm_stats: dict[str, float] = Field(default_factory=dict)
    col_norm_stats: dict[str, float] = Field(default_factory=dict)
    row_norm_ratio: float | None = None
    col_norm_ratio: float | None = None
    scaling_severity: float | None = None
    condition_estimate: float | None = None
    eig_min_estimate: float | None = None
    eig_max_estimate: float | None = None
    rank_estimate: int | None = None
    augmented_rank_estimate: int | None = None
    numerical_nullity_estimate: int | None = None
    zero_row_count: int | None = None
    zero_row_nonzero_rhs_count: int | None = None
    structural_rhs_compatibility_status: Literal["compatible", "inconsistent", "unknown"] = "unknown"
    rhs_compatibility_residual: float | None = None
    rhs_compatibility_status: Literal["compatible", "inconsistent", "unknown"] = "unknown"
    graph_component_count: int | None = None
    graph_largest_component_fraction: float | None = None
    graph_degree_stats: dict[str, float] = Field(default_factory=dict)
    spd_confidence: Literal["high", "medium", "low", "unknown"] = "unknown"
    metadata_conflicts: list[str] = Field(default_factory=list)
    profile_warnings: list[str] = Field(default_factory=list)


class WorkflowSpec(StrictModel):
    """Complete executable solver/preconditioner/options configuration."""

    workflow_id: str
    backend: str
    solver: str
    preconditioner: str
    tolerance: float = 1e-8
    max_iterations: int = 1000
    options: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    workflow_family: str | None = None
    preconditioner_family: str | None = None
    cost_tags: list[str] = Field(default_factory=list)


class SolverActionSpec(StrictModel):
    """One typed solver/preconditioner action inside a verifier-executed policy."""

    solver: str
    preconditioner: str = "none"
    backend: str = "scipy_pyamg"
    scaling: Literal["none", "row", "column", "row_column"] = "none"
    restart: int | None = None
    maxiter: int | None = None
    tolerance_hint: float | None = None
    preconditioner_options: dict[str, Any] = Field(default_factory=dict)


class SolverPolicyDiagnostics(StrictModel):
    """Hard and soft constraints attached to a typed solver policy."""

    memory_limit_bytes: int | None = None
    max_solver_time_sec: float | None = None
    allow_direct: bool | None = None
    prefer_iterative: bool | None = None
    target_accuracy: float | None = None


class SolverPolicyPreprocess(StrictModel):
    """Policy-level preprocessing choices applied before a solver action."""

    scaling: Literal["none", "row", "column", "row_column"] = "none"


class SolverPolicyWorkloadStrategy(StrictModel):
    """Typed workload-level execution intent attached to a solver policy.

    The controller, not the LLM, decides the actual workload type from data.
    These fields let the provider express preferences that the controller can
    validate against user constraints and measured evidence.
    """

    setup_reuse: Literal["auto", "shared_setup", "no_reuse_rebuild_each_rhs"] = "auto"
    budget_strategy: Literal["auto", "cheap_first", "setup_investment", "robust_first"] = "auto"
    repair_strategy: Literal["enabled", "disabled"] = "enabled"
    stop_after_first_validated_success: bool = True


class SolverPolicy(StrictModel):
    """Typed PLAN-style policy proposed by agents and executed only by trusted tools."""

    diagnostics: SolverPolicyDiagnostics = Field(default_factory=SolverPolicyDiagnostics)
    preprocess: SolverPolicyPreprocess = Field(default_factory=SolverPolicyPreprocess)
    workload_strategy: SolverPolicyWorkloadStrategy = Field(default_factory=SolverPolicyWorkloadStrategy)
    primary: SolverActionSpec
    fallbacks: list[SolverActionSpec] = Field(default_factory=list)
    rationale: str | None = None


class ExecutionTrace(StrictModel):
    """Telemetry emitted by one concrete solver workflow execution."""

    trace_id: str = Field(default_factory=lambda: new_id("trace"))
    case_id: str
    workflow_id: str
    status: Literal["completed", "exception", "timeout", "fake", "dependency_missing", "invalid_workflow"] = "fake"
    setup_time_sec: float | None = None
    solve_time_sec: float | None = None
    verify_time_sec: float | None = None
    preprocess_time_sec: float | None = None
    solver_time_sec: float | None = None
    total_time_sec: float = 0.0
    iterations: int | None = None
    matvec_count: int | None = None
    preconditioner_apply_count: int | None = None
    residual_history: list[float] = Field(default_factory=list)
    final_reported_residual: float | None = None
    true_relative_residual: float | None = None
    convergence_reason: str | None = None
    exception_type: str | None = None
    exception_message: str | None = None
    memory_peak_mb: float | None = None
    memory_estimate_bytes: int | None = None
    factor_nnz: int | None = None
    fill_ratio: float | None = None
    preconditioner_metadata: dict[str, Any] = Field(default_factory=dict)
    target_tolerance: float | None = None
    residual_ratio_to_target: float | None = None
    raw_log_path: str | None = None


class ValidationResult(StrictModel):
    """Fail-closed validator result for one solver attempt."""

    trace_id: str
    accepted: bool
    validator_status: Literal["accepted", "rejected", "inconclusive"]
    true_residual_ok: bool
    finite_solution_ok: bool
    method_assumptions_ok: bool
    timeout_ok: bool
    memory_ok: bool
    reasons: list[str] = Field(default_factory=list)


class FailureLabel(StrictModel):
    """Typed failure label derived from execution trace and validation outcome."""

    trace_id: str
    primary_failure: str
    secondary_failures: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)


class ToolSpec(StrictModel):
    """Structured description of an agent-callable tool."""

    name: str
    description: str
    permission: str = "read"
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)


class ToolRequest(StrictModel):
    """One requested tool invocation."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolCallRecord(StrictModel):
    """Executed tool call record with output, timing, and error state."""

    call_id: str = Field(default_factory=lambda: new_id("tool"))
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] | None = None
    status: Literal["success", "error", "denied"] = "success"
    error: str | None = None
    started_at: datetime = Field(default_factory=utc_now)
    ended_at: datetime | None = None
    duration_sec: float | None = None


class AgentStep(StrictModel):
    """Low-level step event from an agent loop."""

    step_id: str = Field(default_factory=lambda: new_id("step"))
    case_id: str
    tool_request: ToolRequest | None = None
    tool_record: ToolCallRecord | None = None
    note: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class ControllerDecision(StrictModel):
    """Controller action choice under a finite solver-attempt budget."""

    decision_id: str = Field(default_factory=lambda: new_id("decision"))
    case_id: str
    selected_workflow_id: str | None = None
    action: str
    reasons: list[str] = Field(default_factory=list)
    remaining_budget: int | None = None
