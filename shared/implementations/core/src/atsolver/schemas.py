from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProblemMetadata(StrictModel):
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


class MatrixProfile(StrictModel):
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
    solver: str
    preconditioner: str = "none"
    backend: str = "scipy_pyamg"
    scaling: Literal["none", "row", "column", "row_column"] = "none"
    restart: int | None = None
    maxiter: int | None = None
    tolerance_hint: float | None = None
    preconditioner_options: dict[str, Any] = Field(default_factory=dict)
