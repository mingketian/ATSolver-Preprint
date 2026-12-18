from __future__ import annotations

from agentic_linear_solver.hypre_native_session_backend import (
    _residual_metrics_agree,
    _solve_acceptance,
)


def test_residual_crosscheck_allows_only_roundoff_scale_disagreement() -> None:
    assert _residual_metrics_agree(
        operator_frobenius_norm=1.0e12,
        max_row_nnz=100,
        dimension=10_000,
        solution_norm=1.0e4,
        rhs_floor=1.0e-30,
        python_residual_norm=1.0e-8,
        python_rhs_norm=1.0,
        python_relative_residual=1.0e-8,
        native_residual_norm=1.0001e-8,
        native_rhs_norm=1.0,
        native_relative_residual=1.0001e-8,
    )


def test_residual_crosscheck_rejects_disagreement_beyond_roundoff_bound() -> None:
    assert not _residual_metrics_agree(
        operator_frobenius_norm=10.0,
        max_row_nnz=5,
        dimension=100,
        solution_norm=2.0,
        rhs_floor=1.0e-30,
        python_residual_norm=1.0e-8,
        python_rhs_norm=1.0,
        python_relative_residual=1.0e-8,
        native_residual_norm=1.0e-5,
        native_rhs_norm=1.0,
        native_relative_residual=1.0e-5,
    )


def test_residual_crosscheck_rejects_internally_inconsistent_native_ratio() -> None:
    assert not _residual_metrics_agree(
        operator_frobenius_norm=10.0,
        max_row_nnz=5,
        dimension=100,
        solution_norm=2.0,
        rhs_floor=1.0e-30,
        python_residual_norm=1.0e-8,
        python_rhs_norm=1.0,
        python_relative_residual=1.0e-8,
        native_residual_norm=1.0e-8,
        native_rhs_norm=1.0,
        native_relative_residual=2.0e-8,
    )


def test_acceptance_requires_both_independent_verifiers() -> None:
    assert _solve_acceptance(
        status="success", native_verified=True, residual_verified=True
    )
    assert not _solve_acceptance(
        status="success", native_verified=True, residual_verified=False
    )
    assert not _solve_acceptance(
        status="success", native_verified=False, residual_verified=True
    )
    assert not _solve_acceptance(
        status="nonconvergence", native_verified=True, residual_verified=True
    )
