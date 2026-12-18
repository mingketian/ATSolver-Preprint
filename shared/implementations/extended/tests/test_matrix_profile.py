from __future__ import annotations

import numpy as np

from agentic_solver.matrix_cases.case import MatrixCase
from agentic_solver.profiling.matrix_profile import profile_matrix
from agentic_solver.schemas import ProblemMetadata


def test_dense_symmetric_profile() -> None:
    case = MatrixCase("identity", np.eye(3), np.ones(3), ProblemMetadata(is_spd=True, is_symmetric=True))
    profile = profile_matrix(case)
    assert profile.symmetry_error == 0.0
    assert profile.nnz == 3
    assert profile.spd_confidence == "high"
    assert profile.zero_diagonal_count == 0
    assert profile.near_zero_diagonal_fraction == 0.0
    assert profile.diagonal_sign_pattern == "all_positive"
    assert profile.row_norm_ratio == 1.0
    assert profile.col_norm_ratio == 1.0


def test_profile_exposes_zero_diagonal_features() -> None:
    case = MatrixCase(
        "zero_diagonal",
        np.array([[0.0, 1.0], [1.0, 2.0]]),
        np.ones(2),
        ProblemMetadata(),
    )
    profile = profile_matrix(case)

    assert profile.zero_diagonal_count == 1
    assert profile.near_zero_diagonal_fraction == 0.5
    assert profile.diagonal_min_abs == 0.0
    assert profile.diagonal_sign_pattern == "contains_zero"


def test_profile_exposes_scaling_severity_features() -> None:
    case = MatrixCase(
        "badly_scaled",
        np.diag([1e-8, 1.0, 1e8]),
        np.ones(3),
        ProblemMetadata(),
    )
    profile = profile_matrix(case)

    assert profile.row_norm_ratio is not None and profile.row_norm_ratio > 1e12
    assert profile.col_norm_ratio is not None and profile.col_norm_ratio > 1e12
    assert profile.scaling_severity is not None and profile.scaling_severity > 1e12


def test_declared_nullspace_conflicts_with_a_full_rank_matrix() -> None:
    """``has_nullspace`` is published to the model, so it is checked like is_spd."""
    case = MatrixCase(
        "full_rank_claimed_singular",
        np.eye(3),
        np.ones(3),
        ProblemMetadata(has_nullspace=True),
    )
    assert "metadata_nullspace_but_matrix_full_rank" in profile_matrix(case).metadata_conflicts


def test_declared_full_rank_conflicts_with_a_singular_matrix() -> None:
    singular = np.array([[1.0, 0.0], [1.0, 0.0]])
    case = MatrixCase(
        "singular_claimed_full_rank",
        singular,
        np.array([1.0, 1.0]),
        ProblemMetadata(has_nullspace=False),
    )
    assert "metadata_full_rank_but_matrix_singular" in profile_matrix(case).metadata_conflicts


def test_truthful_nullspace_claim_raises_no_conflict() -> None:
    singular = np.array([[1.0, 0.0], [1.0, 0.0]])
    case = MatrixCase(
        "singular_claimed_singular",
        singular,
        np.array([1.0, 1.0]),
        ProblemMetadata(has_nullspace=True),
    )
    assert profile_matrix(case).metadata_conflicts == []


def test_unverifiable_nullspace_claim_is_reported_not_dropped() -> None:
    """Above the dense limit the rank check is skipped; silence would hide the claim."""
    import scipy.sparse as sp

    size = 200
    matrix = sp.eye(size, format="csr")
    case = MatrixCase(
        "large_declared_singular",
        matrix,
        np.ones(size),
        ProblemMetadata(has_nullspace=True),
    )
    profile = profile_matrix(case)
    assert profile.numerical_nullity_estimate is None
    assert profile.metadata_conflicts == []
    assert "declared_nullspace_unverified_dense_rank_check_skipped" in profile.profile_warnings
