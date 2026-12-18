from __future__ import annotations

import numpy as np

from agentic_solver.dependencies import networkx_available, scipy_available
from agentic_solver.matrix_cases.case import MatrixCase
from agentic_solver.matrix_cases.generators import (
    generate_bad_case,
    generate_shifted_graph_laplacian,
    generate_symmetric_indefinite,
)
from agentic_solver.profiling import matrix_profile
from agentic_solver.profiling.matrix_profile import profile_matrix
from agentic_solver.schemas import ProblemMetadata


def test_shifted_graph_laplacian_profile_has_graph_features_if_dependencies_available() -> None:
    if not scipy_available() or not networkx_available():
        return
    case = generate_shifted_graph_laplacian("two_component_graph", n=12, shift=1e-2, components=2)
    profile = profile_matrix(case)

    assert profile.graph_component_count == 2
    assert profile.graph_largest_component_fraction == 0.5
    assert profile.graph_degree_stats["max"] >= 1.0
    assert profile.condition_estimate is not None
    assert profile.eig_min_estimate is not None and profile.eig_min_estimate > 0.0
    assert profile.spd_confidence == "high"


def test_symmetric_indefinite_profile_has_extreme_eigenvalue_signs_if_scipy_available() -> None:
    if not scipy_available():
        return
    case = generate_symmetric_indefinite("indefinite", n=20)
    profile = profile_matrix(case)

    assert profile.symmetry_error == 0.0
    assert profile.spd_confidence == "low"
    assert profile.eig_min_estimate is not None and profile.eig_min_estimate < 0.0
    assert profile.eig_max_estimate is not None and profile.eig_max_estimate > 0.0
    assert profile.condition_estimate is not None


def test_spd_metadata_conflict_detects_nonpositive_eigenvalue_if_scipy_available() -> None:
    if not scipy_available():
        return
    case = generate_symmetric_indefinite("indefinite_metadata_conflict", n=20)
    case.metadata = ProblemMetadata(
        family="metadata_conflict_symmetric_indefinite",
        is_spd=True,
        is_symmetric=True,
        trust_level="high",
        notes="Intentionally incorrect metadata claims SPD.",
    )
    profile = profile_matrix(case)

    assert "metadata_spd_but_matrix_has_nonpositive_eigenvalue" in profile.metadata_conflicts
    assert profile.spd_confidence == "low"


def test_inconsistent_singular_system_reports_rhs_incompatibility_if_scipy_available() -> None:
    if not scipy_available():
        return
    case = generate_bad_case("bad_inconsistent")
    profile = profile_matrix(case)

    assert profile.rank_estimate == 2
    assert profile.augmented_rank_estimate == 3
    assert profile.numerical_nullity_estimate == 1
    assert profile.rhs_compatibility_status == "inconsistent"
    assert profile.rhs_compatibility_residual is not None
    assert profile.rhs_compatibility_residual > 0.5
    assert any("rhs_inconsistent_min_relative_residual" in warning for warning in profile.profile_warnings)


def test_zero_row_nonzero_rhs_reports_structural_incompatibility() -> None:
    case = MatrixCase(
        case_id="zero_row_nonzero_rhs",
        A=np.array([[1.0, 0.0], [0.0, 0.0]]),
        b=np.array([1.0, 2.0]),
    )
    profile = profile_matrix(case)

    assert profile.zero_row_count == 1
    assert profile.zero_row_nonzero_rhs_count == 1
    assert profile.structural_rhs_compatibility_status == "inconsistent"
    assert any("structural_zero_row_nonzero_rhs" in warning for warning in profile.profile_warnings)


def test_singular_compatible_system_reports_nonunique_solution_if_scipy_available() -> None:
    if not scipy_available():
        return
    import scipy.sparse as sp

    case = MatrixCase(
        case_id="singular_compatible",
        A=sp.diags([1.0, 0.0], offsets=0, shape=(2, 2), format="csr"),
        b=np.array([1.0, 0.0]),
    )
    profile = profile_matrix(case)

    assert profile.rank_estimate == 1
    assert profile.augmented_rank_estimate == 1
    assert profile.numerical_nullity_estimate == 1
    assert profile.zero_row_count == 1
    assert profile.zero_row_nonzero_rhs_count == 0
    assert profile.structural_rhs_compatibility_status == "compatible"
    assert profile.rhs_compatibility_status == "compatible"
    assert profile.rhs_compatibility_residual is not None
    assert profile.rhs_compatibility_residual <= 1e-12
    assert "rhs_compatible_but_solution_not_unique" in profile.profile_warnings


def test_rhs_compatibility_fails_closed_on_nonfinite_least_squares_solution(
    monkeypatch,
) -> None:
    def nonfinite_lstsq(*_args, **_kwargs):
        return np.array([np.inf, 0.0]), np.array([]), 2, np.ones(2)

    monkeypatch.setattr(np.linalg, "lstsq", nonfinite_lstsq)
    result, warnings = matrix_profile._rhs_compatibility_features(
        np.eye(2), np.ones(2)
    )

    assert result["rhs_compatibility_status"] == "unknown"
    assert result["rhs_compatibility_residual"] is None
    assert warnings == ["rhs_compatibility_nonfinite_solution"]
