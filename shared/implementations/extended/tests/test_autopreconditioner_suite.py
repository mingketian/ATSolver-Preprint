from __future__ import annotations

from agentic_solver.benchmark.cases import list_suite, materialize_case
from agentic_solver.dependencies import networkx_available, scipy_available
from agentic_solver.profiling.matrix_profile import profile_matrix


def test_autopreconditioner_v1_suite_has_representative_case_count() -> None:
    suite = list_suite("autopreconditioner_v1")
    assert len(suite) >= 10
    families = {spec.generator for spec in suite}
    assert {
        "poisson_2d",
        "convection_diffusion_2d",
        "shifted_graph_laplacian",
        "symmetric_indefinite",
        "block_saddle_point",
        "badly_scaled_spd",
    }.issubset(families)


def test_autopreconditioner_v1_suite_materializes_and_profiles_if_dependencies_available() -> None:
    if not scipy_available() or not networkx_available():
        return
    profiles = [profile_matrix(materialize_case(spec)) for spec in list_suite("autopreconditioner_v1")]
    assert len(profiles) >= 10
    assert all(profile.n_rows == profile.n_cols for profile in profiles)
    assert any(profile.graph_component_count == 2 for profile in profiles)
    assert any(
        profile.eig_min_estimate is not None and profile.eig_min_estimate < 0.0
        for profile in profiles
    )
    assert any(profile.condition_estimate is not None and profile.condition_estimate > 1e6 for profile in profiles)
