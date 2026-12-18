from __future__ import annotations

import itertools

from agentic_solver.benchmark.cases import SUPPORTED_SUITE_NAMES, list_suite, materialize_case
from agentic_solver.workloads.generators import multi_rhs_workload_from_case_spec


def test_formal_suite_names_are_supported_and_materializable() -> None:
    for suite_name in [
        "smoke",
        "challenge",
        "publication",
        "risk",
        "multi_rhs",
        "formal_live_50",
        "formal_complete_141",
        "formal_complete_167_protocol",
        "formal_calibration",
        "multi_rhs_seed_variants",
        "multi_rhs_parameter_variants",
        "multi_rhs_parameter_variants_long",
        "multi_rhs_time_stepping_drift",
        "multi_rhs_pde_heat_time_stepping",
        "multi_rhs_regime_switch",
        "multi_rhs_parameter_variants_large",
        "multi_rhs_fixture_proxies",
        "multi_rhs_fixture_proxies_large",
        "external_lifecycle_stress_q",
        "formal_mathematical_screening",
    ]:
        assert suite_name in SUPPORTED_SUITE_NAMES
        suite = list_suite(suite_name)
        assert suite
        materialized = materialize_case(suite[0])
        assert materialized.case_id == suite[0].case_id


def test_formal_complete_suite_counts_are_explicit() -> None:
    live_suite = list_suite("formal_live_50")
    unique_suite = list_suite("formal_complete_141")
    protocol_suite = list_suite("formal_complete_167_protocol")

    assert len(live_suite) == 50
    assert len({spec.case_id for spec in live_suite}) == 50

    assert len(unique_suite) == 141
    assert len({spec.case_id for spec in unique_suite}) == 141

    assert len(protocol_suite) == 167
    assert len({spec.case_id for spec in protocol_suite}) == 167
    assert all("__" in spec.case_id for spec in protocol_suite)


def test_historical_v2_unique_suite_retains_all_167_cases() -> None:
    suite = list_suite("v2_unique")

    assert len(suite) == 167
    assert len({spec.case_id for spec in suite}) == 167
    assert {spec.case_id for spec in suite} >= {
        "poisson_2d_n5",
        "bad_singular",
        "ap_zero_diagonal_n12",
        "ws_val_bad_singular",
    }


def test_formal_calibration_suite_is_large_and_development_only_by_identity() -> None:
    suite = list_suite("formal_calibration")

    assert len(suite) == 10
    assert all(spec.case_id.startswith("formal_calibration__") for spec in suite)
    assert max(
        spec.params.get("n", spec.params.get("n_velocity", 0) + spec.params.get("n_pressure", 0))
        for spec in suite
    ) >= 66_127
    saddle = next(spec for spec in suite if spec.case_id == "formal_calibration__ilu_fill_saddle_n2900")
    assert saddle.params["n_velocity"] + saddle.params["n_pressure"] == 2_900
    case = materialize_case(suite[0])
    assert case.A.shape[0] >= 60_000
    assert case.metadata.allow_direct is False


def test_singular_risk_case_disables_direct_fallback() -> None:
    singular_specs = [spec for spec in list_suite("risk") if "singular" in spec.case_id]
    assert singular_specs
    case = materialize_case(singular_specs[0])
    assert case.metadata.allow_direct is False
    assert case.metadata.prefer_iterative is True
    assert case.metadata.has_nullspace is True


def test_formal_mathematical_screening_separates_inconsistent_and_compatible_cases() -> None:
    from agentic_solver.profiling.matrix_profile import profile_matrix

    suite = list_suite("formal_mathematical_screening")
    assert len(suite) == 12
    inconsistent = [spec for spec in suite if spec.generator == "inconsistent_zero_row"]
    compatible = [
        spec
        for spec in suite
        if spec.generator in {
            "compatible_singular_laplacian",
            "compatible_singular_zero_rhs",
        }
    ]
    assert len(inconsistent) == 4
    assert len(compatible) == 5
    inconsistent_profile = profile_matrix(materialize_case(inconsistent[0]))
    compatible_profile = profile_matrix(materialize_case(compatible[0]))
    zero_rhs_profile = profile_matrix(
        materialize_case(
            next(spec for spec in compatible if spec.generator == "compatible_singular_zero_rhs")
        )
    )
    assert inconsistent_profile.rhs_compatibility_status == "inconsistent"
    assert inconsistent_profile.zero_row_nonzero_rhs_count == 1
    assert compatible_profile.rhs_compatibility_status == "compatible"
    assert compatible_profile.numerical_nullity_estimate >= 1
    assert zero_rhs_profile.rhs_compatibility_status == "compatible"


def test_multi_rhs_suite_marks_multiple_rhs_context() -> None:
    suite = list_suite("multi_rhs")
    assert suite
    for spec in suite:
        case = materialize_case(spec)
        assert case.metadata.multiple_rhs is True


def test_multi_rhs_seed_variant_suite_keeps_size_fixed_but_changes_seed() -> None:
    suite = list_suite("multi_rhs_seed_variants")
    assert len(suite) >= 3
    sizes = {spec.params["n"] for spec in suite}
    densities = {spec.params["density"] for spec in suite}
    seeds = {spec.params["seed"] for spec in suite}
    assert sizes == {160}
    assert densities == {0.02}
    assert len(seeds) == len(suite)
    for spec in suite:
        case = materialize_case(spec)
        assert case.metadata.multiple_rhs is True
        assert case.metadata.allow_direct is False
        assert case.metadata.matrix_origin == "same_size_simulation_seed_sweep"


def test_multi_rhs_seed_variant_suite_materializes_v3_workloads() -> None:
    spec = list_suite("multi_rhs_seed_variants")[0]
    workload = multi_rhs_workload_from_case_spec(spec, rhs_seeds=[0, 1, 2])
    assert workload.case_spec.case_id == spec.case_id
    assert workload.sequence_type == "multi_rhs"
    assert workload.rhs_count == 3
    assert workload.metadata.multiple_rhs is True


def test_multi_rhs_parameter_variant_suite_keeps_grid_fixed_but_changes_physics() -> None:
    suite = list_suite("multi_rhs_parameter_variants")
    assert len(suite) >= 3
    grid_sizes = {spec.params["n"] for spec in suite}
    strengths = {spec.params["convection_strength"] for spec in suite}
    assert grid_sizes == {50}
    assert len(strengths) == len(suite)
    for spec in suite:
        case = materialize_case(spec)
        assert case.metadata.multiple_rhs is True
        assert case.metadata.allow_direct is False
        assert case.metadata.matrix_origin == "same_size_pde_parameter_sweep"
        assert case.metadata.pde_type == "convection_diffusion"


def test_multi_rhs_parameter_variant_suite_materializes_v3_workloads() -> None:
    spec = list_suite("multi_rhs_parameter_variants")[0]
    workload = multi_rhs_workload_from_case_spec(spec, rhs_seeds=[0, 1, 2, 3])
    assert workload.case_spec.case_id == spec.case_id
    assert workload.sequence_type == "multi_rhs"
    assert workload.rhs_count == 4
    assert workload.metadata.multiple_rhs is True


def test_large_multi_rhs_parameter_variant_suite_uses_larger_fixed_grid() -> None:
    suite = list_suite("multi_rhs_parameter_variants_large")
    assert len(suite) >= 3
    grid_sizes = {spec.params["n"] for spec in suite}
    strengths = {spec.params["convection_strength"] for spec in suite}
    assert grid_sizes == {85}
    assert strengths == {2.0, 8.0, 20.0}
    for spec in suite:
        case = materialize_case(spec)
        assert case.A.shape == (85 * 85, 85 * 85)
        assert case.metadata.multiple_rhs is True
        assert case.metadata.allow_direct is False
        assert case.metadata.matrix_origin == "same_size_pde_parameter_sweep_large"
        assert case.metadata.pde_type == "convection_diffusion"


def test_long_multi_rhs_parameter_variant_suite_has_many_fixed_grid_steps() -> None:
    suite = list_suite("multi_rhs_parameter_variants_long")
    assert len(suite) >= 9
    grid_sizes = {spec.params["n"] for spec in suite}
    strengths = [spec.params["convection_strength"] for spec in suite]
    assert grid_sizes == {50}
    assert strengths == sorted(strengths)
    assert len(set(strengths)) == len(suite)
    for spec in suite:
        case = materialize_case(spec)
        assert case.A.shape == (50 * 50, 50 * 50)
        assert case.metadata.multiple_rhs is True
        assert case.metadata.allow_direct is False
        assert case.metadata.matrix_origin == "same_size_pde_parameter_sweep_long"
        assert case.metadata.pde_type == "convection_diffusion"


def test_time_stepping_drift_suite_has_ordered_slow_matrix_drift() -> None:
    suite = list_suite("multi_rhs_time_stepping_drift")
    assert len(suite) >= 9
    grid_sizes = {spec.params["n"] for spec in suite}
    strengths = [spec.params["convection_strength"] for spec in suite]
    assert grid_sizes == {50}
    assert strengths == sorted(strengths)
    assert max(b - a for a, b in itertools.pairwise(strengths)) <= 0.25
    for index, spec in enumerate(suite):
        assert spec.case_id.endswith(f"t{index:02d}")
        case = materialize_case(spec)
        assert case.A.shape == (50 * 50, 50 * 50)
        assert case.metadata.multiple_rhs is True
        assert case.metadata.allow_direct is False
        assert case.metadata.matrix_origin == "same_size_pde_time_stepping_drift"
        assert case.metadata.pde_type == "time_dependent_convection_diffusion"


def test_pde_heat_time_stepping_suite_materializes_implicit_spd_steps() -> None:
    suite = list_suite("multi_rhs_pde_heat_time_stepping")
    assert len(suite) >= 9
    grid_sizes = {spec.params["n"] for spec in suite}
    dts = [spec.params["dt"] for spec in suite]
    assert grid_sizes == {45}
    assert dts == sorted(dts)
    assert len(set(dts)) == len(suite)
    for index, spec in enumerate(suite):
        assert spec.case_id.endswith(f"t{index:02d}")
        case = materialize_case(spec)
        assert case.A.shape == (45 * 45, 45 * 45)
        assert case.metadata.multiple_rhs is True
        assert case.metadata.allow_direct is False
        assert case.metadata.prefer_iterative is True
        assert case.metadata.matrix_origin == "pde_time_stepping_implicit_heat"
        assert case.metadata.pde_type == "time_dependent_heat_equation"
        assert case.metadata.discretization == "implicit_euler_finite_difference_5_point"
        assert case.metadata.is_spd is True
        assert case.metadata.is_symmetric is True


def test_regime_switch_suite_mixes_physical_matrix_families() -> None:
    suite = list_suite("multi_rhs_regime_switch")
    assert len(suite) >= 5
    families = {spec.params["metadata"]["family"] for spec in suite}
    origins = {spec.params["metadata"]["matrix_origin"] for spec in suite}
    assert origins == {"same_workflow_sequence_regime_switch"}
    assert any("badly_scaled" in family for family in families)
    assert any("convection" in family for family in families)
    assert any("graph_laplacian" in family for family in families)
    assert any("saddle_point" in family for family in families)
    for spec in suite:
        case = materialize_case(spec)
        assert case.metadata.multiple_rhs is True
        assert case.metadata.allow_direct is False
        assert case.metadata.matrix_origin == "same_workflow_sequence_regime_switch"


def test_multi_rhs_fixture_proxy_suite_preserves_fixed_sources_and_constraints() -> None:
    suite = list_suite("multi_rhs_fixture_proxies")
    assert len(suite) >= 6
    origins = set()
    for spec in suite:
        case = materialize_case(spec)
        origins.add(case.metadata.matrix_origin)
        assert case.metadata.multiple_rhs is True
        assert case.metadata.allow_direct is False
        assert case.metadata.prefer_iterative is True
        assert case.A.shape[0] == case.A.shape[1]
    assert "offline_matrix_market_fixture" in origins
    assert "offline_pde_or_suitesparse_proxy" in origins


def test_multi_rhs_fixture_proxy_workload_inherits_case_metadata_constraints() -> None:
    spec = list_suite("multi_rhs_fixture_proxies")[0]
    workload = multi_rhs_workload_from_case_spec(spec, rhs_seeds=[0, 1, 2, 3])
    assert workload.case_spec.case_id == spec.case_id
    assert workload.sequence_type == "multi_rhs"
    assert workload.rhs_count == 4
    assert workload.metadata.multiple_rhs is True
    assert workload.metadata.allow_direct is False
    assert workload.metadata.prefer_iterative is True
    assert workload.metadata.matrix_origin == "offline_matrix_market_fixture"


def test_large_multi_rhs_fixture_proxy_suite_uses_larger_offline_proxies() -> None:
    suite = list_suite("multi_rhs_fixture_proxies_large")
    assert len(suite) >= 4
    case_by_id = {spec.case_id: materialize_case(spec) for spec in suite}
    assert case_by_id["multi_rhs_large_proxy_convection_diffusion_n70_c12"].A.shape == (70 * 70, 70 * 70)
    assert case_by_id["multi_rhs_large_proxy_graph_laplacian_n1200"].A.shape == (1200, 1200)
    assert case_by_id["multi_rhs_large_proxy_saddle_point_n360"].A.shape == (360, 360)
    assert case_by_id["multi_rhs_large_proxy_badly_scaled_spd_n220"].A.shape == (220, 220)
    for case in case_by_id.values():
        assert case.metadata.multiple_rhs is True
        assert case.metadata.allow_direct is False
        assert case.metadata.prefer_iterative is True
        assert case.metadata.matrix_origin == "offline_large_pde_or_suitesparse_proxy"


def test_external_lifecycle_stress_q_has_four_fixed_dimension_families() -> None:
    suite = list_suite("external_lifecycle_stress_q")
    assert len(suite) == 24
    families: dict[str, list] = {}
    for spec in suite:
        family = str(spec.params["metadata"]["family"])
        families.setdefault(family, []).append(materialize_case(spec))

    assert len(families) == 4
    assert all(len(cases) == 6 for cases in families.values())
    for cases in families.values():
        assert len({case.A.shape for case in cases}) == 1
        assert all(case.metadata.allow_direct is False for case in cases)
        assert all(case.metadata.prefer_iterative is True for case in cases)


def test_large_multi_rhs_fixture_proxy_workload_inherits_constraints() -> None:
    spec = list_suite("multi_rhs_fixture_proxies_large")[0]
    workload = multi_rhs_workload_from_case_spec(spec, rhs_seeds=[0, 1, 2, 3])
    assert workload.case_spec.case_id == spec.case_id
    assert workload.rhs_count == 4
    assert workload.metadata.multiple_rhs is True
    assert workload.metadata.allow_direct is False
    assert workload.metadata.matrix_origin == "offline_large_pde_or_suitesparse_proxy"
