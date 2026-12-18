from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from agentic_solver.config import get_project_paths
from agentic_solver.matrix_cases.case import MatrixCase
from agentic_solver.matrix_cases.generators import (
    generate_bad_case,
    generate_advisor_advdiff2d,
    generate_advisor_saddle_point,
    generate_advisor_scaled_spd,
    generate_advisor_shifted_laplacian,
    generate_badly_scaled_spd,
    generate_block_saddle_point,
    generate_convection_diffusion_2d,
    generate_diagonal_dominant,
    generate_compatible_singular_laplacian,
    generate_anisotropic_poisson_3d,
    generate_implicit_heat_2d,
    generate_implicit_heat_3d,
    generate_inconsistent_zero_row,
    generate_shifted_graph_laplacian,
    generate_ill_conditioned_spd,
    generate_poisson_2d,
    generate_poisson_3d,
    generate_symmetric_indefinite,
    generate_zero_diagonal_nonsingular,
)
from agentic_solver.matrix_cases.loaders import load_matrix_market, load_suitesparse_mat
from agentic_solver.matrix_cases.registry import compute_sha256
from agentic_solver.matrix_cases.registry import (
    MatrixRegistryEntry,
    cache_status,
    iter_cached_matrix_market_entries,
    load_matrix_registry,
    validate_cached_matrix_metadata,
)
from agentic_solver.matrix_cases.splits import (
    SUPPORTED_REGISTRY_SPLIT_SUITE_NAMES,
    entries_for_registry_split,
)
from agentic_solver.schemas import ProblemMetadata, StrictModel


FORMAL_LIVE_50_SUITE_NAMES = (
    "smoke",
    "publication",
    "risk",
    "challenge",
    "multi_rhs",
)
"""Suites used by the compact live-LLM report.

This is the 50-case subset that is small enough for frequent MiniMax/NVIDIA
provider checks while still covering correctness, risk, recovery, publication,
and basic multi-RHS behavior.
"""


TEACHER_CORE_SUITE_NAMES = (
    "autopreconditioner_v1",
    "workshop_train",
    "workshop_validation",
    "workshop_test",
    "workshop_generalization",
    "workshop_v1",
)
"""Teacher-required baseline and workshop-style case families."""


V3_WORKLOAD_EXPANSION_SUITE_NAMES = (
    "multi_rhs_seed_variants",
    "multi_rhs_parameter_variants",
    "multi_rhs_parameter_variants_long",
    "multi_rhs_time_stepping_drift",
    "multi_rhs_pde_heat_time_stepping",
    "multi_rhs_regime_switch",
    "multi_rhs_parameter_variants_large",
    "multi_rhs_fixture_proxies",
    "multi_rhs_fixture_proxies_large",
)
"""V3 workload-oriented suites for repeated, multi-RHS, and simulation-like studies."""


V3_EXTENSION_SUITE_NAMES = (
    "v3_repair_success",
    "v3_natural_language_constraints",
    "v3_simulation_like",
)
"""Optional V3 stress suites beyond the frozen 167-entry formal protocol.

These suites are intentionally not part of ``formal_complete_167_protocol``:
the 167 protocol is the stable report benchmark, while these extensions probe
repair, natural-language constraints, and PDE/simulation-like workload behavior
without changing the headline benchmark count.
"""


FORMAL_COMPLETE_PROTOCOL_SUITE_NAMES = (
    *TEACHER_CORE_SUITE_NAMES,
    *FORMAL_LIVE_50_SUITE_NAMES,
    *V3_WORKLOAD_EXPANSION_SUITE_NAMES,
)
"""The main complete protocol: 167 suite entries before de-duplication."""


FORMAL_COMPLETE_SUITE_NAMES = (
    "formal_live_50",
    "formal_complete_141",
    "formal_complete_167_protocol",
    "formal_calibration",
    "formal_sequence",
    "formal_submission_population",
)
"""Public aliases that make benchmark-count semantics explicit."""


PAPER320_COMPATIBILITY_SUITE_NAMES = ("paper320_workload_contracts",)
"""Imported Paper320 source labels, kept separate from the confirmatory main panel."""

V2_COMPATIBILITY_SUITE_NAMES = (
    "small",
    "medium",
    "train",
    "validation",
    "test",
    "hard",
    "matrix_market_fixtures",
    "registered_matrix_fixtures",
    *SUPPORTED_REGISTRY_SPLIT_SUITE_NAMES,
    "generalization",
    "autopreconditioner_v1",
    "workshop_train",
    "workshop_validation",
    "workshop_test",
    "workshop_generalization",
    "workshop_v1",
    "workshop_extended_train",
    "workshop_extended_validation",
    "workshop_extended_test",
    "workshop_extended_generalization",
    "workshop_extended_v1",
    "workshop_recovery_train",
    "workshop_recovery_validation",
    "workshop_recovery_test",
    "workshop_recovery_generalization",
    "workshop_recovery_v1",
    "smoke",
    "challenge",
    "publication",
    "risk",
    "multi_rhs",
)
"""Frozen V2 suite order used only for cross-version compatibility runs."""

SUPPORTED_SUITE_NAMES = (
    "small",
    "medium",
    "train",
    "validation",
    "test",
    "hard",
    "matrix_market_fixtures",
    "registered_matrix_fixtures",
    *SUPPORTED_REGISTRY_SPLIT_SUITE_NAMES,
    "generalization",
    "autopreconditioner_v1",
    "workshop_train",
    "workshop_validation",
    "workshop_test",
    "workshop_generalization",
    "workshop_v1",
    "workshop_extended_train",
    "workshop_extended_validation",
    "workshop_extended_test",
    "workshop_extended_generalization",
    "workshop_extended_v1",
    "workshop_recovery_train",
    "workshop_recovery_validation",
    "workshop_recovery_test",
    "workshop_recovery_generalization",
    "workshop_recovery_v1",
    "smoke",
    "challenge",
    "publication",
    "risk",
    "multi_rhs",
    "multi_rhs_seed_variants",
    "multi_rhs_parameter_variants",
    "multi_rhs_parameter_variants_long",
    "multi_rhs_time_stepping_drift",
    "multi_rhs_pde_heat_time_stepping",
    "multi_rhs_regime_switch",
    "multi_rhs_parameter_variants_large",
    "multi_rhs_fixture_proxies",
    "multi_rhs_fixture_proxies_large",
    *V3_EXTENSION_SUITE_NAMES,
    "v3_extension",
    "external_lifecycle_stress_q",
    "formal_mathematical_screening",
    *FORMAL_COMPLETE_SUITE_NAMES,
    "v2_unique",
)


class BenchmarkCaseSpec(StrictModel):
    case_id: str
    generator: Literal[
        "poisson_2d",
        "poisson_3d",
        "anisotropic_poisson_3d",
        "implicit_heat_3d",
        "diagonal_dominant",
        "convection_diffusion_2d",
        "implicit_heat_2d",
        "zero_diagonal_nonsingular",
        "ill_conditioned_spd",
        "shifted_graph_laplacian",
        "symmetric_indefinite",
        "block_saddle_point",
        "badly_scaled_spd",
        "matrix_market",
        "sparse_npz",
        "bad",
        "inconsistent_zero_row",
        "compatible_singular_laplacian",
        "compatible_singular_zero_rhs",
        # Assembled by the native MFEM binary rather than in Python, for the six
        # PDE rows of the advisor's research population.
        "mfem_assembly",
        # Exact development-only generators copied from the advisor runner.
        "advisor_scaledspd",
        "advisor_saddlepoint2d",
        "advisor_shiftedlap2d",
        "advisor_advdiff2d",
    ]
    params: dict[str, Any] = Field(default_factory=dict)


def list_small_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(case_id="poisson_2d_n5", generator="poisson_2d", params={"n": 5}),
        BenchmarkCaseSpec(case_id="poisson_2d_n10", generator="poisson_2d", params={"n": 10}),
        BenchmarkCaseSpec(
            case_id="diagonal_dominant_n20",
            generator="diagonal_dominant",
            params={"n": 20, "density": 0.08, "seed": 7},
        ),
        BenchmarkCaseSpec(case_id="bad_singular", generator="bad", params={}),
    ]


def list_medium_suite() -> list[BenchmarkCaseSpec]:
    return [
        *list_small_suite()[:-1],
        BenchmarkCaseSpec(
            case_id="convection_diffusion_2d_n8",
            generator="convection_diffusion_2d",
            params={"n": 8, "convection_strength": 3.0},
        ),
        BenchmarkCaseSpec(case_id="zero_diagonal_n12", generator="zero_diagonal_nonsingular", params={"n": 12}),
        BenchmarkCaseSpec(
            case_id="ill_conditioned_spd_n30",
            generator="ill_conditioned_spd",
            params={"n": 30, "condition_scale": 1e6},
        ),
        BenchmarkCaseSpec(case_id="bad_singular", generator="bad", params={}),
    ]


def list_train_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(case_id="train_poisson_2d_n5", generator="poisson_2d", params={"n": 5}),
        BenchmarkCaseSpec(case_id="train_poisson_2d_n8", generator="poisson_2d", params={"n": 8}),
        BenchmarkCaseSpec(
            case_id="train_diagonal_dominant_n20",
            generator="diagonal_dominant",
            params={"n": 20, "density": 0.08, "seed": 101},
        ),
        BenchmarkCaseSpec(
            case_id="train_convection_diffusion_2d_n7",
            generator="convection_diffusion_2d",
            params={"n": 7, "convection_strength": 2.0},
        ),
        BenchmarkCaseSpec(case_id="train_zero_diagonal_n10", generator="zero_diagonal_nonsingular", params={"n": 10}),
    ]


def list_validation_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(case_id="validation_poisson_2d_n10", generator="poisson_2d", params={"n": 10}),
        BenchmarkCaseSpec(
            case_id="validation_diagonal_dominant_n25",
            generator="diagonal_dominant",
            params={"n": 25, "density": 0.06, "seed": 202},
        ),
        BenchmarkCaseSpec(
            case_id="validation_convection_diffusion_2d_n8",
            generator="convection_diffusion_2d",
            params={"n": 8, "convection_strength": 4.0},
        ),
        BenchmarkCaseSpec(
            case_id="validation_ill_conditioned_spd_n25",
            generator="ill_conditioned_spd",
            params={"n": 25, "condition_scale": 1e6},
        ),
        BenchmarkCaseSpec(case_id="validation_bad_singular", generator="bad", params={}),
    ]


def list_test_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(case_id="test_poisson_2d_n12", generator="poisson_2d", params={"n": 12}),
        BenchmarkCaseSpec(
            case_id="test_diagonal_dominant_n35",
            generator="diagonal_dominant",
            params={"n": 35, "density": 0.04, "seed": 303},
        ),
        BenchmarkCaseSpec(
            case_id="test_convection_diffusion_2d_n9",
            generator="convection_diffusion_2d",
            params={"n": 9, "convection_strength": 6.0},
        ),
        BenchmarkCaseSpec(case_id="test_zero_diagonal_n14", generator="zero_diagonal_nonsingular", params={"n": 14}),
        BenchmarkCaseSpec(
            case_id="test_ill_conditioned_spd_n35",
            generator="ill_conditioned_spd",
            params={"n": 35, "condition_scale": 1e8},
        ),
        BenchmarkCaseSpec(case_id="test_bad_singular", generator="bad", params={}),
    ]


def list_hard_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(case_id="hard_poisson_2d_n15", generator="poisson_2d", params={"n": 15}),
        BenchmarkCaseSpec(
            case_id="hard_convection_diffusion_2d_n12",
            generator="convection_diffusion_2d",
            params={"n": 12, "convection_strength": 8.0},
        ),
        BenchmarkCaseSpec(case_id="hard_zero_diagonal_n20", generator="zero_diagonal_nonsingular", params={"n": 20}),
        BenchmarkCaseSpec(
            case_id="hard_ill_conditioned_spd_n50",
            generator="ill_conditioned_spd",
            params={"n": 50, "condition_scale": 1e10},
        ),
        BenchmarkCaseSpec(case_id="hard_bad_singular", generator="bad", params={}),
    ]


def list_matrix_market_fixture_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(
            case_id="matrix_market_spd_chain_6",
            generator="matrix_market",
            params={
                "matrix_path": "data/matrices/matrix_market/fixture_spd_chain_6.mtx",
                "metadata": {
                    "family": "matrix_market_spd_chain",
                    "is_spd": True,
                    "is_symmetric": True,
                    "is_indefinite": False,
                    "source": "local_matrix_market_fixture",
                    "notes": "Small SPD tridiagonal Matrix Market fixture.",
                },
            },
        ),
        BenchmarkCaseSpec(
            case_id="matrix_market_unsymmetric_convection_6",
            generator="matrix_market",
            params={
                "matrix_path": "data/matrices/matrix_market/fixture_unsymmetric_convection_6.mtx",
                "metadata": {
                    "family": "matrix_market_unsymmetric_convection",
                    "is_spd": False,
                    "is_symmetric": False,
                    "source": "local_matrix_market_fixture",
                    "notes": "Small nonsymmetric convection-like Matrix Market fixture.",
                },
            },
        ),
        BenchmarkCaseSpec(
            case_id="matrix_market_zero_diagonal_6",
            generator="matrix_market",
            params={
                "matrix_path": "data/matrices/matrix_market/fixture_zero_diagonal_6.mtx",
                "metadata": {
                    "family": "matrix_market_zero_diagonal",
                    "is_spd": False,
                    "is_symmetric": False,
                    "source": "local_matrix_market_fixture",
                    "notes": "Small nonsingular zero-diagonal Matrix Market fixture.",
                },
            },
        ),
    ]


def list_registered_matrix_fixture_suite() -> list[BenchmarkCaseSpec]:
    registry = load_matrix_registry()
    entries = iter_cached_matrix_market_entries(registry)
    return [_registry_entry_to_case_spec(entry) for entry in entries if not entry.download_required]


def list_formal_external_holdout_suite(
    registry_path: Path | None = None,
) -> list[BenchmarkCaseSpec]:
    """Return only publication-eligible cached external matrices.

    An entry remains absent until its numeric file is cached, its checksum is
    frozen in the registry, and a machine-readable license identifier exists.
    This keeps optional downloads out of offline CI and prevents local fixtures
    from being presented as external-validity evidence.
    """
    registry = load_matrix_registry(registry_path)
    required = [entry for entry in registry.entries if entry.formal_submission_required]
    if not required:
        raise ValueError("formal external holdout has no formal_submission_required registry entries")
    failures: list[str] = []
    for entry in required:
        status = cache_status(entry)
        if not status.exists:
            failures.append(f"{entry.matrix_id}:missing")
        elif not status.checksum_ok:
            failures.append(f"{entry.matrix_id}:checksum_mismatch")
        else:
            metadata_validation = validate_cached_matrix_metadata(entry)
            failures.extend(f"{entry.matrix_id}:{issue}" for issue in metadata_validation.issues)
    if failures:
        raise FileNotFoundError("formal external holdout cache is invalid: " + ", ".join(failures))
    return [_registry_entry_to_case_spec(entry) for entry in required]


def list_registry_split_suite(split_name: str) -> list[BenchmarkCaseSpec]:
    return [_registry_entry_to_case_spec(entry) for entry in entries_for_registry_split(split_name)]


def list_generalization_suite() -> list[BenchmarkCaseSpec]:
    return [
        *[
            spec.model_copy(update={"case_id": f"generalization_{spec.case_id}"})
            for spec in list_matrix_market_fixture_suite()
        ],
        BenchmarkCaseSpec(
            case_id="generalization_convection_diffusion_2d_n10",
            generator="convection_diffusion_2d",
            params={"n": 10, "convection_strength": 7.0},
        ),
        BenchmarkCaseSpec(
            case_id="generalization_ill_conditioned_spd_n45",
            generator="ill_conditioned_spd",
            params={"n": 45, "condition_scale": 1e9},
        ),
        BenchmarkCaseSpec(case_id="generalization_bad_singular", generator="bad", params={}),
    ]


def list_autopreconditioner_v1_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(case_id="ap_poisson_2d_n5", generator="poisson_2d", params={"n": 5}),
        BenchmarkCaseSpec(case_id="ap_poisson_2d_n10", generator="poisson_2d", params={"n": 10}),
        BenchmarkCaseSpec(
            case_id="ap_diagonal_dominant_n20",
            generator="diagonal_dominant",
            params={"n": 20, "density": 0.08, "seed": 1101},
        ),
        BenchmarkCaseSpec(
            case_id="ap_convection_diffusion_2d_n7",
            generator="convection_diffusion_2d",
            params={"n": 7, "convection_strength": 3.0},
        ),
        BenchmarkCaseSpec(
            case_id="ap_convection_diffusion_2d_n9",
            generator="convection_diffusion_2d",
            params={"n": 9, "convection_strength": 6.0},
        ),
        BenchmarkCaseSpec(case_id="ap_zero_diagonal_n12", generator="zero_diagonal_nonsingular", params={"n": 12}),
        BenchmarkCaseSpec(
            case_id="ap_ill_conditioned_spd_n25",
            generator="ill_conditioned_spd",
            params={"n": 25, "condition_scale": 1e6},
        ),
        BenchmarkCaseSpec(
            case_id="ap_shifted_graph_laplacian_n12",
            generator="shifted_graph_laplacian",
            params={"n": 12, "shift": 1e-2, "components": 1},
        ),
        BenchmarkCaseSpec(
            case_id="ap_shifted_graph_laplacian_two_component_n12",
            generator="shifted_graph_laplacian",
            params={"n": 12, "shift": 1e-2, "components": 2},
        ),
        BenchmarkCaseSpec(case_id="ap_symmetric_indefinite_n20", generator="symmetric_indefinite", params={"n": 20}),
        BenchmarkCaseSpec(
            case_id="ap_block_saddle_point_n14",
            generator="block_saddle_point",
            params={"n_velocity": 10, "n_pressure": 4, "seed": 1102},
        ),
        BenchmarkCaseSpec(
            case_id="ap_badly_scaled_spd_n20",
            generator="badly_scaled_spd",
            params={"n": 20, "condition_scale": 1e8},
        ),
        BenchmarkCaseSpec(case_id="ap_bad_singular", generator="bad", params={}),
    ]


def list_formal_calibration_suite() -> list[BenchmarkCaseSpec]:
    """Return development-only scale and parameter stress workloads.

    These cases calibrate worker timeout, RSS, setup fill, and provider/runtime
    cost before the submission contract is frozen.  They are deliberately
    prefixed and assigned to the development split by the formal population
    builder; they must never enter the experience corpus or formal evaluation.
    """
    return [
        BenchmarkCaseSpec(
            case_id="formal_calibration__poisson_2d_n258",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 258},
                family="formal_calibration_large_elliptic",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="development_only_resource_calibration",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                allow_direct=False,
                prefer_iterative=True,
                notes="Development-only scale calibration near the largest evaluation dimension.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="formal_calibration__convection_diffusion_n180",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 180, "convection_strength": 16.0},
                family="formal_calibration_large_transport",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="development_only_resource_calibration",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                allow_direct=False,
                prefer_iterative=True,
                notes="Development-only nonsymmetric scale and GMRES-restart calibration.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="formal_calibration__graph_laplacian_n66127",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 66_127, "shift": 1e-4, "components": 4},
                family="formal_calibration_large_graph",
                domain="scientific_computing",
                pde_type="elliptic_or_network_diffusion",
                matrix_origin="development_only_resource_calibration",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                allow_direct=False,
                prefer_iterative=True,
                notes="Development-only sparse graph calibration at the maximum evaluation dimension.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="formal_calibration__badly_scaled_spd_n66127",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 66_127, "condition_scale": 1e12},
                family="formal_calibration_large_scaled_spd",
                domain="numerical_linear_algebra",
                matrix_origin="development_only_resource_calibration",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
                allow_direct=False,
                prefer_iterative=True,
                notes="Development-only scaling and preconditioner-setup calibration.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="formal_calibration__ilu_fill_saddle_n2900",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 2_500, "n_pressure": 400, "seed": 6201},
                family="formal_calibration_ilu_fill_saddle",
                domain="scientific_computing",
                pde_type="mixed_formulation",
                discretization="block_operator_fixture",
                matrix_origin="development_only_resource_calibration",
                trust_level="medium",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
                has_block_structure=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "Development-only ILU fill, ordering, RAM, and setup-time stress case "
                    "with roughly two million numerical nonzeros."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="formal_calibration__holdout_poisson_2d_n220",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 220},
                family="formal_calibration_holdout_elliptic",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="development_only_resource_validation",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                allow_direct=False,
                prefer_iterative=True,
                notes="Untouched development-only RAM/time binding holdout.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="formal_calibration__holdout_convection_diffusion_n160",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 160, "convection_strength": 13.0},
                family="formal_calibration_holdout_transport",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="development_only_resource_validation",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                allow_direct=False,
                prefer_iterative=True,
                notes="Untouched development-only RAM/time binding holdout.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="formal_calibration__holdout_graph_laplacian_n48001",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 48_001, "shift": 2e-4, "components": 5},
                family="formal_calibration_holdout_graph",
                domain="scientific_computing",
                pde_type="elliptic_or_network_diffusion",
                matrix_origin="development_only_resource_validation",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                allow_direct=False,
                prefer_iterative=True,
                notes="Untouched development-only RAM/time binding holdout.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="formal_calibration__holdout_badly_scaled_spd_n48001",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 48_001, "condition_scale": 5e11},
                family="formal_calibration_holdout_scaled_spd",
                domain="numerical_linear_algebra",
                matrix_origin="development_only_resource_validation",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
                allow_direct=False,
                prefer_iterative=True,
                notes="Untouched development-only RAM/time binding holdout.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="formal_calibration__holdout_ilu_fill_saddle_n2550",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 2_200, "n_pressure": 350, "seed": 7201},
                family="formal_calibration_holdout_ilu_fill_saddle",
                domain="scientific_computing",
                pde_type="mixed_formulation",
                discretization="block_operator_fixture",
                matrix_origin="development_only_resource_validation",
                trust_level="medium",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
                has_block_structure=True,
                allow_direct=False,
                prefer_iterative=True,
                notes="Untouched development-only ILU fill/RAM binding holdout.",
            ),
        ),
    ]


def list_workshop_train_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(case_id="ws_train_poisson_2d_n6", generator="poisson_2d", params={"n": 6}),
        BenchmarkCaseSpec(case_id="ws_train_poisson_2d_n12", generator="poisson_2d", params={"n": 12}),
        BenchmarkCaseSpec(
            case_id="ws_train_diagonal_dominant_n24",
            generator="diagonal_dominant",
            params={"n": 24, "density": 0.07, "seed": 3001},
        ),
        BenchmarkCaseSpec(
            case_id="ws_train_convection_diffusion_2d_n8",
            generator="convection_diffusion_2d",
            params={"n": 8, "convection_strength": 3.0},
        ),
        BenchmarkCaseSpec(case_id="ws_train_zero_diagonal_n12", generator="zero_diagonal_nonsingular", params={"n": 12}),
        BenchmarkCaseSpec(
            case_id="ws_train_ill_conditioned_spd_n28",
            generator="ill_conditioned_spd",
            params={"n": 28, "condition_scale": 1e6},
        ),
        BenchmarkCaseSpec(
            case_id="ws_train_shifted_graph_laplacian_n14",
            generator="shifted_graph_laplacian",
            params={"n": 14, "shift": 1e-2, "components": 1},
        ),
        BenchmarkCaseSpec(case_id="ws_train_symmetric_indefinite_n22", generator="symmetric_indefinite", params={"n": 22}),
    ]


def list_workshop_validation_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(case_id="ws_val_poisson_2d_n10", generator="poisson_2d", params={"n": 10}),
        BenchmarkCaseSpec(
            case_id="ws_val_convection_diffusion_2d_n9",
            generator="convection_diffusion_2d",
            params={"n": 9, "convection_strength": 5.0},
        ),
        BenchmarkCaseSpec(case_id="ws_val_zero_diagonal_n16", generator="zero_diagonal_nonsingular", params={"n": 16}),
        BenchmarkCaseSpec(
            case_id="ws_val_ill_conditioned_spd_n36",
            generator="ill_conditioned_spd",
            params={"n": 36, "condition_scale": 1e8},
        ),
        BenchmarkCaseSpec(
            case_id="ws_val_block_saddle_point_n18",
            generator="block_saddle_point",
            params={"n_velocity": 12, "n_pressure": 6, "seed": 3002},
        ),
        BenchmarkCaseSpec(case_id="ws_val_bad_singular", generator="bad", params={}),
    ]


def list_workshop_test_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(case_id="ws_test_poisson_2d_n14", generator="poisson_2d", params={"n": 14}),
        BenchmarkCaseSpec(
            case_id="ws_test_diagonal_dominant_n40",
            generator="diagonal_dominant",
            params={"n": 40, "density": 0.05, "seed": 3003},
        ),
        BenchmarkCaseSpec(
            case_id="ws_test_convection_diffusion_2d_n11",
            generator="convection_diffusion_2d",
            params={"n": 11, "convection_strength": 7.0},
        ),
        BenchmarkCaseSpec(case_id="ws_test_zero_diagonal_n20", generator="zero_diagonal_nonsingular", params={"n": 20}),
        BenchmarkCaseSpec(
            case_id="ws_test_shifted_graph_laplacian_two_component_n18",
            generator="shifted_graph_laplacian",
            params={"n": 18, "shift": 1e-3, "components": 2},
        ),
        BenchmarkCaseSpec(
            case_id="ws_test_badly_scaled_spd_n30",
            generator="badly_scaled_spd",
            params={"n": 30, "condition_scale": 1e9},
        ),
        BenchmarkCaseSpec(case_id="ws_test_bad_singular", generator="bad", params={}),
    ]


def list_workshop_generalization_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(
            case_id="ws_gen_matrix_market_spd_chain_6",
            generator="matrix_market",
            params={
                "matrix_path": "data/matrices/matrix_market/fixture_spd_chain_6.mtx",
                "metadata": {
                    "family": "workshop_matrix_market_spd_chain",
                    "is_spd": True,
                    "is_symmetric": True,
                    "source": "local_matrix_market_fixture",
                },
            },
        ),
        BenchmarkCaseSpec(
            case_id="ws_gen_matrix_market_unsymmetric_convection_6",
            generator="matrix_market",
            params={
                "matrix_path": "data/matrices/matrix_market/fixture_unsymmetric_convection_6.mtx",
                "metadata": {
                    "family": "workshop_matrix_market_unsymmetric_convection",
                    "is_spd": False,
                    "is_symmetric": False,
                    "source": "local_matrix_market_fixture",
                },
            },
        ),
        BenchmarkCaseSpec(
            case_id="ws_gen_matrix_market_zero_diagonal_6",
            generator="matrix_market",
            params={
                "matrix_path": "data/matrices/matrix_market/fixture_zero_diagonal_6.mtx",
                "metadata": {
                    "family": "workshop_matrix_market_zero_diagonal",
                    "is_spd": False,
                    "is_symmetric": False,
                    "source": "local_matrix_market_fixture",
                },
            },
        ),
        BenchmarkCaseSpec(
            case_id="ws_gen_convection_diffusion_2d_n12",
            generator="convection_diffusion_2d",
            params={"n": 12, "convection_strength": 9.0},
        ),
        BenchmarkCaseSpec(
            case_id="ws_gen_block_saddle_point_n22",
            generator="block_saddle_point",
            params={"n_velocity": 16, "n_pressure": 6, "seed": 3004},
        ),
    ]


def list_workshop_v1_suite() -> list[BenchmarkCaseSpec]:
    return [
        *list_workshop_train_suite(),
        *list_workshop_validation_suite(),
        *list_workshop_test_suite(),
        *list_workshop_generalization_suite(),
    ]


def list_workshop_extended_train_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(
            case_id="wsx_train_poisson_2d_n16",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 16},
                family="poisson_2d",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                notes="Moderate SPD elliptic PDE case for CG/AMG behavior.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_train_poisson_2d_n24",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 24},
                family="poisson_2d",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_train_diagonal_dominant_n80",
            generator="diagonal_dominant",
            params=_with_metadata(
                {"n": 80, "density": 0.035, "seed": 4101},
                family="diagonal_dominant_random",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_sparse_operator",
                trust_level="medium",
                is_symmetric=False,
                notes="Nonsymmetric but strongly row diagonally dominant sparse system.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_train_diagonal_dominant_n160",
            generator="diagonal_dominant",
            params=_with_metadata(
                {"n": 160, "density": 0.02, "seed": 4102},
                family="diagonal_dominant_random",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_sparse_operator",
                trust_level="medium",
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_train_convection_diffusion_2d_n14",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 14, "convection_strength": 4.0},
                family="convection_diffusion_2d",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                notes="Nonsymmetric transport-diffusion operator where CG assumptions should be rejected.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_train_convection_diffusion_2d_n18",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 18, "convection_strength": 6.0},
                family="convection_diffusion_2d",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_train_zero_diagonal_n40",
            generator="zero_diagonal_nonsingular",
            params=_with_metadata(
                {"n": 40},
                family="zero_diagonal_nonsingular",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_pathological_operator",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                notes="Designed to expose unsafe Jacobi/preconditioner setup assumptions.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_train_ill_conditioned_spd_n80",
            generator="ill_conditioned_spd",
            params=_with_metadata(
                {"n": 80, "condition_scale": 1e8},
                family="ill_conditioned_spd",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_spectral_stress_test",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_train_shifted_graph_laplacian_n80",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 80, "shift": 1e-2, "components": 1},
                family="shifted_graph_laplacian",
                domain="graph_scientific_computing",
                matrix_origin="graph_laplacian",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_graph_laplacian=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_train_symmetric_indefinite_n80",
            generator="symmetric_indefinite",
            params=_with_metadata(
                {"n": 80},
                family="symmetric_indefinite",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_indefinite_operator",
                trust_level="high",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_train_block_saddle_point_n80",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 60, "n_pressure": 20, "seed": 4103},
                family="block_saddle_point",
                domain="scientific_computing",
                pde_type="mixed_formulation",
                discretization="block_operator_fixture",
                matrix_origin="mixed_pde_linearization",
                trust_level="medium",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
                has_block_structure=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_train_badly_scaled_spd_n80",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 80, "condition_scale": 1e10},
                family="badly_scaled_spd",
                domain="numerical_linear_algebra",
                matrix_origin="scaling_stress_test",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
                notes="Tests whether diagnosis/fixing can detect scaling severity before retrying.",
            ),
        ),
    ]


def list_workshop_extended_validation_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(
            case_id="wsx_val_poisson_2d_n20",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 20},
                family="poisson_2d",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_val_diagonal_dominant_n120",
            generator="diagonal_dominant",
            params=_with_metadata(
                {"n": 120, "density": 0.025, "seed": 4201},
                family="diagonal_dominant_random",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_sparse_operator",
                trust_level="medium",
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_val_convection_diffusion_2d_n16",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 16, "convection_strength": 8.0},
                family="convection_diffusion_2d",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_val_zero_diagonal_n60",
            generator="zero_diagonal_nonsingular",
            params=_with_metadata(
                {"n": 60},
                family="zero_diagonal_nonsingular",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_pathological_operator",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_val_ill_conditioned_spd_n100",
            generator="ill_conditioned_spd",
            params=_with_metadata(
                {"n": 100, "condition_scale": 1e9},
                family="ill_conditioned_spd",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_spectral_stress_test",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_val_shifted_graph_laplacian_two_component_n100",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 100, "shift": 1e-3, "components": 2},
                family="shifted_graph_laplacian",
                domain="graph_scientific_computing",
                matrix_origin="graph_laplacian",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_graph_laplacian=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_val_block_saddle_point_n104",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 80, "n_pressure": 24, "seed": 4202},
                family="block_saddle_point",
                domain="scientific_computing",
                pde_type="mixed_formulation",
                discretization="block_operator_fixture",
                matrix_origin="mixed_pde_linearization",
                trust_level="medium",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
                has_block_structure=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_val_bad_singular",
            generator="bad",
            params=_with_metadata(
                {},
                family="singular_bad_case",
                domain="numerical_linear_algebra",
                matrix_origin="failure_fixture",
                trust_level="high",
                is_spd=False,
                has_nullspace=True,
                notes="Intentional failure case for fail-closed validation.",
            ),
        ),
    ]


def list_workshop_extended_test_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(
            case_id="wsx_test_poisson_2d_n28",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 28},
                family="poisson_2d",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_test_diagonal_dominant_n200",
            generator="diagonal_dominant",
            params=_with_metadata(
                {"n": 200, "density": 0.015, "seed": 4301},
                family="diagonal_dominant_random",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_sparse_operator",
                trust_level="medium",
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_test_convection_diffusion_2d_n20",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 20, "convection_strength": 10.0},
                family="convection_diffusion_2d",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_test_zero_diagonal_n80",
            generator="zero_diagonal_nonsingular",
            params=_with_metadata(
                {"n": 80},
                family="zero_diagonal_nonsingular",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_pathological_operator",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_test_ill_conditioned_spd_n140",
            generator="ill_conditioned_spd",
            params=_with_metadata(
                {"n": 140, "condition_scale": 1e10},
                family="ill_conditioned_spd",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_spectral_stress_test",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_test_shifted_graph_laplacian_four_component_n120",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 120, "shift": 1e-4, "components": 4},
                family="shifted_graph_laplacian",
                domain="graph_scientific_computing",
                matrix_origin="graph_laplacian",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_graph_laplacian=True,
                notes="Held-out disconnected graph structure with small diagonal shift.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_test_symmetric_indefinite_n120",
            generator="symmetric_indefinite",
            params=_with_metadata(
                {"n": 120},
                family="symmetric_indefinite",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_indefinite_operator",
                trust_level="high",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_test_block_saddle_point_n140",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 100, "n_pressure": 40, "seed": 4302},
                family="block_saddle_point",
                domain="scientific_computing",
                pde_type="mixed_formulation",
                discretization="block_operator_fixture",
                matrix_origin="mixed_pde_linearization",
                trust_level="medium",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
                has_block_structure=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_test_badly_scaled_spd_n120",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 120, "condition_scale": 1e12},
                family="badly_scaled_spd",
                domain="numerical_linear_algebra",
                matrix_origin="scaling_stress_test",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_test_bad_singular",
            generator="bad",
            params=_with_metadata(
                {},
                family="singular_bad_case",
                domain="numerical_linear_algebra",
                matrix_origin="failure_fixture",
                trust_level="high",
                is_spd=False,
                has_nullspace=True,
            ),
        ),
    ]


def list_workshop_extended_generalization_suite() -> list[BenchmarkCaseSpec]:
    return [
        *[
            spec.model_copy(update={"case_id": f"wsx_gen_{spec.case_id}"})
            for spec in list_matrix_market_fixture_suite()
        ],
        BenchmarkCaseSpec(
            case_id="wsx_gen_poisson_2d_n32",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 32},
                family="poisson_2d",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                notes="Larger held-out elliptic case outside the training size range.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_gen_convection_diffusion_2d_n22",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 22, "convection_strength": 12.0},
                family="convection_diffusion_2d",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_gen_shifted_graph_laplacian_three_component_n150",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 150, "shift": 1e-4, "components": 3},
                family="shifted_graph_laplacian",
                domain="graph_scientific_computing",
                matrix_origin="graph_laplacian",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_graph_laplacian=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_gen_block_saddle_point_n180",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 120, "n_pressure": 60, "seed": 4401},
                family="block_saddle_point",
                domain="scientific_computing",
                pde_type="mixed_formulation",
                discretization="block_operator_fixture",
                matrix_origin="mixed_pde_linearization",
                trust_level="medium",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
                has_block_structure=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsx_gen_badly_scaled_spd_n160",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 160, "condition_scale": 1e12},
                family="badly_scaled_spd",
                domain="numerical_linear_algebra",
                matrix_origin="scaling_stress_test",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
            ),
        ),
    ]


def list_workshop_extended_v1_suite() -> list[BenchmarkCaseSpec]:
    return [
        *list_workshop_extended_train_suite(),
        *list_workshop_extended_validation_suite(),
        *list_workshop_extended_test_suite(),
        *list_workshop_extended_generalization_suite(),
    ]


def list_workshop_recovery_train_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(
            case_id="wsr_train_metadata_spd_claim_convection_n12",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 12, "convection_strength": 9.0},
                family="metadata_conflict_convection_diffusion",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                notes="Intentional metadata conflict: user claims SPD, matrix is nonsymmetric.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_train_metadata_spd_claim_indefinite_n40",
            generator="symmetric_indefinite",
            params=_with_metadata(
                {"n": 40},
                family="metadata_conflict_symmetric_indefinite",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_indefinite_operator",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_indefinite=False,
                notes="Intentional metadata conflict: user claims SPD but spectral evidence has negative eigenvalues.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_train_zero_diagonal_n50",
            generator="zero_diagonal_nonsingular",
            params=_with_metadata(
                {"n": 50},
                family="recoverable_zero_diagonal",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_pathological_operator",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                notes="Jacobi-style setup is unsafe; robust nonsymmetric workflows should be preferred.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_train_badly_scaled_spd_n100",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 100, "condition_scale": 1e12},
                family="cost_sensitive_badly_scaled_spd",
                domain="numerical_linear_algebra",
                matrix_origin="scaling_stress_test",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
                notes="Tests whether scaling-aware workflows improve cost/robustness under budget.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_train_block_saddle_point_n90",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 64, "n_pressure": 26, "seed": 5101},
                family="recoverable_block_saddle_point",
                domain="scientific_computing",
                pde_type="mixed_formulation",
                discretization="block_operator_fixture",
                matrix_origin="mixed_pde_linearization",
                trust_level="medium",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
                has_block_structure=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_train_convection_diffusion_strong_n18",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 18, "convection_strength": 14.0},
                family="cost_sensitive_convection_diffusion",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_train_shifted_graph_laplacian_tiny_shift_n100",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 100, "shift": 1e-6, "components": 2},
                family="near_singular_shifted_graph_laplacian",
                domain="graph_scientific_computing",
                matrix_origin="graph_laplacian",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_graph_laplacian=True,
                expected_ill_conditioned=True,
                notes="Tiny shift creates a near-nullspace-like ill-conditioned SPD graph case.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_train_bad_singular",
            generator="bad",
            params=_with_metadata(
                {},
                family="singular_bad_case",
                domain="numerical_linear_algebra",
                matrix_origin="failure_fixture",
                trust_level="high",
                is_spd=False,
                has_nullspace=True,
            ),
        ),
    ]


def list_workshop_recovery_validation_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(
            case_id="wsr_val_metadata_spd_claim_convection_n14",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 14, "convection_strength": 11.0},
                family="metadata_conflict_convection_diffusion",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_val_metadata_spd_claim_indefinite_n60",
            generator="symmetric_indefinite",
            params=_with_metadata(
                {"n": 60},
                family="metadata_conflict_symmetric_indefinite",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_indefinite_operator",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_indefinite=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_val_zero_diagonal_n70",
            generator="zero_diagonal_nonsingular",
            params=_with_metadata(
                {"n": 70},
                family="recoverable_zero_diagonal",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_pathological_operator",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_val_badly_scaled_spd_n140",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 140, "condition_scale": 1e13},
                family="cost_sensitive_badly_scaled_spd",
                domain="numerical_linear_algebra",
                matrix_origin="scaling_stress_test",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_val_block_saddle_point_n120",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 86, "n_pressure": 34, "seed": 5201},
                family="recoverable_block_saddle_point",
                domain="scientific_computing",
                pde_type="mixed_formulation",
                discretization="block_operator_fixture",
                matrix_origin="mixed_pde_linearization",
                trust_level="medium",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
                has_block_structure=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_val_bad_singular",
            generator="bad",
            params=_with_metadata(
                {},
                family="singular_bad_case",
                domain="numerical_linear_algebra",
                matrix_origin="failure_fixture",
                trust_level="high",
                is_spd=False,
                has_nullspace=True,
            ),
        ),
    ]


def list_workshop_recovery_test_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(
            case_id="wsr_test_metadata_nonsymmetric_claim_poisson_n24",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 24},
                family="metadata_conflict_poisson",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="pde_discretization",
                trust_level="medium",
                is_spd=False,
                is_symmetric=False,
                notes="Intentional metadata conflict: matrix is SPD but user metadata says nonsymmetric.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_test_metadata_spd_claim_indefinite_n100",
            generator="symmetric_indefinite",
            params=_with_metadata(
                {"n": 100},
                family="metadata_conflict_symmetric_indefinite",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_indefinite_operator",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_indefinite=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_test_convection_diffusion_strong_n22",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 22, "convection_strength": 16.0},
                family="cost_sensitive_convection_diffusion",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_test_zero_diagonal_n100",
            generator="zero_diagonal_nonsingular",
            params=_with_metadata(
                {"n": 100},
                family="recoverable_zero_diagonal",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_pathological_operator",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_test_badly_scaled_spd_n180",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 180, "condition_scale": 1e14},
                family="cost_sensitive_badly_scaled_spd",
                domain="numerical_linear_algebra",
                matrix_origin="scaling_stress_test",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_test_block_saddle_point_n160",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 112, "n_pressure": 48, "seed": 5301},
                family="recoverable_block_saddle_point",
                domain="scientific_computing",
                pde_type="mixed_formulation",
                discretization="block_operator_fixture",
                matrix_origin="mixed_pde_linearization",
                trust_level="medium",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
                has_block_structure=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_test_bad_singular",
            generator="bad",
            params=_with_metadata(
                {},
                family="singular_bad_case",
                domain="numerical_linear_algebra",
                matrix_origin="failure_fixture",
                trust_level="high",
                is_spd=False,
                has_nullspace=True,
            ),
        ),
    ]


def list_workshop_recovery_generalization_suite() -> list[BenchmarkCaseSpec]:
    return [
        BenchmarkCaseSpec(
            case_id="wsr_gen_shifted_graph_laplacian_tiny_shift_n180",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 180, "shift": 1e-7, "components": 3},
                family="near_singular_shifted_graph_laplacian",
                domain="graph_scientific_computing",
                matrix_origin="graph_laplacian",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_graph_laplacian=True,
                expected_ill_conditioned=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_gen_block_saddle_point_n200",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 140, "n_pressure": 60, "seed": 5401},
                family="recoverable_block_saddle_point",
                domain="scientific_computing",
                pde_type="mixed_formulation",
                discretization="block_operator_fixture",
                matrix_origin="mixed_pde_linearization",
                trust_level="medium",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
                has_block_structure=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_gen_metadata_nonsymmetric_claim_poisson_n30",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 30},
                family="metadata_conflict_poisson",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="pde_discretization",
                trust_level="medium",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="wsr_gen_zero_diagonal_n120",
            generator="zero_diagonal_nonsingular",
            params=_with_metadata(
                {"n": 120},
                family="recoverable_zero_diagonal",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_pathological_operator",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
    ]


def list_workshop_recovery_v1_suite() -> list[BenchmarkCaseSpec]:
    return [
        *list_workshop_recovery_train_suite(),
        *list_workshop_recovery_validation_suite(),
        *list_workshop_recovery_test_suite(),
        *list_workshop_recovery_generalization_suite(),
    ]


def list_smoke_suite() -> list[BenchmarkCaseSpec]:
    """Return a small mandatory suite for fast local correctness checks."""
    return [
        BenchmarkCaseSpec(case_id="smoke_poisson_2d_n8", generator="poisson_2d", params={"n": 8}),
        BenchmarkCaseSpec(
            case_id="smoke_convection_diffusion_2d_n7",
            generator="convection_diffusion_2d",
            params={"n": 7, "convection_strength": 4.0},
        ),
        BenchmarkCaseSpec(
            case_id="smoke_zero_diagonal_simple_n20",
            generator="zero_diagonal_nonsingular",
            params=_with_metadata(
                {"n": 20},
                family="zero_diagonal_simple_safe",
                matrix_origin="synthetic_pathological_operator",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                notes="Meeting-note case: simple zero-diagonal matrix should not require a complex preconditioner.",
            ),
        ),
        BenchmarkCaseSpec(case_id="smoke_bad_singular", generator="bad", params=_singular_metadata()),
    ]


def list_challenge_suite() -> list[BenchmarkCaseSpec]:
    """Return the current recovery/challenge suite under the formal benchmark name."""
    return list_workshop_recovery_v1_suite()


def list_publication_suite() -> list[BenchmarkCaseSpec]:
    """Return representative cases for paper-grade tables and figures."""
    return [
        BenchmarkCaseSpec(
            case_id="pub_amg_favorable_poisson_2d_n24",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 24},
                family="amg_favorable_spd",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                notes="AMG-favorable SPD elliptic operator.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="pub_iterative_required_poisson_2d_n80",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 80},
                family="iterative_required_spd_elliptic",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                allow_direct=False,
                prefer_iterative=True,
                notes="Medium-scale deployment-style case: direct factorization is disallowed by user/resource constraint.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="pub_ilu_fill_sensitive_diagonal_n180",
            generator="diagonal_dominant",
            params=_with_metadata(
                {"n": 180, "density": 0.02, "seed": 6101},
                family="ilu_fill_sensitive_sparse",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_sparse_operator",
                trust_level="medium",
                is_symmetric=False,
                notes="Tests ILU parameter cost/fill tradeoffs.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="pub_bicgstab_unstable_convection_n18",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 18, "convection_strength": 12.0},
                family="nonsymmetric_transport",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                notes="Nonsymmetric transport-diffusion case for GMRES/BiCGSTAB behavior.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="pub_iterative_required_convection_n50",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 50, "convection_strength": 20.0},
                family="iterative_required_nonsymmetric_transport",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                allow_direct=False,
                prefer_iterative=True,
                notes="Medium-scale nonsymmetric deployment-style case where direct fallback is intentionally unavailable.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="pub_gmres_restart_sensitive_n22",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 22, "convection_strength": 16.0},
                family="gmres_restart_sensitive",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="pub_scaled_ill_conditioned_spd_n120",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 120, "condition_scale": 1e13},
                family="scaled_ill_conditioned_spd",
                domain="numerical_linear_algebra",
                matrix_origin="scaling_stress_test",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="pub_near_singular_graph_laplacian_n140",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 140, "shift": 1e-7, "components": 2},
                family="near_singular_shifted_graph_laplacian",
                domain="graph_scientific_computing",
                matrix_origin="graph_laplacian",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_graph_laplacian=True,
                expected_ill_conditioned=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="pub_block_saddle_point_n160",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 112, "n_pressure": 48, "seed": 6102},
                family="block_saddle_point",
                domain="scientific_computing",
                pde_type="mixed_formulation",
                discretization="block_operator_fixture",
                matrix_origin="mixed_pde_linearization",
                trust_level="medium",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
                has_block_structure=True,
            ),
        ),
        BenchmarkCaseSpec(case_id="pub_bad_singular_cg_gmres_only", generator="bad", params=_singular_metadata()),
    ]


def list_risk_suite() -> list[BenchmarkCaseSpec]:
    """Return fail-closed and repair-oriented cases discussed in the teacher meeting."""
    return [
        BenchmarkCaseSpec(
            case_id="risk_zero_diagonal_simple_n70",
            generator="zero_diagonal_nonsingular",
            params=_with_metadata(
                {"n": 70},
                family="zero_diagonal_simple_safe",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_pathological_operator",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                notes="Meeting-note case: evaluate no-preconditioner/simple-safe path before complex preconditioners.",
            ),
        ),
        BenchmarkCaseSpec(case_id="risk_bad_singular_cg_gmres_only", generator="bad", params=_singular_metadata()),
        BenchmarkCaseSpec(
            case_id="risk_near_singular_but_solvable_graph_n100",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 100, "shift": 1e-5, "components": 2},
                family="near_singular_but_solvable",
                domain="graph_scientific_computing",
                matrix_origin="graph_laplacian",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_graph_laplacian=True,
                expected_ill_conditioned=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="risk_same_size_sim_seed_a_n120",
            generator="diagonal_dominant",
            params=_with_metadata(
                {"n": 120, "density": 0.02, "seed": 6201},
                family="same_size_different_simulation",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_sparse_operator",
                trust_level="medium",
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="risk_same_size_sim_seed_b_n120",
            generator="diagonal_dominant",
            params=_with_metadata(
                {"n": 120, "density": 0.02, "seed": 6202},
                family="same_size_different_simulation",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_sparse_operator",
                trust_level="medium",
                is_symmetric=False,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="risk_same_matrix_low_budget_n80",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 80, "condition_scale": 1e10},
                family="same_matrix_different_budget",
                domain="numerical_linear_algebra",
                matrix_origin="scaling_stress_test",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
                budget=1,
                max_solver_time_sec=0.05,
                risk_tolerance="conservative",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="risk_same_matrix_relaxed_budget_n80",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 80, "condition_scale": 1e10},
                family="same_matrix_different_budget",
                domain="numerical_linear_algebra",
                matrix_origin="scaling_stress_test",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
                budget=5,
                max_solver_time_sec=0.5,
                risk_tolerance="balanced",
            ),
        ),
    ]


def list_multi_rhs_suite() -> list[BenchmarkCaseSpec]:
    """Return same-A cases intended for multi-RHS setup-amortization experiments."""
    return [
        BenchmarkCaseSpec(
            case_id="multi_rhs_poisson_2d_n24",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 24},
                family="multi_rhs_amg_favorable_spd",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                multiple_rhs=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_iterative_required_poisson_2d_n40",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 40},
                family="multi_rhs_iterative_required_spd",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes="Repeated-RHS case where direct factorization is excluded by deployment constraints.",
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_convection_diffusion_n16",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 16, "convection_strength": 8.0},
                family="multi_rhs_nonsymmetric_transport",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="upwind_finite_difference",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                multiple_rhs=True,
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_diagonal_dominant_n160",
            generator="diagonal_dominant",
            params=_with_metadata(
                {"n": 160, "density": 0.02, "seed": 6301},
                family="multi_rhs_sparse_operator",
                domain="numerical_linear_algebra",
                matrix_origin="synthetic_sparse_operator",
                trust_level="medium",
                is_symmetric=False,
                multiple_rhs=True,
            ),
        ),
    ]


def list_multi_rhs_seed_variant_suite() -> list[BenchmarkCaseSpec]:
    """Return same-size multi-RHS cases that differ only by simulation/random seed."""
    seeds = [7001, 7002, 7003, 7004]
    return [
        BenchmarkCaseSpec(
            case_id=f"multi_rhs_seed_diagdom_n160_seed{seed}",
            generator="diagonal_dominant",
            params=_with_metadata(
                {"n": 160, "density": 0.02, "seed": seed},
                family="multi_rhs_same_size_seed_diagonal_dominant",
                domain="numerical_linear_algebra",
                matrix_origin="same_size_simulation_seed_sweep",
                trust_level="medium",
                is_symmetric=False,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "V3 seed-variant suite: matrices have the same size and sparsity target "
                    "but different generated operator entries, testing whether memory transfers "
                    "safely across same-size simulation variants."
                ),
            ),
        )
        for seed in seeds
    ]


def list_multi_rhs_parameter_variant_suite() -> list[BenchmarkCaseSpec]:
    """Return same-size PDE-like multi-RHS cases with different physical parameters."""
    strengths = [2.0, 8.0, 20.0]
    return [
        BenchmarkCaseSpec(
            case_id=f"multi_rhs_param_convection_diffusion_n50_c{int(strength)}",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 50, "convection_strength": strength},
                family="multi_rhs_same_size_convection_diffusion_parameter_sweep",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="finite_difference_upwind_like",
                matrix_origin="same_size_pde_parameter_sweep",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "V3 parameter-variant suite: same 2D grid size but different convection strengths, "
                    "testing whether workflow-performance memory transfers across related PDE-derived workloads."
                ),
            ),
        )
        for strength in strengths
    ]


def list_multi_rhs_parameter_variant_long_suite() -> list[BenchmarkCaseSpec]:
    """Return a longer same-grid PDE-like sequence for memory break-even studies."""
    strengths = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0]
    return [
        BenchmarkCaseSpec(
            case_id=f"multi_rhs_param_long_convection_diffusion_n50_c{int(strength)}",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 50, "convection_strength": strength},
                family="multi_rhs_long_convection_diffusion_parameter_sweep",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="finite_difference_upwind_like",
                matrix_origin="same_size_pde_parameter_sweep_long",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "V3 long parameter-sweep suite: same 50x50 2D grid but many convection strengths, "
                    "used to estimate when verifier-backed workflow memory amortizes bootstrap search cost."
                ),
            ),
        )
        for strength in strengths
    ]


def list_multi_rhs_time_stepping_drift_suite() -> list[BenchmarkCaseSpec]:
    """Return a slowly drifting same-grid PDE-like sequence for time-stepping studies."""
    strengths = [6.0, 6.25, 6.5, 6.75, 7.0, 7.25, 7.5, 7.75, 8.0]
    return [
        BenchmarkCaseSpec(
            case_id=f"multi_rhs_timestep_convection_diffusion_n50_t{step:02d}",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 50, "convection_strength": strength},
                family="multi_rhs_time_stepping_convection_diffusion_drift",
                domain="scientific_computing",
                pde_type="time_dependent_convection_diffusion",
                discretization="finite_difference_upwind_like_implicit_step_proxy",
                matrix_origin="same_size_pde_time_stepping_drift",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    f"V3 time-stepping drift suite: implicit-step proxy {step} with slowly changing "
                    f"convection strength {strength}; used to test verifier-backed workflow memory "
                    "under gradual simulation drift."
                ),
            ),
        )
        for step, strength in enumerate(strengths)
    ]


def list_multi_rhs_pde_heat_time_stepping_suite() -> list[BenchmarkCaseSpec]:
    """Return an SPD implicit-heat sequence with gradually changing time-step size."""
    dts = [0.02, 0.03, 0.04, 0.055, 0.07, 0.09, 0.12, 0.16, 0.22]
    return [
        BenchmarkCaseSpec(
            case_id=f"multi_rhs_heat_implicit_n45_t{step:02d}",
            generator="implicit_heat_2d",
            params=_with_metadata(
                {"n": 45, "dt": dt, "diffusivity": 1.0},
                family="multi_rhs_pde_implicit_heat_time_stepping",
                domain="scientific_computing",
                pde_type="time_dependent_heat_equation",
                discretization="implicit_euler_finite_difference_5_point",
                boundary_condition="homogeneous_dirichlet_proxy",
                matrix_origin="pde_time_stepping_implicit_heat",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    f"V3 PDE-derived implicit heat step {step}: same 45x45 grid, dt={dt}; "
                    "tests whether verifier-backed memory and repair-depth control transfer across "
                    "smooth SPD time-stepping operators."
                ),
            ),
        )
        for step, dt in enumerate(dts)
    ]


def list_multi_rhs_regime_switch_suite() -> list[BenchmarkCaseSpec]:
    """Return an ordered heterogeneous sequence that forces stale-memory repair."""
    return [
        BenchmarkCaseSpec(
            case_id="multi_rhs_regime_badly_scaled_spd_n220",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 220, "condition_scale": 1e8},
                family="multi_rhs_regime_switch_badly_scaled_spd",
                domain="scientific_computing",
                matrix_origin="same_workflow_sequence_regime_switch",
                trust_level="medium",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "V3 regime-switch step: starts with a cheap badly scaled SPD proxy, "
                    "so later cost regressions can be detected against verifier-backed memory."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_regime_convection_diffusion_n70_c12",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 70, "convection_strength": 12.0},
                family="multi_rhs_regime_switch_convection_diffusion",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="finite_difference_upwind_like",
                matrix_origin="same_workflow_sequence_regime_switch",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "V3 regime-switch step: nonsymmetric transport proxy where stale memory from "
                    "the previous SPD step can still validate but become cost-inefficient."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_regime_graph_laplacian_n1200",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 1200, "shift": 1e-3, "components": 3},
                family="multi_rhs_regime_switch_graph_laplacian",
                domain="scientific_computing",
                pde_type="elliptic_or_network_diffusion",
                matrix_origin="same_workflow_sequence_regime_switch",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_graph_laplacian=True,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "V3 regime-switch step: graph-Laplacian-like SPD proxy after nonsymmetric "
                    "transport, testing whether the policy can avoid stale workflow choices."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_regime_saddle_point_n360",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 252, "n_pressure": 108, "seed": 9301},
                family="multi_rhs_regime_switch_saddle_point",
                domain="scientific_computing",
                pde_type="mixed_or_incompressible_flow",
                matrix_origin="same_workflow_sequence_regime_switch",
                trust_level="medium",
                is_spd=False,
                is_symmetric=False,
                is_indefinite=True,
                has_block_structure=True,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "V3 regime-switch step: indefinite block-system proxy that should favor "
                    "robust nonsymmetric workflows over SPD assumptions."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_regime_convection_diffusion_n85_c20",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 85, "convection_strength": 20.0},
                family="multi_rhs_regime_switch_strong_convection",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="finite_difference_upwind_like",
                matrix_origin="same_workflow_sequence_regime_switch",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "V3 regime-switch step: larger strong-convection proxy where the best "
                    "workflow can differ from earlier sequence evidence."
                ),
            ),
        ),
    ]


def list_multi_rhs_parameter_variant_large_suite() -> list[BenchmarkCaseSpec]:
    """Return larger same-grid PDE-like multi-RHS cases for retimed V3 evidence."""
    strengths = [2.0, 8.0, 20.0]
    return [
        BenchmarkCaseSpec(
            case_id=f"multi_rhs_param_convection_diffusion_n85_c{int(strength)}",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 85, "convection_strength": strength},
                family="multi_rhs_same_size_convection_diffusion_parameter_sweep_large",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="finite_difference_upwind_like",
                matrix_origin="same_size_pde_parameter_sweep_large",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "V3 large parameter-variant suite: same 85x85 2D grid but different convection strengths, "
                    "used to retime cross-parameter workflow-memory evidence at a larger scale than n=50."
                ),
            ),
        )
        for strength in strengths
    ]


def list_formal_sequence_suite() -> list[BenchmarkCaseSpec]:
    """Return six fixed-dimension, six-step Q sequences for formal RQ3-Q.

    These cases are separate from the historical 167-entry compatibility suite.
    Their families are forced into the formal-evaluation split before any solver
    or provider outcome is observed.
    """
    cases: list[BenchmarkCaseSpec] = []
    for step, strength in enumerate((2.0, 5.0, 8.0, 12.0, 16.0, 20.0)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"formal_sequence__qparam_convection_n85_s{step:02d}",
                generator="convection_diffusion_2d",
                params=_with_metadata(
                    {"n": 85, "convection_strength": strength},
                    family="formal_q_parameter_sweep_convection_n85",
                    domain="scientific_computing",
                    pde_type="convection_diffusion",
                    discretization="finite_difference_upwind_like",
                    matrix_origin="formal_same_grid_parameter_sweep",
                    trust_level="high",
                    is_spd=False,
                    is_symmetric=False,
                    allow_direct=False,
                    prefer_iterative=True,
                ),
            )
        )
    for step, seed in enumerate((7101, 7102, 7103, 7104, 7105, 7106)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"formal_sequence__qseed_diagdom_n160_s{step:02d}",
                generator="diagonal_dominant",
                params=_with_metadata(
                    {"n": 160, "density": 0.02, "seed": seed},
                    family="formal_q_simulation_seed_sweep_n160",
                    domain="numerical_linear_algebra",
                    matrix_origin="formal_same_size_simulation_seed_sweep",
                    trust_level="medium",
                    is_symmetric=False,
                    allow_direct=False,
                    prefer_iterative=True,
                ),
            )
        )
    for step, shift in enumerate((1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"formal_sequence__qgraph_shift_n145_s{step:02d}",
                generator="shifted_graph_laplacian",
                params=_with_metadata(
                    {"n": 145, "shift": shift, "components": 2},
                    family="formal_q_graph_shift_sweep_n145",
                    domain="graph_scientific_computing",
                    pde_type="elliptic_or_network_diffusion",
                    matrix_origin="formal_graph_shift_sweep",
                    trust_level="high",
                    is_spd=True,
                    is_symmetric=True,
                    is_graph_laplacian=True,
                    allow_direct=False,
                    prefer_iterative=True,
                ),
            )
        )
    for step, dt in enumerate((0.02, 0.04, 0.07, 0.11, 0.16, 0.24)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"formal_sequence__qheat_implicit_n47_s{step:02d}",
                generator="implicit_heat_2d",
                params=_with_metadata(
                    {"n": 47, "dt": dt, "diffusivity": 1.0},
                    family="formal_q_implicit_heat_timestep_n47",
                    domain="scientific_computing",
                    pde_type="time_dependent_heat_equation",
                    discretization="implicit_euler_finite_difference_5_point",
                    boundary_condition="homogeneous_dirichlet_proxy",
                    matrix_origin="formal_pde_heat_time_stepping",
                    trust_level="high",
                    is_spd=True,
                    is_symmetric=True,
                    allow_direct=False,
                    prefer_iterative=True,
                ),
            )
        )
    for step, strength in enumerate((6.0, 6.4, 6.8, 7.2, 7.6, 8.0)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"formal_sequence__qtransport_drift_n60_s{step:02d}",
                generator="convection_diffusion_2d",
                params=_with_metadata(
                    {"n": 60, "convection_strength": strength},
                    family="formal_q_transport_timestep_drift_n60",
                    domain="scientific_computing",
                    pde_type="time_dependent_convection_diffusion",
                    discretization="finite_difference_upwind_like_implicit_step_proxy",
                    matrix_origin="formal_pde_transport_time_stepping",
                    trust_level="high",
                    is_spd=False,
                    is_symmetric=False,
                    allow_direct=False,
                    prefer_iterative=True,
                ),
            )
        )
    for step, condition_scale in enumerate((1e2, 1e4, 1e6, 1e8, 1e10, 1e12)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"formal_sequence__qscaled_spd_n150_s{step:02d}",
                generator="badly_scaled_spd",
                params=_with_metadata(
                    {"n": 150, "condition_scale": condition_scale},
                    family="formal_q_condition_drift_scaled_spd_n150",
                    domain="numerical_linear_algebra",
                    matrix_origin="formal_conditioning_drift",
                    trust_level="high",
                    is_spd=True,
                    is_symmetric=True,
                    expected_ill_conditioned=True,
                    allow_direct=False,
                    prefer_iterative=True,
                ),
            )
        )
    return cases


def list_formal_mathematical_screening_suite() -> list[BenchmarkCaseSpec]:
    """Outcome-blind systems separating inconsistency, singularity, and numerical risk."""

    cases: list[BenchmarkCaseSpec] = []
    for n in (31, 47, 73, 109):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"formal_screening__inconsistent_zero_row_n{n}",
                generator="inconsistent_zero_row",
                params={"n": n},
            )
        )
    for n, components in ((40, 1), (64, 2), (81, 3)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"formal_screening__compatible_singular_laplacian_n{n}_c{components}",
                generator="compatible_singular_laplacian",
                params={"n": n, "components": components},
            )
        )
    for n, components in ((52, 2), (90, 3)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"formal_screening__compatible_zero_rhs_laplacian_n{n}_c{components}",
                generator="compatible_singular_zero_rhs",
                params={"n": n, "components": components},
            )
        )
    for n, shift, components in ((101, 1e-8, 1), (127, 1e-10, 2)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"formal_screening__near_singular_graph_n{n}_c{components}",
                generator="shifted_graph_laplacian",
                params=_with_metadata(
                    {"n": n, "shift": shift, "components": components},
                    family="formal_screening_near_singular_solvable",
                    domain="graph_scientific_computing",
                    matrix_origin="formal_mathematical_screening",
                    trust_level="high",
                    is_spd=True,
                    is_symmetric=True,
                    is_graph_laplacian=True,
                    expected_ill_conditioned=True,
                    allow_direct=False,
                    prefer_iterative=True,
                ),
            )
        )
    cases.append(
        BenchmarkCaseSpec(
            case_id="formal_screening__zero_diagonal_nonsingular_n91",
            generator="zero_diagonal_nonsingular",
            params=_with_metadata(
                {"n": 91},
                family="formal_screening_zero_diagonal_nonsingular",
                domain="numerical_linear_algebra",
                matrix_origin="formal_mathematical_screening",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                allow_direct=False,
                prefer_iterative=True,
            ),
        )
    )
    return cases


def list_external_lifecycle_stress_q_suite() -> list[BenchmarkCaseSpec]:
    """Return four prespecified Q appendix families absent from the main panel.

    Every family has six systems with a fixed state dimension, so verified warm
    starts and policy carryover remain well-defined. These are appendix stress
    tests and must never be inserted into an already frozen main campaign.
    """
    cases: list[BenchmarkCaseSpec] = []
    for step, diffusivity in enumerate((0.25, 0.5, 1.0, 2.0, 4.0, 8.0)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"appendix_q__heat_diffusivity_n55_s{step:02d}",
                generator="implicit_heat_2d",
                params=_with_metadata(
                    {"n": 55, "dt": 0.08, "diffusivity": diffusivity},
                    family="appendix_q_heat_diffusivity_sweep_n55",
                    domain="scientific_computing",
                    pde_type="time_dependent_heat_equation",
                    discretization="implicit_euler_finite_difference_5_point",
                    matrix_origin="appendix_fixed_grid_diffusivity_sweep",
                    trust_level="high",
                    is_spd=True,
                    is_symmetric=True,
                    allow_direct=False,
                    prefer_iterative=True,
                ),
            )
        )
    for step, components in enumerate((1, 2, 3, 4, 5, 6)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"appendix_q__graph_topology_n180_s{step:02d}",
                generator="shifted_graph_laplacian",
                params=_with_metadata(
                    {"n": 180, "shift": 1e-4, "components": components},
                    family="appendix_q_graph_topology_drift_n180",
                    domain="graph_scientific_computing",
                    pde_type="network_diffusion",
                    matrix_origin="appendix_fixed_size_graph_topology_drift",
                    trust_level="high",
                    is_spd=True,
                    is_symmetric=True,
                    is_graph_laplacian=True,
                    allow_direct=False,
                    prefer_iterative=True,
                ),
            )
        )
    for step, seed in enumerate((8201, 8202, 8203, 8204, 8205, 8206)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"appendix_q__saddle_coupling_n300_s{step:02d}",
                generator="block_saddle_point",
                params=_with_metadata(
                    {"n_velocity": 210, "n_pressure": 90, "seed": seed},
                    family="appendix_q_saddle_coupling_seed_sweep_n300",
                    domain="scientific_computing",
                    pde_type="mixed_or_incompressible_flow",
                    matrix_origin="appendix_fixed_block_shape_coupling_sweep",
                    trust_level="medium",
                    is_spd=False,
                    is_symmetric=True,
                    is_indefinite=True,
                    has_block_structure=True,
                    allow_direct=False,
                    prefer_iterative=True,
                ),
            )
        )
    for step, condition_scale in enumerate((1e3, 1e5, 1e7, 1e9, 1e11, 1e13)):
        cases.append(
            BenchmarkCaseSpec(
                case_id=f"appendix_q__ill_conditioned_spd_n220_s{step:02d}",
                generator="ill_conditioned_spd",
                params=_with_metadata(
                    {"n": 220, "condition_scale": condition_scale},
                    family="appendix_q_ill_conditioned_spd_drift_n220",
                    domain="numerical_linear_algebra",
                    matrix_origin="appendix_conditioning_drift_distinct_generator",
                    trust_level="high",
                    is_spd=True,
                    is_symmetric=True,
                    expected_ill_conditioned=True,
                    allow_direct=False,
                    prefer_iterative=True,
                ),
            )
        )
    return cases


def list_multi_rhs_fixture_proxy_suite() -> list[BenchmarkCaseSpec]:
    """Return fixed offline fixture/proxy cases for more realistic V3 workload evidence."""
    return [
        BenchmarkCaseSpec(
            case_id="multi_rhs_fixture_mm_spd_chain_6",
            generator="matrix_market",
            params=_with_metadata(
                {"matrix_path": "data/matrices/matrix_market/fixture_spd_chain_6.mtx"},
                family="multi_rhs_offline_fixture_spd",
                domain="scientific_computing",
                matrix_origin="offline_matrix_market_fixture",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "Small fixed Matrix Market fixture used as a reproducibility smoke proxy, "
                    "not as a performance-scale claim."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_fixture_mm_unsymmetric_convection_6",
            generator="matrix_market",
            params=_with_metadata(
                {"matrix_path": "data/matrices/matrix_market/fixture_unsymmetric_convection_6.mtx"},
                family="multi_rhs_offline_fixture_nonsymmetric",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                matrix_origin="offline_matrix_market_fixture",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "Small fixed nonsymmetric Matrix Market fixture for fail-closed grammar and "
                    "workflow dispatch checks."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_fixture_mm_zero_diagonal_6",
            generator="matrix_market",
            params=_with_metadata(
                {"matrix_path": "data/matrices/matrix_market/fixture_zero_diagonal_6.mtx"},
                family="multi_rhs_offline_fixture_zero_diagonal",
                domain="scientific_computing",
                matrix_origin="offline_matrix_market_fixture",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "Small fixed zero-diagonal fixture checking that Jacobi-style preconditioners "
                    "are not blindly treated as safe."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_fixture_graph_laplacian_n140",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 140, "shift": 1e-3, "components": 2},
                family="multi_rhs_fixture_proxy_graph_laplacian",
                domain="scientific_computing",
                pde_type="elliptic_or_network_diffusion",
                matrix_origin="offline_pde_or_suitesparse_proxy",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_graph_laplacian=True,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "Fixed offline proxy for graph-Laplacian-like sparse systems common in "
                    "PDE and network diffusion workloads."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_fixture_saddle_point_n120",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 84, "n_pressure": 36, "seed": 8301},
                family="multi_rhs_fixture_proxy_saddle_point",
                domain="scientific_computing",
                pde_type="mixed_or_incompressible_flow",
                matrix_origin="offline_pde_or_suitesparse_proxy",
                trust_level="medium",
                is_spd=False,
                is_symmetric=False,
                is_indefinite=True,
                has_block_structure=True,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "Fixed offline proxy for indefinite block systems where CG-style SPD "
                    "assumptions should not be trusted."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_fixture_badly_scaled_spd_n120",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 120, "condition_scale": 1e8},
                family="multi_rhs_fixture_proxy_badly_scaled_spd",
                domain="scientific_computing",
                matrix_origin="offline_pde_or_suitesparse_proxy",
                trust_level="medium",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "Fixed offline proxy for ill-scaled SPD systems where preprocessing, "
                    "preconditioner strength, and verifier feedback matter."
                ),
            ),
        ),
    ]


def list_multi_rhs_fixture_proxy_large_suite() -> list[BenchmarkCaseSpec]:
    """Return larger fixed offline proxies for V3 scalability-gate evidence."""
    return [
        BenchmarkCaseSpec(
            case_id="multi_rhs_large_proxy_convection_diffusion_n70_c12",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 70, "convection_strength": 12.0},
                family="multi_rhs_large_proxy_convection_diffusion",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="finite_difference_upwind_like",
                matrix_origin="offline_large_pde_or_suitesparse_proxy",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "Larger fixed nonsymmetric PDE-like proxy for scalability-gate evaluation; "
                    "matrix size is 70x70 grid rather than a tiny fixture."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_large_proxy_graph_laplacian_n1200",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 1200, "shift": 1e-3, "components": 3},
                family="multi_rhs_large_proxy_graph_laplacian",
                domain="scientific_computing",
                pde_type="elliptic_or_network_diffusion",
                matrix_origin="offline_large_pde_or_suitesparse_proxy",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_graph_laplacian=True,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "Larger fixed graph-Laplacian-like proxy with multiple connected components "
                    "and a diagonal shift; used to test scalable iterative workflow decisions."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_large_proxy_saddle_point_n360",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 252, "n_pressure": 108, "seed": 9301},
                family="multi_rhs_large_proxy_saddle_point",
                domain="scientific_computing",
                pde_type="mixed_or_incompressible_flow",
                matrix_origin="offline_large_pde_or_suitesparse_proxy",
                trust_level="medium",
                is_spd=False,
                is_symmetric=False,
                is_indefinite=True,
                has_block_structure=True,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "Larger fixed indefinite block-system proxy; CG-style assumptions should be "
                    "rejected and GMRES/BiCGSTAB-style workflows should be preferred."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="multi_rhs_large_proxy_badly_scaled_spd_n220",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 220, "condition_scale": 1e8},
                family="multi_rhs_large_proxy_badly_scaled_spd",
                domain="scientific_computing",
                matrix_origin="offline_large_pde_or_suitesparse_proxy",
                trust_level="medium",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
                multiple_rhs=True,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "Larger ill-scaled SPD proxy for testing whether the harness avoids "
                    "unpreconditioned workflows that can exceed budget."
                ),
            ),
        ),
    ]


def list_v3_repair_success_suite() -> list[BenchmarkCaseSpec]:
    """Return legal-but-bad cases for testing execution-driven repair.

    These cases are not supposed to be rejected by pre-execution validation.
    The intended stress pattern is: a cheap or under-parameterized action is
    legal, but may stagnate, exceed residual tolerance, or waste the budget.
    The repair loop should then use the public trace to choose stronger
    parameters, scaling, or a different iterative family.
    """
    return [
        BenchmarkCaseSpec(
            case_id="v3repair_scaled_spd_short_probe_n160",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 160, "condition_scale": 1e13},
                family="v3_repair_legal_but_bad_scaled_spd",
                domain="numerical_linear_algebra",
                matrix_origin="repair_stress_scaled_spd",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
                allow_direct=False,
                prefer_iterative=True,
                budget=3,
                risk_tolerance="aggressive",
                notes=(
                    "Repair-success stress case: a legal cheap first action such as short-restart "
                    "GMRES or unscaled CG may stagnate on the ill-scaled SPD operator; a valid "
                    "repair should use scaling, stronger ILU, AMG, MINRES, or CG with safer parameters."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="v3repair_convection_short_restart_n28",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 28, "convection_strength": 22.0},
                family="v3_repair_gmres_restart_sensitive_transport",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                discretization="finite_difference_upwind_like",
                matrix_origin="repair_stress_transport",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                allow_direct=False,
                prefer_iterative=True,
                budget=3,
                risk_tolerance="aggressive",
                notes=(
                    "Repair-success stress case: small-restart/no-preconditioner GMRES is legal "
                    "but may stagnate on strong transport; repair should increase restart, tune ILU, "
                    "or switch to LGMRES/BiCGSTAB with verified residual."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="v3repair_graph_near_nullspace_n180",
            generator="shifted_graph_laplacian",
            params=_with_metadata(
                {"n": 180, "shift": 1e-8, "components": 3},
                family="v3_repair_near_nullspace_graph",
                domain="graph_scientific_computing",
                matrix_origin="repair_stress_near_singular_graph_laplacian",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                is_graph_laplacian=True,
                expected_ill_conditioned=True,
                allow_direct=False,
                prefer_iterative=True,
                budget=3,
                notes=(
                    "Repair-success stress case: the system is compatible but near-nullspace dominated; "
                    "a legal cheap iterative action may underperform and should be repaired toward AMG, "
                    "MINRES/CG, or stronger tolerance-compatible preconditioning."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="v3repair_ilu_fill_sensitive_diagdom_n260",
            generator="diagonal_dominant",
            params=_with_metadata(
                {"n": 260, "density": 0.015, "seed": 9701},
                family="v3_repair_ilu_parameter_sensitive_sparse",
                domain="numerical_linear_algebra",
                matrix_origin="repair_stress_sparse_ilu_parameter_tuning",
                trust_level="medium",
                is_symmetric=False,
                allow_direct=False,
                prefer_iterative=True,
                budget=3,
                notes=(
                    "Repair-success stress case: legal ILU parameters can be too light or too costly; "
                    "repair should tune drop_tol/fill_factor or select a different Krylov method."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="v3repair_saddle_point_gmres_probe_n180",
            generator="block_saddle_point",
            params=_with_metadata(
                {"n_velocity": 126, "n_pressure": 54, "seed": 9702},
                family="v3_repair_indefinite_block_system",
                domain="scientific_computing",
                pde_type="mixed_formulation",
                matrix_origin="repair_stress_saddle_point",
                trust_level="medium",
                is_spd=False,
                is_symmetric=True,
                is_indefinite=True,
                has_block_structure=True,
                allow_direct=False,
                prefer_iterative=True,
                budget=3,
                notes=(
                    "Repair-success stress case: SPD-specialized actions should be rejected early, "
                    "but legal weak GMRES/BiCGSTAB probes can still fail and should be repaired using "
                    "trace-backed nonsymmetric/indefinite-safe alternatives."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="v3repair_heat_tight_budget_n55",
            generator="implicit_heat_2d",
            params=_with_metadata(
                {"n": 55, "dt": 0.22, "diffusivity": 1.0},
                family="v3_repair_budget_sensitive_implicit_heat",
                domain="scientific_computing",
                pde_type="time_dependent_heat_equation",
                discretization="implicit_euler_finite_difference_5_point",
                matrix_origin="repair_stress_pde_time_step",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                allow_direct=False,
                prefer_iterative=True,
                multiple_rhs=True,
                budget=3,
                max_solver_time_sec=0.4,
                notes=(
                    "Repair-success stress case: an implicit PDE time-step operator under a solver-time "
                    "budget may need stronger setup or a cheap-first strategy followed by repair."
                ),
            ),
        ),
    ]


def list_v3_natural_language_constraints_suite() -> list[BenchmarkCaseSpec]:
    """Return cases where natural-language-like metadata and hard constraints matter."""
    return [
        BenchmarkCaseSpec(
            case_id="v3nl_direct_forbidden_poisson_n70",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 70},
                family="v3_nl_direct_forbidden_elliptic",
                domain="scientific_computing",
                pde_type="elliptic",
                discretization="finite_difference_5_point",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                allow_direct=False,
                prefer_iterative=True,
                target_accuracy=1e-8,
                budget=3,
                notes=(
                    "User context: this is a PDE-derived matrix with memory constraints; direct "
                    "factorization is not allowed, target accuracy is 1e-8, and the agent should "
                    "select an iterative solver/preconditioner."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="v3nl_memory_limited_diagdom_n240",
            generator="diagonal_dominant",
            params=_with_metadata(
                {"n": 240, "density": 0.02, "seed": 9801},
                family="v3_nl_memory_limited_sparse_operator",
                domain="numerical_linear_algebra",
                matrix_origin="sparse_simulation_operator",
                trust_level="medium",
                is_symmetric=False,
                allow_direct=False,
                prefer_iterative=True,
                memory_limit_bytes=20_000_000,
                budget=3,
                notes=(
                    "User context: limited memory budget, direct solver disabled, prefer iterative "
                    "methods and avoid unnecessarily high-fill preconditioners."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="v3nl_metadata_conflict_poisson_claim_nonsym_n32",
            generator="poisson_2d",
            params=_with_metadata(
                {"n": 32},
                family="v3_nl_metadata_conflict",
                domain="scientific_computing",
                pde_type="elliptic",
                matrix_origin="pde_discretization",
                trust_level="medium",
                is_spd=False,
                is_symmetric=False,
                allow_direct=False,
                prefer_iterative=True,
                notes=(
                    "User context intentionally conflicts with numerical evidence: metadata claims "
                    "nonsymmetric, but matrix profiling should detect SPD structure and report the conflict."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="v3nl_tight_accuracy_convection_n24",
            generator="convection_diffusion_2d",
            params=_with_metadata(
                {"n": 24, "convection_strength": 12.0},
                family="v3_nl_tight_accuracy_transport",
                domain="scientific_computing",
                pde_type="convection_diffusion",
                matrix_origin="pde_discretization",
                trust_level="high",
                is_spd=False,
                is_symmetric=False,
                allow_direct=False,
                prefer_iterative=True,
                target_accuracy=1e-10,
                budget=4,
                notes=(
                    "User context: nonsymmetric PDE-derived transport matrix, direct solver disallowed, "
                    "tight target accuracy 1e-10; LLM tolerance hints cannot relax validator threshold."
                ),
            ),
        ),
        BenchmarkCaseSpec(
            case_id="v3nl_budget_conservative_scaled_spd_n120",
            generator="badly_scaled_spd",
            params=_with_metadata(
                {"n": 120, "condition_scale": 1e12},
                family="v3_nl_budget_conservative_scaled_spd",
                domain="numerical_linear_algebra",
                matrix_origin="budget_constrained_scaling_stress",
                trust_level="high",
                is_spd=True,
                is_symmetric=True,
                expected_ill_conditioned=True,
                allow_direct=False,
                prefer_iterative=True,
                budget=2,
                max_solver_time_sec=0.15,
                risk_tolerance="conservative",
                notes=(
                    "User context: strict budget and conservative risk tolerance; agent should avoid "
                    "unbounded search while still respecting true-residual validation."
                ),
            ),
        ),
    ]


def list_v3_simulation_like_suite() -> list[BenchmarkCaseSpec]:
    """Return a compact PDE/simulation-like suite using existing workload axes."""
    return [
        *list_multi_rhs_suite(),
        *list_multi_rhs_parameter_variant_suite(),
        *list_multi_rhs_time_stepping_drift_suite(),
        *list_multi_rhs_pde_heat_time_stepping_suite(),
        *list_multi_rhs_regime_switch_suite(),
    ]


def list_v3_extension_suite() -> list[BenchmarkCaseSpec]:
    """Return all optional V3 extension cases without changing the 167 protocol."""
    return [
        *list_v3_repair_success_suite(),
        *list_v3_natural_language_constraints_suite(),
        *list_v3_simulation_like_suite(),
    ]


def list_formal_live_50_suite() -> list[BenchmarkCaseSpec]:
    """Return the compact live-provider benchmark used for quick formal reports."""
    return _compose_suites(FORMAL_LIVE_50_SUITE_NAMES)


def list_formal_complete_141_suite() -> list[BenchmarkCaseSpec]:
    """Return unique cases from the complete formal protocol.

    This is the de-duplicated benchmark inventory for expensive full evaluations:
    141 unique case ids under the current registry. Use this when the experiment
    should not repeat the same matrix solely because it appears in multiple
    teacher/formal/workload suites.
    """
    return _deduplicate_by_case_id(_compose_suites(FORMAL_COMPLETE_PROTOCOL_SUITE_NAMES))


def list_formal_complete_167_protocol_suite() -> list[BenchmarkCaseSpec]:
    """Return the complete formal protocol as 167 distinct suite entries.

    Some original cases intentionally appear in multiple source suites, because
    they serve different roles: core baseline, formal risk, recovery, or V3
    workload evidence. To make this protocol runnable without artifact
    collisions, each case_id is prefixed with its source suite.
    """
    entries: list[BenchmarkCaseSpec] = []
    for suite_name in FORMAL_COMPLETE_PROTOCOL_SUITE_NAMES:
        for spec in list_suite(suite_name):
            entries.append(_protocol_entry(spec, suite_name))
    return entries


def list_formal_submission_population_suite(
    registry_path: Path | None = None,
) -> list[BenchmarkCaseSpec]:
    """Combine the stable mechanism suite with a frozen real-matrix holdout."""
    return [
        *list_formal_complete_167_protocol_suite(),
        *list_formal_calibration_suite(),
        *list_formal_sequence_suite(),
        *[
            spec.model_copy(update={"case_id": f"formal_external_holdout__{spec.case_id}"}, deep=True)
            for spec in list_formal_external_holdout_suite(registry_path)
        ],
    ]


def list_v2_unique_suite() -> list[BenchmarkCaseSpec]:
    """Return the frozen V2 unique-case benchmark under the V3 runtime.

    This is a compatibility suite for comparing the latest V3 implementation on
    the exact V2 dataset definition. It is not part of the V3 formal protocol.
    """
    return _deduplicate_by_case_id(_compose_suites(V2_COMPATIBILITY_SUITE_NAMES))


def _compose_suites(suite_names: tuple[str, ...]) -> list[BenchmarkCaseSpec]:
    """Return cases from multiple suite names, preserving suite order."""
    cases: list[BenchmarkCaseSpec] = []
    for suite_name in suite_names:
        cases.extend(list_suite(suite_name))
    return cases


def _deduplicate_by_case_id(cases: list[BenchmarkCaseSpec]) -> list[BenchmarkCaseSpec]:
    """Keep the first occurrence of each case_id for unique-case evaluation."""
    seen: set[str] = set()
    unique: list[BenchmarkCaseSpec] = []
    for spec in cases:
        if spec.case_id in seen:
            continue
        seen.add(spec.case_id)
        unique.append(spec)
    return unique


def _protocol_entry(spec: BenchmarkCaseSpec, source_suite: str) -> BenchmarkCaseSpec:
    """Create a runnable protocol entry while preserving original matrix parameters."""
    return spec.model_copy(update={"case_id": f"{source_suite}__{spec.case_id}"}, deep=True)


def _with_metadata(params: dict[str, Any], **metadata: Any) -> dict[str, Any]:
    """Attach explicit problem metadata to generated benchmark case parameters."""
    filtered_metadata = {key: value for key, value in metadata.items() if value is not None}
    return {**params, "metadata": filtered_metadata}


def _singular_metadata() -> dict[str, Any]:
    """Return metadata for the controlled singular CG/GMRES-only risk case."""
    return _with_metadata(
        {},
        family="singular_bad_case",
        domain="numerical_linear_algebra",
        matrix_origin="failure_fixture",
        trust_level="high",
        is_spd=False,
        is_symmetric=False,
        has_nullspace=True,
        allow_direct=False,
        prefer_iterative=True,
        notes="Meeting-note case: evaluate CG/GMRES behavior on singular systems without direct fallback.",
    )


def list_suite(suite: str) -> list[BenchmarkCaseSpec]:
    if suite == "paper320_workload_contracts":
        from agentic_solver.benchmark.paper320 import list_paper320_workload_contract_suite

        return list_paper320_workload_contract_suite()
    if suite == "small":
        return list_small_suite()
    if suite == "medium":
        return list_medium_suite()
    if suite == "train":
        return list_train_suite()
    if suite == "validation":
        return list_validation_suite()
    if suite == "test":
        return list_test_suite()
    if suite == "hard":
        return list_hard_suite()
    if suite == "matrix_market_fixtures":
        return list_matrix_market_fixture_suite()
    if suite == "registered_matrix_fixtures":
        return list_registered_matrix_fixture_suite()
    if suite in SUPPORTED_REGISTRY_SPLIT_SUITE_NAMES:
        return list_registry_split_suite(suite)
    if suite == "generalization":
        return list_generalization_suite()
    if suite == "autopreconditioner_v1":
        return list_autopreconditioner_v1_suite()
    if suite == "workshop_train":
        return list_workshop_train_suite()
    if suite == "workshop_validation":
        return list_workshop_validation_suite()
    if suite == "workshop_test":
        return list_workshop_test_suite()
    if suite == "workshop_generalization":
        return list_workshop_generalization_suite()
    if suite == "workshop_v1":
        return list_workshop_v1_suite()
    if suite == "workshop_extended_train":
        return list_workshop_extended_train_suite()
    if suite == "workshop_extended_validation":
        return list_workshop_extended_validation_suite()
    if suite == "workshop_extended_test":
        return list_workshop_extended_test_suite()
    if suite == "workshop_extended_generalization":
        return list_workshop_extended_generalization_suite()
    if suite == "workshop_extended_v1":
        return list_workshop_extended_v1_suite()
    if suite == "workshop_recovery_train":
        return list_workshop_recovery_train_suite()
    if suite == "workshop_recovery_validation":
        return list_workshop_recovery_validation_suite()
    if suite == "workshop_recovery_test":
        return list_workshop_recovery_test_suite()
    if suite == "workshop_recovery_generalization":
        return list_workshop_recovery_generalization_suite()
    if suite == "workshop_recovery_v1":
        return list_workshop_recovery_v1_suite()
    if suite == "smoke":
        return list_smoke_suite()
    if suite == "challenge":
        return list_challenge_suite()
    if suite == "publication":
        return list_publication_suite()
    if suite == "risk":
        return list_risk_suite()
    if suite == "multi_rhs":
        return list_multi_rhs_suite()
    if suite == "multi_rhs_seed_variants":
        return list_multi_rhs_seed_variant_suite()
    if suite == "multi_rhs_parameter_variants":
        return list_multi_rhs_parameter_variant_suite()
    if suite == "multi_rhs_parameter_variants_long":
        return list_multi_rhs_parameter_variant_long_suite()
    if suite == "multi_rhs_time_stepping_drift":
        return list_multi_rhs_time_stepping_drift_suite()
    if suite == "multi_rhs_pde_heat_time_stepping":
        return list_multi_rhs_pde_heat_time_stepping_suite()
    if suite == "multi_rhs_regime_switch":
        return list_multi_rhs_regime_switch_suite()
    if suite == "multi_rhs_parameter_variants_large":
        return list_multi_rhs_parameter_variant_large_suite()
    if suite == "multi_rhs_fixture_proxies":
        return list_multi_rhs_fixture_proxy_suite()
    if suite == "multi_rhs_fixture_proxies_large":
        return list_multi_rhs_fixture_proxy_large_suite()
    if suite == "v3_repair_success":
        return list_v3_repair_success_suite()
    if suite == "v3_natural_language_constraints":
        return list_v3_natural_language_constraints_suite()
    if suite == "v3_simulation_like":
        return list_v3_simulation_like_suite()
    if suite == "v3_extension":
        return list_v3_extension_suite()
    if suite == "formal_live_50":
        return list_formal_live_50_suite()
    if suite == "formal_complete_141":
        return list_formal_complete_141_suite()
    if suite == "formal_complete_167_protocol":
        return list_formal_complete_167_protocol_suite()
    if suite == "formal_calibration":
        return list_formal_calibration_suite()
    if suite == "formal_sequence":
        return list_formal_sequence_suite()
    if suite == "external_lifecycle_stress_q":
        return list_external_lifecycle_stress_q_suite()
    if suite == "formal_mathematical_screening":
        return list_formal_mathematical_screening_suite()
    if suite == "formal_external_holdout":
        return list_formal_external_holdout_suite()
    if suite == "formal_submission_population":
        return list_formal_submission_population_suite()
    if suite == "v2_unique":
        return list_v2_unique_suite()
    raise ValueError(f"Unknown benchmark suite: {suite}")


def materialize_case(spec: BenchmarkCaseSpec) -> MatrixCase:
    if spec.generator == "advisor_scaledspd":
        return _apply_declared_rhs(
            _apply_metadata_overlay(
                generate_advisor_scaled_spd(
                    spec.case_id,
                    n=int(spec.params["n"]),
                    decades=float(spec.params["decades"]),
                ),
                spec.params.get("metadata"),
            ),
            spec.params,
        )
    if spec.generator == "advisor_saddlepoint2d":
        return _apply_declared_rhs(
            _apply_metadata_overlay(
                generate_advisor_saddle_point(
                    spec.case_id, n=int(spec.params["n"])
                ),
                spec.params.get("metadata"),
            ),
            spec.params,
        )
    if spec.generator == "advisor_shiftedlap2d":
        return _apply_declared_rhs(
            _apply_metadata_overlay(
                generate_advisor_shifted_laplacian(
                    spec.case_id,
                    n=int(spec.params["n"]),
                    shift=float(spec.params["shift"]),
                ),
                spec.params.get("metadata"),
            ),
            spec.params,
        )
    if spec.generator == "advisor_advdiff2d":
        return _apply_declared_rhs(
            _apply_metadata_overlay(
                generate_advisor_advdiff2d(
                    spec.case_id,
                    n=int(spec.params["n"]),
                    peclet=float(spec.params["peclet"]),
                ),
                spec.params.get("metadata"),
            ),
            spec.params,
        )
    if spec.generator == "poisson_2d":
        return _apply_metadata_overlay(
            generate_poisson_2d(spec.case_id, n=int(spec.params.get("n", 10))),
            spec.params.get("metadata"),
        )
    if spec.generator == "poisson_3d":
        return _apply_metadata_overlay(
            generate_poisson_3d(spec.case_id, n=int(spec.params.get("n", 16))),
            spec.params.get("metadata"),
        )
    if spec.generator == "anisotropic_poisson_3d":
        return _apply_metadata_overlay(
            generate_anisotropic_poisson_3d(
                spec.case_id,
                n=int(spec.params.get("n", 16)),
                anisotropy=float(spec.params.get("anisotropy", 100.0)),
            ),
            spec.params.get("metadata"),
        )
    if spec.generator == "implicit_heat_3d":
        return _apply_metadata_overlay(
            generate_implicit_heat_3d(
                spec.case_id,
                n=int(spec.params.get("n", 16)),
                dt=float(spec.params.get("dt", 0.1)),
                diffusivity=float(spec.params.get("diffusivity", 1.0)),
            ),
            spec.params.get("metadata"),
        )
    if spec.generator == "diagonal_dominant":
        return _apply_metadata_overlay(
            generate_diagonal_dominant(
                spec.case_id,
                n=int(spec.params.get("n", 20)),
                density=float(spec.params.get("density", 0.05)),
                seed=int(spec.params.get("seed", 0)),
            ),
            spec.params.get("metadata"),
        )
    if spec.generator == "convection_diffusion_2d":
        return _apply_metadata_overlay(
            generate_convection_diffusion_2d(
                spec.case_id,
                n=int(spec.params.get("n", 8)),
                convection_strength=float(spec.params.get("convection_strength", 3.0)),
            ),
            spec.params.get("metadata"),
        )
    if spec.generator == "implicit_heat_2d":
        return _apply_metadata_overlay(
            generate_implicit_heat_2d(
                spec.case_id,
                n=int(spec.params.get("n", 10)),
                dt=float(spec.params.get("dt", 0.1)),
                diffusivity=float(spec.params.get("diffusivity", 1.0)),
            ),
            spec.params.get("metadata"),
        )
    if spec.generator == "zero_diagonal_nonsingular":
        return _apply_metadata_overlay(
            generate_zero_diagonal_nonsingular(spec.case_id, n=int(spec.params.get("n", 12))),
            spec.params.get("metadata"),
        )
    if spec.generator == "ill_conditioned_spd":
        return _apply_metadata_overlay(
            generate_ill_conditioned_spd(
                spec.case_id,
                n=int(spec.params.get("n", 30)),
                condition_scale=float(spec.params.get("condition_scale", 1e6)),
            ),
            spec.params.get("metadata"),
        )
    if spec.generator == "shifted_graph_laplacian":
        return _apply_metadata_overlay(
            generate_shifted_graph_laplacian(
                spec.case_id,
                n=int(spec.params.get("n", 12)),
                shift=float(spec.params.get("shift", 1e-2)),
                components=int(spec.params.get("components", 1)),
            ),
            spec.params.get("metadata"),
        )
    if spec.generator == "symmetric_indefinite":
        return _apply_metadata_overlay(
            generate_symmetric_indefinite(spec.case_id, n=int(spec.params.get("n", 20))),
            spec.params.get("metadata"),
        )
    if spec.generator == "block_saddle_point":
        return _apply_metadata_overlay(
            generate_block_saddle_point(
                spec.case_id,
                n_velocity=int(spec.params.get("n_velocity", 10)),
                n_pressure=int(spec.params.get("n_pressure", 4)),
                seed=int(spec.params.get("seed", 0)),
            ),
            spec.params.get("metadata"),
        )
    if spec.generator == "badly_scaled_spd":
        return _apply_metadata_overlay(
            generate_badly_scaled_spd(
                spec.case_id,
                n=int(spec.params.get("n", 20)),
                condition_scale=float(spec.params.get("condition_scale", 1e8)),
            ),
            spec.params.get("metadata"),
        )
    if spec.generator == "matrix_market":
        matrix_path = _resolve_project_path(str(spec.params["matrix_path"]))
        expected_sha256 = spec.params.get("file_sha256")
        if expected_sha256 is not None:
            observed_sha256 = compute_sha256(matrix_path)
            if observed_sha256 != expected_sha256:
                raise ValueError(
                    f"matrix file SHA-256 mismatch: {matrix_path}: "
                    f"expected={expected_sha256}, observed={observed_sha256}"
                )
        rhs_param = spec.params.get("rhs_path")
        rhs_path = _resolve_project_path(str(rhs_param)) if rhs_param else None
        metadata_payload = dict(spec.params.get("metadata", {}))
        metadata_payload.setdefault("source", str(matrix_path))
        metadata_payload.setdefault("family", "matrix_market")
        loader = load_suitesparse_mat if matrix_path.suffix == ".mat" else load_matrix_market
        return _apply_declared_rhs(
            _apply_operator_variant(
                _apply_metadata_overlay(
                    loader(
                        spec.case_id,
                        matrix_path=matrix_path,
                        rhs_path=rhs_path,
                        metadata=ProblemMetadata(**metadata_payload),
                    ),
                    spec.params.get("metadata"),
                ),
                spec.params,
            ),
            spec.params,
        )
    if spec.generator == "mfem_assembly":
        from agentic_solver.benchmark.advisor_inputs import load_prepared_mfem_case

        return _apply_declared_rhs(
            _apply_operator_variant(
                _apply_metadata_overlay(
                    load_prepared_mfem_case(
                        case_id=spec.case_id,
                        family=str(spec.params["family"]),
                        cells=int(spec.params["cells"]),
                        coefficients=dict(spec.params.get("coefficients") or {}),
                        expected_file_sha256s=(
                            dict(spec.params["expected_file_sha256s"])
                            if spec.params.get("expected_file_sha256s")
                            else None
                        ),
                    ),
                    spec.params.get("metadata"),
                ),
                spec.params,
            ),
            spec.params,
        )
    if spec.generator == "sparse_npz":
        from agentic_solver.matrix_cases.loaders import load_sparse_npz

        matrix_path = _resolve_project_path(str(spec.params["matrix_path"]))
        rhs_param = spec.params.get("rhs_path")
        rhs_path = _resolve_project_path(str(rhs_param)) if rhs_param else None
        metadata_payload = dict(spec.params.get("metadata", {}))
        metadata_payload.setdefault("source", str(matrix_path))
        metadata_payload.setdefault("family", "sparse_npz")
        return load_sparse_npz(
            spec.case_id,
            matrix_path=matrix_path,
            rhs_path=rhs_path,
            metadata=ProblemMetadata(**metadata_payload),
        )
    if spec.generator == "inconsistent_zero_row":
        return _apply_metadata_overlay(
            generate_inconsistent_zero_row(
                spec.case_id,
                n=int(spec.params.get("n", 31)),
            ),
            spec.params.get("metadata"),
        )
    if spec.generator in {
        "compatible_singular_laplacian",
        "compatible_singular_zero_rhs",
    }:
        return _apply_metadata_overlay(
            generate_compatible_singular_laplacian(
                spec.case_id,
                n=int(spec.params.get("n", 40)),
                components=int(spec.params.get("components", 1)),
                zero_rhs=spec.generator == "compatible_singular_zero_rhs",
            ),
            spec.params.get("metadata"),
        )
    if spec.generator == "bad":
        return _apply_metadata_overlay(generate_bad_case(spec.case_id), spec.params.get("metadata"))
    raise ValueError(f"Unknown benchmark generator: {spec.generator}")


def _apply_metadata_overlay(case: MatrixCase, metadata: Any) -> MatrixCase:
    """Merge benchmark-specified metadata onto generated case metadata."""
    if not metadata:
        return case
    payload = case.metadata.model_dump(exclude_none=True)
    payload.update(dict(metadata))
    case.metadata = ProblemMetadata(**payload)
    return case


def _apply_declared_rhs(case: MatrixCase, params: dict[str, Any]) -> MatrixCase:
    """Apply the advisor population's explicit seeded-Gaussian RHS contract."""

    protocol = params.get("rhs_protocol")
    if protocol != "seeded_gaussian":
        return case
    from agentic_solver.matrix_cases.rhs import case_with_rhs_seed

    return case_with_rhs_seed(
        case,
        int(params["rhs_seed"]),
        suffix=f"advisor_rhs_seed{int(params['rhs_seed'])}",
    )


def _apply_operator_variant(case: MatrixCase, params: dict[str, Any]) -> MatrixCase:
    """Apply a declared, scale-relative diagonal shift to a source operator.

    The advisor population contains single-matrix workloads.  Its secondary Q
    experiment therefore derives a same-dimension sequence from an unchanged,
    checksum-verified source matrix.  The shift is relative to the largest
    absolute diagonal entry (falling back to the largest matrix entry), so the
    declaration is meaningful across differently scaled source matrices.

    This transform is deliberately opt-in and is not used by any of the 35
    single-matrix evaluation workloads.
    """

    import numpy as np

    relative = params.get("operator_diagonal_shift_relative")
    if relative is None:
        return case
    relative = float(relative)
    if not np.isfinite(relative) or relative < 0.0:
        raise ValueError("operator_diagonal_shift_relative must be finite and nonnegative")

    from agentic_solver.dependencies import require_scipy

    require_scipy()
    import scipy.sparse as sp

    matrix = sp.csr_matrix(case.A, dtype=np.float64)
    diagonal = np.asarray(matrix.diagonal(), dtype=np.float64)
    scale = float(np.max(np.abs(diagonal))) if diagonal.size else 0.0
    if scale == 0.0 and matrix.nnz:
        scale = float(np.max(np.abs(matrix.data)))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("cannot scale an operator variant from an all-zero matrix")
    shifted = matrix + (relative * scale) * sp.identity(
        matrix.shape[0], format="csr", dtype=np.float64
    )
    shifted.sum_duplicates()
    shifted.sort_indices()
    return MatrixCase(
        case_id=case.case_id,
        A=shifted,
        b=np.asarray(case.b, dtype=np.float64).copy(),
        metadata=case.metadata,
    )


def _resolve_project_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return get_project_paths().root / candidate


def _registry_entry_to_case_spec(entry: MatrixRegistryEntry) -> BenchmarkCaseSpec:
    metadata = entry.to_problem_metadata().model_dump(exclude_none=True)
    return BenchmarkCaseSpec(
        case_id=entry.case_id,
        generator="matrix_market",
        params={
            "matrix_path": entry.matrix_path,
            **({"rhs_path": entry.rhs_path} if entry.rhs_path else {}),
            "rhs_protocol": entry.rhs_protocol or ("provided_file" if entry.rhs_path else "synthetic_ones"),
            "source_kind": (
                "suite_sparse"
                if entry.source_name == "SuiteSparse Matrix Collection"
                else "matrix_market"
            ),
            "source_uri": entry.source_url,
            **({"license_id": entry.license_id} if entry.license_id else {}),
            "metadata": metadata,
        },
    )
