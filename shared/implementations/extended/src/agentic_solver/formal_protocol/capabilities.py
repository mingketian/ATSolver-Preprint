"""Identity-free action and lifecycle capabilities exposed to the formal proposer."""

from __future__ import annotations

import math
from dataclasses import dataclass

from agentic_solver.formal_protocol.schemas import WorkloadContract
from agentic_solver.formal_protocol.native_actions import NATIVE_EXECUTION_PLATFORM
from agentic_solver.schemas import MatrixProfile, ProblemMetadata
from agentic_solver.workflows.grammar import ALLOWED_COMBINATIONS
from agentic_linear_solver.hypre_native_session_backend import _configuration_contract
from agentic_linear_solver.superlu_serial_session_backend import (
    _session_configuration_contract,
)


@dataclass(frozen=True)
class EffectivePublicConstraints:
    """The identity-free intersection of contract and user hard constraints."""

    allow_direct: bool
    available_backends: tuple[str, ...]
    hard_constraint_reasons: tuple[str, ...]


def effective_public_constraints(
    contract: WorkloadContract,
    metadata: ProblemMetadata | list[ProblemMetadata] | None = None,
) -> EffectivePublicConstraints:
    """Resolve hard constraints once before both proposal and execution checks."""

    metadata_rows = _metadata_rows(metadata)
    allow_direct = contract.allow_direct and not any(
        row.allow_direct is False for row in metadata_rows
    )
    backends = tuple(
        backend
        for backend in contract.available_backends
        if all(
            not row.available_backends
            or _backend_allowed_by_metadata(backend, row.available_backends)
            for row in metadata_rows
        )
    )
    reasons: list[str] = []
    if contract.available_backends and not backends:
        reasons.append("metadata_disallows_all_contract_backends")
    installed = set(contract.capability_record.available_components)
    if contract.execution_platform == NATIVE_EXECUTION_PLATFORM:
        required = {
            backend
            for backend in backends
            if backend in {"hypre_native_session", "superlu_serial_session"}
        }
        if installed:
            missing = sorted(required - installed)
            reasons.extend(f"native_component_not_available:{name}" for name in missing)
    elif installed and "scipy" not in installed:
        reasons.append("scipy_component_not_available")
    return EffectivePublicConstraints(
        allow_direct=allow_direct,
        available_backends=backends,
        hard_constraint_reasons=tuple(sorted(set(reasons))),
    )


def public_action_capabilities(
    contract: WorkloadContract,
    profiles: MatrixProfile | list[MatrixProfile] | None = None,
    metadata: ProblemMetadata | list[ProblemMetadata] | None = None,
) -> dict:
    """Return the exact public action grammar after deterministic hard screening.

    Static registry and user-contract filtering are always applied. When matrix
    profiles are available, pairs that the deterministic policy gate would
    certainly reject for any workload member are removed before the LLM spends
    a proposal slot. Warnings and performance preferences remain for the LLM.
    """
    profile_rows = [] if profiles is None else profiles if isinstance(profiles, list) else [profiles]
    if contract.execution_platform == NATIVE_EXECUTION_PLATFORM:
        return _native_public_action_capabilities(
            contract=contract,
            profile_rows=profile_rows,
            metadata=metadata,
        )
    blockers = _workload_blockers(profile_rows)
    effective = effective_public_constraints(contract, metadata)
    installed = set(contract.capability_record.available_components)
    pairs = []
    filtered_pair_reasons: dict[str, list[str]] = {}
    for solver, preconditioner in sorted(ALLOWED_COMBINATIONS):
        reasons: list[str] = []
        if solver not in contract.admissible_solvers:
            continue
        if preconditioner not in contract.admissible_preconditioners:
            continue
        if solver == "direct" and not effective.allow_direct:
            reasons.append(
                "metadata_disallows_direct_solver"
                if contract.allow_direct
                else "contract_disallows_direct_solver"
            )
        backend = "scipy_pyamg" if preconditioner == "pyamg_sa" else "scipy"
        if not _backend_allowed_by_contract(backend, effective.available_backends):
            reasons.append(f"backend_not_effectively_available:{backend}")
        if installed and "scipy" not in installed:
            reasons.append("scipy_component_not_available")
        if preconditioner == "pyamg_sa" and installed and "pyamg" not in installed:
            reasons.append("pyamg_component_not_available")
        reasons.extend(blockers)
        reasons.extend(
            _pair_hard_rejections(
                solver=solver,
                preconditioner=preconditioner,
                profiles=profile_rows,
            )
        )
        if reasons:
            filtered_pair_reasons[f"{solver}|{preconditioner}"] = sorted(set(reasons))
            continue
        pairs.append([solver, preconditioner])
    effective_pair_backends = sorted(
        {
            "scipy_pyamg" if pair[1] == "pyamg_sa" else "scipy"
            for pair in pairs
        }
    )
    pre_execution_blockers = set(blockers) | set(effective.hard_constraint_reasons)
    if not pairs:
        pre_execution_blockers.add("no_effective_legal_solver_preconditioner_pair")
    return {
        "execution_platform": "scipy_legacy_v1",
        "solver_preconditioner_pairs": pairs,
        "effective_available_solvers": sorted({pair[0] for pair in pairs}),
        "effective_available_preconditioners": sorted({pair[1] for pair in pairs}),
        "effective_available_backends": effective_pair_backends,
        "effective_allow_direct": effective.allow_direct,
        "pre_execution_blockers": sorted(pre_execution_blockers),
        "filtered_pair_reasons": filtered_pair_reasons,
        "restart": {"type": "integer", "minimum": 1, "maximum": 200},
        "maxiter": {"type": "integer", "minimum": 1, "maximum": 10000},
        "scaling": {"enum": ["none", "row", "column", "row_column"]},
        "preconditioner_options": {
            "ilu": {
                "semantics": (
                    "SuperLU ILUT: lower drop_tol and larger fill_factor usually spend more setup/RAM "
                    "for a potentially stronger preconditioner; permc_spec controls reordering."
                ),
                "drop_tol": {"minimum": 1e-12, "maximum": 1.0},
                "fill_factor": {"minimum": 1.0, "maximum": 50.0},
                "drop_rule": {
                    "format": "comma-separated nonempty subset",
                    "terms": ["basic", "prows", "column", "area", "secondary", "dynamic", "interp"],
                    "example": "basic,area",
                },
                "permc_spec": ["NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD"],
                "diag_pivot_thresh": {"minimum": 0.0, "maximum": 1.0},
                "relax": {"minimum": 1, "maximum": 100},
                "panel_size": {"minimum": 1, "maximum": 1000},
            },
            "ilu_k": {
                "semantics": (
                    "Level-of-fill ILU(k): larger k retains more symbolic fill and can improve convergence "
                    "at higher setup/RAM cost; this backend currently requires natural ordering."
                ),
                "level_of_fill": {"type": "integer", "minimum": 0, "maximum": 8},
                "permc_spec": {"const": "NATURAL"},
            },
            "pyamg_sa": {
                "semantics": (
                    "Smoothed-aggregation AMG: cycle, hierarchy depth/coarse size, strength, aggregation, "
                    "interpolation smoothing, and relaxation affect setup, solve work, and memory."
                ),
                "amg_cycle": ["V", "W", "F", "AMLI"],
                "amg_max_levels": {"type": "integer", "minimum": 1, "maximum": 100},
                "amg_max_coarse": {"type": "integer", "minimum": 1, "maximum": 10000},
                "amg_strength": ["symmetric", "classical", "evolution"],
                "amg_aggregate": ["standard", "naive"],
                "amg_smooth": ["jacobi", "energy"],
                "amg_smoother": ["jacobi", "gauss_seidel", "block_gauss_seidel"],
            },
        },
        "lifecycle": {
            "initial_guess": (
                ["zero", "previous_verified_solution"] if contract.regime == "Q" else ["zero"]
            ),
            "setup_operation": (
                ["build", "rebuild", "reuse_same_matrix"]
                if contract.regime == "M"
                else ["build", "rebuild"]
            ),
            "same_matrix_setup_reuse_supported": contract.regime == "M"
            or (contract.regime == "Q" and contract.rhs_count > 1),
            "within_system_zero_start_rhs_setup_reuse_is_automatic": contract.regime == "Q"
            and contract.rhs_count > 1,
            "cross_matrix_setup_reuse_supported": False,
            "krylov_recycling_supported": False,
        },
    }


def _native_public_action_capabilities(
    *,
    contract: WorkloadContract,
    profile_rows: list[MatrixProfile],
    metadata: ProblemMetadata | list[ProblemMetadata] | None,
) -> dict:
    """Project the teacher driver's exact native configuration contracts."""

    blockers = _workload_blockers(profile_rows)
    effective = effective_public_constraints(contract, metadata)
    trusted_spd = bool(profile_rows) and all(
        profile.spd_confidence == "high"
        and profile.symmetry_error is not None
        and math.isfinite(float(profile.symmetry_error))
        and float(profile.symmetry_error) <= 1e-10
        for profile in profile_rows
    )
    allowed_backends = set(effective.available_backends)
    pairs: list[list[str]] = []
    filtered: dict[str, list[str]] = {}
    iterative_methods = ["gmres", "fgmres", "bicgstab"]
    if trusted_spd:
        iterative_methods.insert(0, "pcg")
    preconditioners = ["none", "amg", "ilu"] + (["fsai"] if trusted_spd else [])
    if "hypre_native_session" in allowed_backends:
        for solver in iterative_methods:
            for preconditioner in preconditioners:
                reasons: list[str] = []
                if solver not in contract.admissible_solvers:
                    reasons.append("solver_not_admissible")
                if preconditioner not in contract.admissible_preconditioners:
                    reasons.append("preconditioner_not_admissible")
                if solver == "pcg" and preconditioner == "ilu":
                    reasons.append("pcg_disallows_nonsymmetric_ilu")
                if blockers:
                    reasons.extend(blockers)
                key = f"{solver}|{preconditioner}"
                if reasons:
                    filtered[key] = sorted(set(reasons))
                else:
                    pairs.append([solver, preconditioner])
    if "superlu_serial_session" in allowed_backends:
        reasons = []
        if not effective.allow_direct:
            reasons.append("direct_disallowed")
        if "direct" not in contract.admissible_solvers:
            reasons.append("solver_not_admissible")
        if "none" not in contract.admissible_preconditioners:
            reasons.append("preconditioner_not_admissible")
        if blockers:
            reasons.extend(blockers)
        if reasons:
            filtered["direct|none"] = sorted(set(reasons))
        else:
            pairs.append(["direct", "none"])
    pre_execution_blockers = set(blockers) | set(effective.hard_constraint_reasons)
    if not pairs:
        pre_execution_blockers.add("no_effective_legal_solver_preconditioner_pair")
    return {
        "execution_platform": NATIVE_EXECUTION_PLATFORM,
        "solver_preconditioner_pairs": pairs,
        "effective_available_solvers": sorted({pair[0] for pair in pairs}),
        "effective_available_preconditioners": sorted({pair[1] for pair in pairs}),
        "effective_available_backends": sorted(allowed_backends),
        "effective_allow_direct": effective.allow_direct,
        "pre_execution_blockers": sorted(pre_execution_blockers),
        "filtered_pair_reasons": filtered,
        "trusted_spd_for_action_gate": trusted_spd,
        "native_backends": {
            "hypre_native_session": {
                "configuration_contract": _configuration_contract(trusted_spd=trusted_spd),
                "lifecycle_contract": {
                    "native_rhs_block_size": {"minimum": 1, "maximum": 1},
                    "rhs_apply_mode": "repeated_scalar_apply",
                },
            },
            "superlu_serial_session": {
                "configuration_contract": _session_configuration_contract(),
                "lifecycle_contract": {
                    "native_rhs_block_size": {
                        "minimum": 1,
                        "maximum": contract.rhs_count,
                    },
                    "rhs_apply_mode": "native_dense_block",
                },
            },
        },
        "lifecycle": {
            "initial_guess": (
                ["zero", "previous_verified_else_zero"]
                if contract.regime == "M"
                else ["zero", "previous_verified_solution"]
                if contract.regime == "Q"
                else ["zero"]
            ),
            "direct_initial_guess": ["not_applicable"],
            "setup_operation": (
                ["build", "reuse_previous_matrix"]
                if contract.regime == "Q"
                and "hypre_native_session" in contract.available_backends
                else ["build"]
            ),
            "krylov_recycle_dimension": {
                "minimum": 0,
                "maximum": 200,
                "semantics": "maximum_requested_use_minimum_of_requested_and_available",
            },
            "rhs_per_setup": {"minimum": 1, "maximum": contract.rhs_count},
            "native_rhs_block_size": {"minimum": 1, "maximum": contract.rhs_count},
            "same_matrix_setup_reuse_supported": contract.regime == "M",
            "same_action_setup_reuse_only": contract.regime != "Q",
            "verified_rhs_warm_start_supported": contract.regime == "M",
            "verified_cross_position_warm_start_supported": contract.regime == "Q",
            "cross_matrix_setup_reuse_supported": contract.regime == "Q"
            and "hypre_native_session" in contract.available_backends,
            "cross_matrix_setup_reuse_solver_families": ["gmres", "fgmres"],
            "cross_matrix_setup_reuse_requires_material_preconditioner": True,
            "krylov_recycling_supported": contract.regime == "Q"
            and "hypre_native_session" in contract.available_backends,
            "krylov_recycling_source": "previous_verifier_accepted_arnoldi_basis",
        },
    }


def _metadata_rows(
    metadata: ProblemMetadata | list[ProblemMetadata] | None,
) -> list[ProblemMetadata]:
    if metadata is None:
        return []
    return metadata if isinstance(metadata, list) else [metadata]


def _backend_allowed_by_contract(backend: str, available_backends: tuple[str, ...]) -> bool:
    available = set(available_backends)
    return backend in available or (backend == "scipy_pyamg" and "scipy" in available)


def _backend_allowed_by_metadata(backend: str, available_backends: list[str]) -> bool:
    aliases = {backend}
    if backend in {"scipy", "scipy_pyamg"}:
        aliases.update({"scipy", "scipy_pyamg"})
    return bool(aliases & set(available_backends))


def _workload_blockers(profiles: list[MatrixProfile]) -> list[str]:
    blockers = set()
    for profile in profiles:
        if profile.structural_rhs_compatibility_status == "inconsistent":
            blockers.add("structural_rhs_inconsistent")
        elif profile.rhs_compatibility_status == "inconsistent":
            blockers.add("linear_system_inconsistent_no_exact_solution")
    return sorted(blockers)


def _pair_hard_rejections(
    *, solver: str, preconditioner: str, profiles: list[MatrixProfile]
) -> list[str]:
    reasons = set()
    for profile in profiles:
        symmetry_known = profile.symmetry_error is not None and math.isfinite(float(profile.symmetry_error))
        symmetric = symmetry_known and float(profile.symmetry_error) <= 1e-8
        if solver == "cg":
            if profile.spd_confidence != "high":
                reasons.add("cg_requires_high_spd_confidence")
            if not symmetric:
                reasons.add("cg_requires_measured_symmetry")
        if solver == "minres" and not symmetric:
            reasons.add("minres_requires_measured_symmetry")
        if preconditioner == "jacobi" and int(profile.zero_diagonal_count or 0) > 0:
            reasons.add("jacobi_invalid_with_zero_diagonal")
        if preconditioner == "pyamg_sa" and profile.spd_confidence == "low":
            reasons.add("pyamg_sa_blocked_by_low_spd_evidence")
    return sorted(reasons)
