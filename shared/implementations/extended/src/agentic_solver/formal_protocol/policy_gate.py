"""Shared formal action materialization and deterministic legality gate."""

from __future__ import annotations

from agentic_solver.formal_protocol.schemas import FormalActionProposal, WorkloadContract
from agentic_solver.formal_protocol.native_actions import (
    NATIVE_EXECUTION_PLATFORM,
    NativeSolverConfigurationAction,
    native_preconditioner_name,
    native_solver_name,
    normalize_native_configuration_for_trust,
)
from agentic_solver.schemas import WorkflowSpec
from agentic_solver.solver_policy import action_to_workflow_spec, validate_dynamic_action_bounds
from agentic_solver.workflows.constraints import workflow_hard_constraint_violations
from agentic_solver.workflows.grammar import validate_workflow_spec
from agentic_solver.workflows.policy_validation import validate_policy_workflow


def materialize_and_validate_action(
    proposal: FormalActionProposal,
    action_hash: str,
    contract: WorkloadContract,
    profile,
    metadata,
):
    if proposal.action is None:
        return "missing_action", None
    if isinstance(proposal.action, NativeSolverConfigurationAction):
        return _materialize_and_validate_native_action(
            proposal=proposal,
            action_hash=action_hash,
            contract=contract,
            profiles=profile if isinstance(profile, list) else [profile],
            metadata_rows=metadata if isinstance(metadata, list) else [metadata],
        )
    if contract.execution_platform == NATIVE_EXECUTION_PLATFORM:
        return "native_contract_rejects_legacy_action", None
    if proposal.action.solver not in contract.admissible_solvers:
        return "solver_not_admissible", None
    if proposal.action.preconditioner not in contract.admissible_preconditioners:
        return "preconditioner_not_admissible", None
    if proposal.action.backend not in contract.available_backends and not (
        proposal.action.backend == "scipy_pyamg" and "scipy" in contract.available_backends
    ):
        return "backend_not_available", None
    if proposal.action.solver == "direct" and not contract.allow_direct:
        return "direct_disallowed", None
    capabilities = contract.capability_record
    if capabilities.matrix_representation != "assembled_sparse":
        return "matrix_representation_not_supported_by_local_registry", None
    if capabilities.precision not in {"float32", "float64"}:
        return "precision_not_supported_by_local_registry", None
    installed = set(capabilities.available_components)
    if installed:
        if "scipy" not in installed:
            return "scipy_component_not_available", None
        if proposal.action.preconditioner == "pyamg_sa" and "pyamg" not in installed:
            return "pyamg_component_not_available", None
    try:
        workflow = action_to_workflow_spec(
            proposal.action,
            workflow_id=f"formal_{action_hash[:16]}",
            target_tolerance=contract.target_tolerance,
        )
        validate_dynamic_action_bounds(proposal.action, workflow)
        validate_workflow_spec(workflow)
        profiles = profile if isinstance(profile, list) else [profile]
        metadata_rows = metadata if isinstance(metadata, list) else [metadata]
        if len(profiles) != len(metadata_rows):
            return "profile_metadata_alignment", None
        for member_profile, member_metadata in zip(profiles, metadata_rows, strict=True):
            if workflow_hard_constraint_violations(member_metadata, workflow):
                return "metadata_constraint", None
            validation = validate_policy_workflow(
                workflow,
                profile=member_profile,
                metadata=member_metadata,
            )
            if not validation.accepted:
                return "policy_validation", None
    except Exception as exc:
        return f"{type(exc).__name__}:{exc}", None
    return None, workflow


def _materialize_and_validate_native_action(
    *, proposal, action_hash, contract, profiles, metadata_rows
):
    action = proposal.action
    if not isinstance(action, NativeSolverConfigurationAction):
        return "native_action_type_mismatch", None
    if contract.execution_platform != NATIVE_EXECUTION_PLATFORM:
        return "legacy_contract_rejects_native_action", None
    solver = native_solver_name(action)
    preconditioner = native_preconditioner_name(action)
    if solver not in contract.admissible_solvers:
        return "solver_not_admissible", None
    if preconditioner not in contract.admissible_preconditioners:
        return "preconditioner_not_admissible", None
    if action.backend not in contract.available_backends:
        return "backend_not_available", None
    if solver == "direct" and not contract.allow_direct:
        return "direct_disallowed", None
    if len(profiles) != len(metadata_rows):
        return "profile_metadata_alignment", None
    if solver == "direct" and any(row.allow_direct is False for row in metadata_rows):
        return "metadata_constraint", None
    trusted_spd = bool(profiles) and all(
        profile.spd_confidence == "high"
        and profile.symmetry_error is not None
        and float(profile.symmetry_error) <= 1e-10
        for profile in profiles
    )
    try:
        configuration = normalize_native_configuration_for_trust(
            action, trusted_spd=trusted_spd
        )
    except Exception as exc:
        return f"native_configuration_invalid:{type(exc).__name__}:{exc}", None
    assumptions = []
    if solver == "pcg":
        assumptions.extend(["requires_spd", "requires_symmetric"])
    workflow = WorkflowSpec(
        workflow_id=f"formal_native_{action_hash[:16]}",
        backend=action.backend,
        solver=solver,
        preconditioner=preconditioner,
        tolerance=contract.target_tolerance,
        max_iterations=int(configuration.get("solver", {}).get("max_iter", 0))
        if solver != "direct"
        else 0,
        options={"native_configuration": configuration},
        assumptions=assumptions,
        workflow_family=f"{solver}_family",
        preconditioner_family=f"{preconditioner}_family",
        cost_tags=["direct" if solver == "direct" else "iterative", "native"],
    )
    return None, workflow
