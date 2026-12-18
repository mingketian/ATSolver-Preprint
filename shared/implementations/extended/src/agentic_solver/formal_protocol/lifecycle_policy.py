"""Shared deterministic lifecycle and contract-envelope validation."""

from __future__ import annotations

from agentic_solver.formal_protocol.action_identity import (
    action_backend_name,
    action_execution_platform,
    action_preconditioner_name,
    action_solver_name,
)
from agentic_solver.formal_protocol.native_actions import (
    NativeSolverConfigurationAction,
)
from agentic_solver.formal_protocol.schemas import (
    FormalActionProposal,
    WorkloadContract,
)


def validate_lifecycle(
    proposal: FormalActionProposal,
    contract: WorkloadContract,
) -> str | None:
    """Validate workload lifecycle semantics before trusted execution."""

    if proposal.kind != "action" or proposal.action is None or proposal.lifecycle is None:
        return "action_lifecycle_required"
    regime = contract.regime
    native = isinstance(proposal.action, NativeSolverConfigurationAction)
    solver = action_solver_name(proposal.action)
    expected_direct_guess = "not_applicable" if native else "zero"
    if solver == "direct" and proposal.lifecycle.initial_guess != expected_direct_guess:
        return "direct_solver_initial_guess_must_be_not_applicable"
    if native and solver != "direct" and proposal.lifecycle.initial_guess == "not_applicable":
        return "iterative_solver_requires_explicit_initial_guess"
    if native and proposal.lifecycle.setup_operation not in {
        "build",
        "reuse_previous_matrix",
    }:
        return "native_batch_action_requires_setup_build"
    if proposal.lifecycle.krylov_recycle_dimension > 0:
        if not native or regime != "Q":
            return "krylov_recycling_requires_native_q"
        if proposal.lifecycle.setup_operation != "reuse_previous_matrix":
            return "krylov_recycling_requires_cross_matrix_setup_reuse"
        if solver not in {"gmres", "fgmres"}:
            return "krylov_recycling_requires_gmres_or_fgmres"
        if action_preconditioner_name(proposal.action) == "none":
            return "krylov_recycling_requires_material_preconditioner"
    if (
        native
        and proposal.action.backend == "hypre_native_session"
        and proposal.lifecycle.native_rhs_block_size != 1
    ):
        return "hypre_native_rhs_block_size_must_equal_one"
    if proposal.lifecycle.rhs_per_setup > contract.rhs_count:
        return "rhs_per_setup_exceeds_current_workload_unit"
    if proposal.lifecycle.native_rhs_block_size > proposal.lifecycle.rhs_per_setup:
        return "native_rhs_block_exceeds_rhs_per_setup"
    if regime == "S":
        allowed_guess = {"zero", "not_applicable"} if native else {"zero"}
        if (
            proposal.lifecycle.initial_guess not in allowed_guess
            or proposal.lifecycle.setup_operation
            in {"reuse_same_matrix", "reuse_previous_matrix"}
        ):
            return "single_system_lifecycle_mismatch"
    elif regime == "M":
        allowed_guess = (
            {"zero", "previous_verified_else_zero", "not_applicable"}
            if native
            else {"zero"}
        )
        if proposal.lifecycle.initial_guess not in allowed_guess:
            return "multi_rhs_initial_guess_not_supported"
    elif regime == "Q":
        if proposal.lifecycle.setup_operation == "reuse_same_matrix":
            return "q_same_matrix_reuse_must_use_cross_position_contract"
        if proposal.lifecycle.setup_operation == "reuse_previous_matrix":
            if not native:
                return "cross_matrix_setup_reuse_requires_native_backend"
            if proposal.action.backend != "hypre_native_session":
                return "cross_matrix_setup_reuse_requires_hypre"
            if solver not in {"gmres", "fgmres"}:
                return "cross_matrix_setup_reuse_requires_gmres_or_fgmres"
            if action_preconditioner_name(proposal.action) == "none":
                return "cross_matrix_setup_reuse_requires_material_preconditioner"
            if proposal.lifecycle.initial_guess != "previous_verified_solution":
                return "cross_matrix_setup_reuse_requires_previous_verified_solution"
        if proposal.lifecycle.initial_guess == "previous_verified_else_zero":
            return "q_requires_strict_previous_verified_or_zero"
    return None


def fixed_action_contract_violation(
    proposal: FormalActionProposal,
    contract: WorkloadContract,
) -> str | None:
    """Validate a deterministic fixed action against its public contract."""

    if proposal.kind != "action" or proposal.action is None:
        return "fixed_action_must_contain_action"
    action = proposal.action
    if action_execution_platform(action) != contract.execution_platform:
        return "execution_platform_mismatch"
    solver = action_solver_name(action)
    preconditioner = action_preconditioner_name(action)
    backend = action_backend_name(action)
    if solver not in contract.admissible_solvers:
        return "solver_not_admissible"
    if preconditioner not in contract.admissible_preconditioners:
        return "preconditioner_not_admissible"
    if backend not in contract.available_backends:
        return "backend_not_available"
    if solver == "direct" and not contract.allow_direct:
        return "direct_disallowed"
    return validate_lifecycle(proposal, contract)


__all__ = ["fixed_action_contract_violation", "validate_lifecycle"]
