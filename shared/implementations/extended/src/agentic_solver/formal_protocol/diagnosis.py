"""Deterministic diagnosis between trusted execution and LLM policy revision."""

from __future__ import annotations

from typing import Any

from agentic_solver.formal_protocol.schemas import WorkloadContract


def diagnose_public_feedback(
    feedback: dict[str, Any],
    *,
    contract: WorkloadContract,
    policy_violation: str | None = None,
) -> dict[str, Any]:
    """Attach bounded, evidence-derived diagnosis and legal revision axes.

    This function never proposes a solver and never declares success. It only
    classifies trusted observations so the next policy call does not have to
    guess whether the failure arose in policy validation, setup, solve,
    verification, or a frozen resource contract.
    """
    result = dict(feedback)
    failure = str(result.get("failure_label") or "unknown_failure")
    accepted = bool(result.get("accepted", False))
    convergence_pattern = str(result.get("convergence_pattern") or "no_history")

    if failure == "duplicate_action":
        category = "proposal_duplication"
        priority_1 = "submit_a_legal_nonduplicate_action"
        priority_2 = "use_remaining_budget_without_repeating_the_exact_configuration"
        stop_recommended = False
    elif policy_violation is not None or failure == "illegal_action":
        category = "policy_incompatibility"
        priority_1 = "change_fields_rejected_by_policy_gate"
        priority_2 = "follow_declared_action_space_and_contract"
        stop_recommended = False
    elif failure in {"linear_system_inconsistent", "rhs_inconsistent"}:
        category = "mathematical_infeasibility"
        priority_1 = "stop_solver_search"
        priority_2 = "report_inconsistent_linear_system"
        stop_recommended = True
    elif accepted:
        category = "contract_satisfied"
        priority_1, priority_2 = _cost_revision_axes(result, contract)
        stop_recommended = False
    elif failure in {"preconditioner_setup_failure", "dependency_missing"}:
        category = "setup_failure"
        priority_1 = "compare_an_untried_legal_pair_with_an_evidence_supported_setup_correction"
        priority_2 = "choose_the_revision_with_highest_expected_contract_feasibility"
        stop_recommended = False
    elif failure in {
        "stagnation",
        "timeout",
        "action_timeout",
        "numerical_lifecycle_timeout",
    }:
        category = "convergence_or_time_failure"
        if convergence_pattern in {"stagnating", "erratic"}:
            priority_1 = "compare_an_untried_pair_with_evidence_supported_scaling_or_parameter_repair"
            priority_2 = "do_not_repeat_a_failed_pair_only_because_residual_improved"
        else:
            priority_1 = "compare_global_pair_change_with_restart_maxiter_or_scaling_repair"
            priority_2 = "choose_the_revision_with_highest_expected_contract_feasibility"
        stop_recommended = False
    elif failure in {
        "true_residual_rejection",
        "non_finite_solution",
        "non_finite_true_residual",
        "breakdown",
    }:
        category = "numerical_accuracy_failure"
        priority_1 = "compare_an_untried_pair_with_true_residual_supported_local_repair"
        priority_2 = "choose_global_or_local_revision_by_expected_contract_feasibility"
        stop_recommended = False
    elif failure == "assumption_mismatch":
        category = "method_structure_mismatch"
        priority_1 = "choose_solver_compatible_with_certified_structure"
        priority_2 = "do_not_relax_the_verifier_contract"
        stop_recommended = False
    elif failure in {
        "memory_limit_exceeded",
        "peak_rss_contract_exceeded",
        "incremental_numerical_rss_contract_exceeded",
        "workload_retained_rss_contract_exceeded",
        "estimated_numerical_memory_contract_exceeded",
    }:
        category = "memory_pressure"
        priority_1 = "reduce_fill_levels_or_preconditioner_complexity"
        priority_2 = "prefer_lower_memory_legal_action"
        stop_recommended = False
    elif failure.endswith("_measurement_unavailable"):
        category = "resource_observability_failure"
        priority_1 = "stop_solver_search"
        priority_2 = "report_missing_trusted_resource_measurement"
        stop_recommended = True
    elif failure in {
        "native_action_crash",
        "action_worker_exit_nonzero",
        "action_worker_exception",
        "solver_exception",
        "missing_solution",
    }:
        category = "execution_runtime_failure"
        priority_1 = "switch_to_an_untried_legal_solver_preconditioner_pair"
        priority_2 = "avoid_repeating_the_crashing_backend_configuration"
        stop_recommended = False
    elif failure == "action_worker_session_launch_failure":
        # The native session never came up, so nothing about the proposed
        # configuration was tested. Sending the policy back to the solver and
        # preconditioner axes here would have it revise a choice that was never
        # exercised; the other backend is the thing worth trying. Raw exception
        # text and build identities stay out of the payload for the same reason
        # they stay out of the card.
        category = "native_infrastructure_binding_failure"
        priority_1 = "switch_backend"
        priority_2 = "do_not_retry_same_native_backend"
        stop_recommended = False
    elif failure in {"action_worker_startup_timeout", "action_worker_cleanup_timeout"}:
        category = "worker_infrastructure_failure"
        priority_1 = "stop_solver_search"
        priority_2 = "report_worker_lifecycle_failure"
        stop_recommended = True
    elif failure in {"workload_deadline_exceeded"}:
        category = "workload_budget_exhausted"
        priority_1 = "stop_solver_search"
        priority_2 = "report_deadline_exhaustion"
        stop_recommended = True
    elif failure == "coverage_shortfall":
        if result.get("coverage_scope") == "complete_q_sequence":
            category = "sequence_coverage_shortfall"
            priority_1 = "complete_remaining_sequence_members"
            priority_2 = "avoid_malformed_illegal_or_duplicate_proposals"
            # Partial Q coverage is repairable while the runtime still has
            # proposal, execution, and deadline budget. Hard exhaustion is
            # diagnosed separately and remains the only budget-based STOP.
            stop_recommended = False
        else:
            category = "member_coverage_shortfall"
            priority_1 = "repair_rejected_workload_members"
            priority_2 = "compare_untried_global_pair_and_evidence_based_local_repair"
            stop_recommended = False
    else:
        category = "unclassified_trusted_failure"
        priority_1 = "revise_one_legal_action_axis"
        priority_2 = "preserve_frozen_acceptance_contract"
        stop_recommended = False

    result.update(
        {
            "diagnosis_category": category,
            "revision_priority_1": priority_1,
            "revision_priority_2": priority_2,
            "stop_recommended": stop_recommended,
            "policy_violation": policy_violation,
        }
    )
    return result


def _cost_revision_axes(
    feedback: dict[str, Any], contract: WorkloadContract
) -> tuple[str, str]:
    setup = float(feedback.get("setup_time_sec") or 0.0)
    solve = float(feedback.get("solve_time_sec") or 0.0)
    preprocess = float(feedback.get("preprocess_time_sec") or 0.0)
    total = setup + solve + preprocess
    peak = feedback.get("peak_rss_bytes")
    if (
        contract.peak_memory_bytes is not None
        and peak is not None
        and float(peak) >= 0.8 * contract.peak_memory_bytes
    ):
        return (
            "preserve_feasibility_reduce_memory",
            "reduce_fill_levels_or_preconditioner_complexity",
        )
    if total > 0.0 and setup >= max(solve, preprocess):
        return "reduce_setup_cost_or_reuse_valid_setup", "consider_cheaper_preconditioner"
    if total > 0.0 and solve >= max(setup, preprocess):
        return "reduce_solve_cost_or_iteration_work", "tune_solver_restart_or_preconditioner"
    return "explore_lower_deployment_time", "preserve_verified_contract_satisfaction"
