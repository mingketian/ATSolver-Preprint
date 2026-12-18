from __future__ import annotations

from agentic_solver.schemas import ExecutionTrace, FailureLabel, ValidationResult


def classify_failure(trace: ExecutionTrace, validation: ValidationResult) -> FailureLabel:
    evidence = {
        "status": trace.status,
        "convergence_reason": trace.convergence_reason,
        "exception_type": trace.exception_type,
        "validation_reasons": validation.reasons,
    }

    if trace.status == "dependency_missing" or trace.exception_type == "MissingDependencyError":
        return FailureLabel(trace_id=trace.trace_id, primary_failure="dependency_missing", evidence=evidence)
    if trace.status == "invalid_workflow" or trace.exception_type == "InvalidWorkflowError":
        return FailureLabel(trace_id=trace.trace_id, primary_failure="invalid_workflow", evidence=evidence)
    if trace.convergence_reason == "preconditioner_setup_failure":
        secondary: list[str] = []
        if trace.exception_message and "Jacobi" in trace.exception_message:
            secondary.append("zero_or_near_zero_diagonal_for_jacobi")
        return FailureLabel(
            trace_id=trace.trace_id,
            primary_failure="preconditioner_setup_failure",
            secondary_failures=secondary,
            evidence=evidence,
        )
    if trace.status == "exception":
        return FailureLabel(
            trace_id=trace.trace_id,
            primary_failure="solver_exception",
            secondary_failures=[],
            evidence=evidence,
        )
    if trace.status == "timeout" or not validation.timeout_ok:
        return FailureLabel(trace_id=trace.trace_id, primary_failure="timeout", evidence=evidence)
    if not validation.memory_ok:
        label = (
            "memory_measurement_unavailable"
            if "peak_rss_measurement_unavailable" in validation.reasons
            else "memory_limit_exceeded"
        )
        return FailureLabel(trace_id=trace.trace_id, primary_failure=label, evidence=evidence)
    if not validation.method_assumptions_ok:
        return FailureLabel(
            trace_id=trace.trace_id,
            primary_failure="assumption_mismatch",
            secondary_failures=[],
            evidence=evidence,
        )
    if "non_finite_solution" in validation.reasons:
        return FailureLabel(trace_id=trace.trace_id, primary_failure="non_finite_solution", evidence=evidence)
    if "non_finite_true_residual" in validation.reasons:
        return FailureLabel(
            trace_id=trace.trace_id,
            primary_failure="non_finite_true_residual",
            evidence=evidence,
        )
    if "missing_solution" in validation.reasons or any(
        reason.startswith("solution_conversion_failed") for reason in validation.reasons
    ):
        return FailureLabel(trace_id=trace.trace_id, primary_failure="missing_solution", evidence=evidence)
    if not validation.true_residual_ok and any(reason.startswith("true_residual_above_tolerance") for reason in validation.reasons):
        return FailureLabel(
            trace_id=trace.trace_id,
            primary_failure="true_residual_rejection",
            secondary_failures=[],
            evidence=evidence,
        )
    if trace.convergence_reason and "breakdown" in trace.convergence_reason:
        return FailureLabel(
            trace_id=trace.trace_id,
            primary_failure="breakdown",
            secondary_failures=[],
            evidence=evidence,
        )
    if trace.convergence_reason == "maxiter_or_not_converged":
        return FailureLabel(
            trace_id=trace.trace_id,
            primary_failure="stagnation",
            secondary_failures=[],
            evidence=evidence,
        )
    if validation.accepted and not validation.method_assumptions_ok:
        return FailureLabel(trace_id=trace.trace_id, primary_failure="method_assumption_warning", evidence=evidence)
    if validation.accepted:
        return FailureLabel(trace_id=trace.trace_id, primary_failure="accepted", evidence=evidence)
    return FailureLabel(trace_id=trace.trace_id, primary_failure="unknown_failure", evidence=evidence)
