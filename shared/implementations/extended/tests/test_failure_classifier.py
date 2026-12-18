from __future__ import annotations

from agentic_solver.schemas import ExecutionTrace, ValidationResult
from agentic_solver.validation.failures import classify_failure


def test_dependency_missing_label() -> None:
    trace = ExecutionTrace(
        case_id="case",
        workflow_id="workflow",
        status="dependency_missing",
        exception_type="MissingDependencyError",
    )
    validation = ValidationResult(
        trace_id=trace.trace_id,
        accepted=False,
        validator_status="rejected",
        true_residual_ok=False,
        finite_solution_ok=False,
        method_assumptions_ok=True,
        timeout_ok=True,
        memory_ok=True,
    )
    assert classify_failure(trace, validation).primary_failure == "dependency_missing"


def test_assumption_mismatch_does_not_prescribe_hidden_direct_fallback() -> None:
    trace = ExecutionTrace(
        case_id="case",
        workflow_id="scipy_cg_jacobi",
        status="completed",
    )
    validation = ValidationResult(
        trace_id=trace.trace_id,
        accepted=False,
        validator_status="rejected",
        true_residual_ok=True,
        finite_solution_ok=True,
        method_assumptions_ok=False,
        timeout_ok=True,
        memory_ok=True,
        reasons=["method_assumption_warning:requires_spd_low_confidence"],
    )
    label = classify_failure(trace, validation)
    assert label.primary_failure == "assumption_mismatch"
    assert label.secondary_failures == []
