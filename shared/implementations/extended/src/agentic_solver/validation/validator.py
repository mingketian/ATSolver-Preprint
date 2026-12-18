from __future__ import annotations

import math
from typing import Any

import numpy as np

from agentic_solver.matrix_cases.case import MatrixCase
from agentic_solver.schemas import ExecutionTrace, MatrixProfile, ValidationResult, WorkflowSpec
from agentic_solver.workflows.constraints import effective_target_tolerance

EPS = 1e-15


def compute_true_relative_residual(A: Any, x: Any, b: Any) -> float:
    x_vec = np.asarray(x, dtype=float).reshape(-1)
    b_vec = np.asarray(b, dtype=float).reshape(-1)
    residual = b_vec - (A @ x_vec)
    return float(np.linalg.norm(residual) / max(np.linalg.norm(b_vec), EPS))


def validate_solution(
    case: MatrixCase,
    workflow: WorkflowSpec,
    x: Any | None,
    trace: ExecutionTrace,
    profile: MatrixProfile | None = None,
) -> ValidationResult:
    reasons: list[str] = []
    finite_solution_ok = False
    true_residual_ok = False
    method_assumptions_ok = True
    timeout_ok = trace.status != "timeout"
    memory_ok = trace.memory_peak_mb is None or math.isfinite(float(trace.memory_peak_mb))

    if trace.status in {"dependency_missing", "invalid_workflow", "exception", "timeout"}:
        reasons.append(f"trace_status_{trace.status}")
    if not memory_ok:
        reasons.append("memory_peak_nonfinite")
    if case.metadata.memory_limit_bytes is not None and trace.memory_estimate_bytes is not None:
        memory_ok = memory_ok and int(trace.memory_estimate_bytes) <= int(case.metadata.memory_limit_bytes)
        if not memory_ok:
            reasons.append(
                f"memory_estimate_above_user_limit:{int(trace.memory_estimate_bytes)}>{int(case.metadata.memory_limit_bytes)}"
            )
    if case.metadata.max_solver_time_sec is not None and trace.solver_time_sec is not None:
        timeout_ok = timeout_ok and float(trace.solver_time_sec) <= float(case.metadata.max_solver_time_sec)
        if not timeout_ok:
            reasons.append(
                f"solver_time_above_user_limit:{float(trace.solver_time_sec):.6e}>{float(case.metadata.max_solver_time_sec):.6e}"
            )

    if x is None:
        reasons.append("missing_solution")
        true_relative_residual = None
    else:
        x_vec = np.asarray(x, dtype=float).reshape(-1)
        finite_solution_ok = bool(np.all(np.isfinite(x_vec)))
        if not finite_solution_ok:
            reasons.append("non_finite_solution")
            true_relative_residual = None
        else:
            true_relative_residual = compute_true_relative_residual(case.A, x_vec, case.b)
            trace.true_relative_residual = true_relative_residual
            residual_tol = max(effective_target_tolerance(case.metadata, workflow) * 10.0, 1e-10)
            true_residual_ok = math.isfinite(true_relative_residual) and true_relative_residual <= residual_tol
            if not true_residual_ok:
                reasons.append(f"true_residual_above_tolerance:{true_relative_residual:.6e}>{residual_tol:.6e}")

    if "requires_spd" in workflow.assumptions and profile is not None and profile.spd_confidence == "low":
        method_assumptions_ok = False
        reasons.append("method_assumption_warning:requires_spd_low_confidence")
    if "requires_symmetric" in workflow.assumptions and profile is not None and (profile.symmetry_error or 0.0) > 1e-10:
        method_assumptions_ok = False
        reasons.append("method_assumption_warning:requires_symmetric_but_profile_nonsymmetric")

    accepted = bool(
        trace.status == "completed"
        and finite_solution_ok
        and true_residual_ok
        and method_assumptions_ok
        and timeout_ok
        and memory_ok
    )
    validator_status = "accepted" if accepted else "rejected"
    if not reasons and accepted:
        reasons.append("validated_true_residual")
    return ValidationResult(
        trace_id=trace.trace_id,
        accepted=accepted,
        validator_status=validator_status,
        true_residual_ok=true_residual_ok,
        finite_solution_ok=finite_solution_ok,
        method_assumptions_ok=method_assumptions_ok,
        timeout_ok=timeout_ok,
        memory_ok=memory_ok,
        reasons=reasons,
    )
