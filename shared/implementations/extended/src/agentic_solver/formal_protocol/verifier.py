"""Exact contract verifier used only by formal-mode experiments."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from agentic_solver.formal_protocol.schemas import WorkloadContract
from agentic_solver.schemas import ExecutionTrace, MatrixProfile, ValidationResult, WorkflowSpec


def exact_relative_residual(A: Any, x: Any, b: Any, *, epsilon_b: float) -> float:
    if not math.isfinite(float(epsilon_b)) or epsilon_b <= 0.0:
        raise ValueError("epsilon_b must be finite and positive")
    x_vec = np.asarray(x, dtype=float).reshape(-1)
    b_vec = np.asarray(b, dtype=float).reshape(-1)
    return float(np.linalg.norm(A @ x_vec - b_vec) / max(float(np.linalg.norm(b_vec)), epsilon_b))


def validate_formal_solution(
    *,
    A: Any,
    b: Any,
    x: Any | None,
    workflow: WorkflowSpec,
    trace: ExecutionTrace,
    profile: MatrixProfile,
    contract: WorkloadContract,
    epsilon_b: float,
) -> ValidationResult:
    if not math.isfinite(float(epsilon_b)) or epsilon_b <= 0.0:
        raise ValueError("epsilon_b must be finite and positive")
    reasons: list[str] = []
    finite = False
    residual_ok = False
    assumptions_ok = True
    timeout_ok = trace.status != "timeout"
    memory_ok = True
    residual: float | None = None
    if x is None:
        trace.true_relative_residual = None
        reasons.append("missing_solution")
    else:
        try:
            x_vec = np.asarray(x, dtype=float).reshape(-1)
            finite = bool(np.all(np.isfinite(x_vec)))
        except (TypeError, ValueError, OverflowError) as exc:
            x_vec = None
            trace.true_relative_residual = None
            reasons.append(f"solution_conversion_failed:{type(exc).__name__}")
        if x_vec is not None and not finite:
            trace.true_relative_residual = None
            reasons.append("non_finite_solution")
        elif x_vec is not None:
            try:
                residual = exact_relative_residual(A, x_vec, b, epsilon_b=epsilon_b)
            except Exception as exc:
                trace.true_relative_residual = None
                reasons.append(f"true_residual_computation_failed:{type(exc).__name__}")
            else:
                if not math.isfinite(residual):
                    trace.true_relative_residual = None
                    reasons.append("non_finite_true_residual")
                else:
                    trace.true_relative_residual = residual
                    residual_ok = residual <= contract.target_tolerance
                if math.isfinite(residual) and not residual_ok:
                    reasons.append(
                        f"true_residual_above_tolerance:{residual:.6e}>"
                        f"{contract.target_tolerance:.6e}:exact_contract"
                    )
    if contract.per_action_timeout_sec is not None:
        measured_time = (
            sum(
                float(value or 0.0)
                for value in (
                    trace.preprocess_time_sec,
                    trace.setup_time_sec,
                    trace.solve_time_sec,
                    trace.verify_time_sec,
                )
            )
            if contract.time_contract_scope == "numerical_lifecycle"
            else float(trace.total_time_sec)
        )
        timeout_ok = timeout_ok and measured_time <= contract.per_action_timeout_sec
        if not timeout_ok:
            reasons.append("per_action_timeout_exceeded")
    if contract.peak_memory_bytes is not None:
        if contract.memory_contract_scope == "incremental_numerical_rss":
            # The parent samples the isolated numerical worker after its ready
            # handshake. That measurement is unavailable inside this verifier
            # and is applied fail-closed before the execution is charged.
            memory_ok = True
        else:
            measured_peak_rss_bytes = (
                int(trace.memory_estimate_bytes)
                if contract.memory_contract_scope == "estimated_numerical_bytes"
                and trace.memory_estimate_bytes is not None
                else int(float(trace.memory_peak_mb) * 1024 * 1024)
                if trace.memory_peak_mb is not None
                else None
            )
            if measured_peak_rss_bytes is None:
                memory_ok = False
                reasons.append(
                    "peak_rss_measurement_unavailable"
                    if contract.memory_contract_scope == "process_peak_rss"
                    else "estimated_numerical_memory_unavailable"
                )
            else:
                memory_ok = measured_peak_rss_bytes <= contract.peak_memory_bytes
                if not memory_ok:
                    label = (
                        "peak_rss_contract_exceeded"
                        if contract.memory_contract_scope == "process_peak_rss"
                        else "estimated_numerical_memory_contract_exceeded"
                    )
                    reasons.append(
                        f"{label}:{measured_peak_rss_bytes}>{contract.peak_memory_bytes}"
                    )
    if "requires_spd" in workflow.assumptions and profile.spd_confidence != "high":
        assumptions_ok = False
        reasons.append("requires_certified_spd")
    if "requires_symmetric" in workflow.assumptions:
        symmetry_error = profile.symmetry_error
        if symmetry_error is None or not math.isfinite(float(symmetry_error)):
            assumptions_ok = False
            reasons.append("requires_symmetric_evidence")
        elif float(symmetry_error) > 1e-10:
            assumptions_ok = False
            reasons.append("requires_symmetric")
    accepted = bool(trace.status == "completed" and finite and residual_ok and assumptions_ok and timeout_ok and memory_ok)
    return ValidationResult(
        trace_id=trace.trace_id,
        accepted=accepted,
        validator_status="accepted" if accepted else "rejected",
        true_residual_ok=residual_ok,
        finite_solution_ok=finite,
        method_assumptions_ok=assumptions_ok,
        timeout_ok=timeout_ok,
        memory_ok=memory_ok,
        reasons=reasons or ["validated_exact_contract_residual"],
    )
