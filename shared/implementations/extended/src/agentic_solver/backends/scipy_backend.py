"""SciPy/PyAMG backend implementation for sparse solver workflow execution."""

from __future__ import annotations

import time
import warnings
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any
import sys

import numpy as np

from agentic_solver.backends.base import SolverRunResult
from agentic_solver.dependencies import MissingDependencyError, require_pyamg, require_scipy
from agentic_solver.matrix_cases.case import MatrixCase
from agentic_solver.profiling.matrix_profile import profile_matrix
from agentic_solver.schemas import ExecutionTrace, WorkflowSpec
from agentic_solver.validation.validator import compute_true_relative_residual
from agentic_solver.workflows.constraints import workflow_hard_constraint_violations
from agentic_solver.workflows.grammar import InvalidWorkflowError, validate_workflow_spec


class PreconditionerSetupError(RuntimeError):
    """Raised when a workflow preconditioner cannot be constructed for a matrix."""

    pass


@dataclass
class BuiltPreconditioner:
    """Preconditioner operator plus setup metadata for telemetry."""

    operator: Any | None
    metadata: dict[str, Any] = field(default_factory=dict)
    apply_counter: list[int] = field(default_factory=lambda: [0])


@dataclass
class ScaledSystem:
    """Scaled linear system plus the map back to original solution variables."""

    A: Any
    b: np.ndarray
    column_scale: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def recover_solution(self, y: Any) -> np.ndarray:
        """Map a scaled-system solution back to the original variable vector."""
        y_vec = np.asarray(y, dtype=float).reshape(-1)
        if self.column_scale is None:
            return y_vec
        return self.column_scale * y_vec

    def scale_initial_guess(self, x: Any | None) -> np.ndarray | None:
        """Map an original-variable initial guess into scaled coordinates."""
        if x is None:
            return None
        x_vec = np.asarray(x, dtype=float).reshape(-1)
        if self.column_scale is None:
            return x_vec
        return x_vec / self.column_scale


@dataclass
class ScaledOperator:
    """Reusable scaled operator for single- or multi-RHS execution."""

    A: Any
    row_scale: np.ndarray | None = None
    column_scale: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def scale_rhs(self, b: np.ndarray) -> np.ndarray:
        """Apply the stored row scaling to one RHS vector."""
        b_vec = np.asarray(b, dtype=float).reshape(-1)
        if self.row_scale is None:
            return b_vec
        return self.row_scale * b_vec

    def recover_solution(self, y: Any) -> np.ndarray:
        """Map a scaled-system solution back to the original variable vector."""
        y_vec = np.asarray(y, dtype=float).reshape(-1)
        if self.column_scale is None:
            return y_vec
        return self.column_scale * y_vec


@dataclass
class PreparedMultiRHSState:
    """Live matrix-dependent state retained only inside one workload worker."""

    setup_signature_sha256: str
    original_A: Any
    scaled_operator: ScaledOperator
    preconditioner_operator: Any | None
    direct_solver: Any | None
    preconditioner_apply_counter: list[int]
    preconditioner_metadata: dict[str, Any]
    setup_warning_messages: list[str]
    preprocess_time_sec: float
    setup_time_sec: float
    memory_before_mb: float | None
    matrix_bytes: int
    preconditioner_bytes: int
    setup_error: BaseException | None = None


class ScipyPyAMGBackend:
    """Formal backend adapter over SciPy solvers and PyAMG preconditioners."""

    backend_id = "scipy_pyamg"
    aliases = ("scipy",)

    def analyze_matrix(self, case: MatrixCase):
        """Return matrix profile features using the shared profiler."""
        return profile_matrix(case)
    def build_preconditioner(self, case: MatrixCase, workflow: WorkflowSpec) -> BuiltPreconditioner:
        """Construct a workflow preconditioner after optional scaling."""
        require_scipy()
        validate_workflow_spec(workflow)
        scaled = _apply_scaling(case.A.tocsr() if hasattr(case.A, "tocsr") else case.A, case.rhs_vector(), workflow)
        return _build_preconditioner(scaled.A, workflow)

    def solve(self, case: MatrixCase, workflow: WorkflowSpec) -> SolverRunResult:
        """Execute one workflow and return solution, trace, and raw backend info."""
        return _execute_scipy_pyamg_workflow(case, workflow)

    def solve_with_initial_guess(
        self,
        case: MatrixCase,
        workflow: WorkflowSpec,
        initial_guess: Any | None,
    ) -> SolverRunResult:
        """Execute a single solve with an explicit original-variable initial guess."""
        return _execute_scipy_pyamg_workflow(case, workflow, initial_guess=initial_guess)

    def solve_multi_rhs(self, case: MatrixCase, workflow: WorkflowSpec, rhs_vectors: list[Any]) -> list[SolverRunResult]:
        """Execute one workflow for many RHS vectors with shared setup."""
        return execute_scipy_workflow_multi_rhs(case, workflow, rhs_vectors)

    def prepare_multi_rhs_setup(
        self,
        case: MatrixCase,
        workflow: WorkflowSpec,
    ) -> PreparedMultiRHSState:
        """Build live setup state for a workload-scoped M session."""
        return prepare_scipy_multi_rhs_setup(case, workflow)

    def multi_rhs_setup_signature(self, workflow: WorkflowSpec) -> str:
        """Return the backend-owned compatibility signature for retained setup."""
        return multi_rhs_setup_signature_sha256(workflow)

    def solve_multi_rhs_with_setup(
        self,
        case: MatrixCase,
        workflow: WorkflowSpec,
        rhs_vectors: list[Any],
        prepared: PreparedMultiRHSState,
        *,
        charge_setup: bool,
    ) -> list[SolverRunResult]:
        """Solve with a validated retained setup without rebuilding it."""
        return execute_scipy_workflow_multi_rhs_prepared(
            case,
            workflow,
            rhs_vectors,
            prepared,
            charge_setup=charge_setup,
        )


def _minres_internal_rtol(target_tolerance: float) -> float:
    """Compensate for MINRES' stopping estimate while keeping exact validation authoritative."""
    return max(float(target_tolerance) * 0.01, float(np.finfo(float).eps))


def execute_scipy_workflow(case: MatrixCase, workflow: WorkflowSpec) -> SolverRunResult:
    """Backward-compatible wrapper for legacy callers of the SciPy backend."""
    return ScipyPyAMGBackend().solve(case, workflow)


def execute_scipy_workflow_multi_rhs(
    case: MatrixCase,
    workflow: WorkflowSpec,
    rhs_vectors: list[Any],
) -> list[SolverRunResult]:
    """Run one workflow for multiple RHS vectors while reusing matrix-dependent setup."""
    if not rhs_vectors:
        raise ValueError("rhs_vectors must contain at least one RHS vector")
    try:
        require_scipy()
        validate_workflow_spec(workflow)
        metadata_violations = workflow_hard_constraint_violations(case.metadata, workflow)
        if metadata_violations:
            raise InvalidWorkflowError(";".join(metadata_violations))
    except MissingDependencyError as exc:
        return [
            _exception_result(case, workflow, "dependency_missing", type(exc).__name__, str(exc), "dependency_missing")
        ]
    except InvalidWorkflowError as exc:
        return [_exception_result(case, workflow, "invalid_workflow", type(exc).__name__, str(exc), "invalid_workflow")]

    prepared = prepare_scipy_multi_rhs_setup(case, workflow)
    return execute_scipy_workflow_multi_rhs_prepared(
        case,
        workflow,
        rhs_vectors,
        prepared,
        charge_setup=True,
    )



def multi_rhs_setup_signature_sha256(workflow: WorkflowSpec) -> str:
    """Hash only fields that define matrix-dependent setup state."""
    setup_options = {
        key: value
        for key, value in workflow.options.items()
        if key != "restart"
    }
    payload = {
        "backend": workflow.backend,
        "preconditioner": workflow.preconditioner,
        "scaling": setup_options.pop("scaling", "none"),
        "preconditioner_options": setup_options,
        "direct_factorization": workflow.solver == "direct",
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prepare_scipy_multi_rhs_setup(
    case: MatrixCase,
    workflow: WorkflowSpec,
) -> PreparedMultiRHSState:
    """Prepare scaling and preconditioner/factorization state exactly once."""
    require_scipy()
    validate_workflow_spec(workflow)
    violations = workflow_hard_constraint_violations(case.metadata, workflow)
    if violations:
        raise InvalidWorkflowError(";".join(violations))
    import scipy.sparse.linalg as spla

    memory_before_mb = _memory_peak_mb()
    original_A = case.A.tocsr() if hasattr(case.A, "tocsr") else case.A
    preprocess_started = time.monotonic()
    scaled_operator = _build_scaled_operator(original_A, workflow)
    preprocess_time = time.monotonic() - preprocess_started
    A = scaled_operator.A
    metadata_payload: dict[str, Any] = {
        "scaling": scaled_operator.metadata,
        "multi_rhs_shared_setup": True,
    }
    apply_counter: list[int] = [0]
    M = None
    direct_solver = None
    setup_error: BaseException | None = None
    caught_warnings: list[warnings.WarningMessage] = []
    setup_started = time.monotonic()
    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            if workflow.solver == "direct":
                direct_solver = spla.factorized(A.tocsc())
                metadata_payload = {**metadata_payload, "type": "direct_factorization"}
            else:
                built = _build_preconditioner(A, workflow)
                M = built.operator
                apply_counter = built.apply_counter
                metadata_payload = {**metadata_payload, **built.metadata}
    except BaseException as exc:
        setup_error = exc
    setup_time = time.monotonic() - setup_started
    setup_warnings = [
        f"{warning.category.__name__}: {warning.message}" for warning in caught_warnings
    ]
    matrix_bytes = _estimate_matrix_bytes(A)
    preconditioner_bytes = _estimate_preconditioner_bytes(metadata_payload)
    metadata_payload = {
        **metadata_payload,
        "setup_warnings": setup_warnings,
        "matrix_bytes_estimate": matrix_bytes,
        "preconditioner_bytes_estimate": preconditioner_bytes,
        "memory_estimate_scope": "matrix_plus_preconditioner",
    }
    return PreparedMultiRHSState(
        setup_signature_sha256=multi_rhs_setup_signature_sha256(workflow),
        original_A=original_A,
        scaled_operator=scaled_operator,
        preconditioner_operator=M,
        direct_solver=direct_solver,
        preconditioner_apply_counter=apply_counter,
        preconditioner_metadata=metadata_payload,
        setup_warning_messages=setup_warnings,
        preprocess_time_sec=preprocess_time,
        setup_time_sec=setup_time,
        memory_before_mb=memory_before_mb,
        matrix_bytes=matrix_bytes,
        preconditioner_bytes=preconditioner_bytes,
        setup_error=setup_error,
    )


def execute_scipy_workflow_multi_rhs_prepared(
    case: MatrixCase,
    workflow: WorkflowSpec,
    rhs_vectors: list[Any],
    prepared: PreparedMultiRHSState,
    *,
    charge_setup: bool,
) -> list[SolverRunResult]:
    """Execute RHS solves from live setup state retained in the same process."""
    if not rhs_vectors:
        raise ValueError("rhs_vectors must contain at least one RHS vector")
    if prepared.setup_signature_sha256 != multi_rhs_setup_signature_sha256(workflow):
        raise InvalidWorkflowError("retained setup signature does not match proposed action")
    original_A = case.A.tocsr() if hasattr(case.A, "tocsr") else case.A
    if original_A.shape != prepared.original_A.shape:
        raise InvalidWorkflowError("retained setup matrix shape mismatch")
    rhs_list = [np.asarray(rhs, dtype=float).reshape(-1) for rhs in rhs_vectors]
    if any(rhs.shape[0] != original_A.shape[0] for rhs in rhs_list):
        raise ValueError("RHS length does not match retained matrix dimension")
    started_total = time.monotonic()
    if prepared.setup_error is not None:
        return [
            _multi_rhs_setup_exception_result(
                case=case,
                workflow=workflow,
                rhs_index=index,
                rhs_count=len(rhs_list),
                preprocess_time=prepared.preprocess_time_sec if index == 0 and charge_setup else 0.0,
                setup_time=prepared.setup_time_sec if index == 0 and charge_setup else 0.0,
                started_total=started_total,
                memory_before_mb=prepared.memory_before_mb,
                preconditioner_metadata=prepared.preconditioner_metadata,
                exc=prepared.setup_error,
            )
            for index in range(len(rhs_list))
        ]

    factor_nnz = _metadata_int(prepared.preconditioner_metadata, "factor_nnz")
    fill_ratio = _metadata_float(prepared.preconditioner_metadata, "fill_ratio")
    results: list[SolverRunResult] = []
    for rhs_index, original_b in enumerate(rhs_list):
        b = prepared.scaled_operator.scale_rhs(original_b)
        residual_history: list[float] = []
        apply_before = int(prepared.preconditioner_apply_counter[0])
        solve_started = time.monotonic()
        x: Any | None = None
        info: int | None = None
        status = "completed"
        convergence_reason = "unknown"
        exception_type = None
        exception_message = None
        warning_messages = list(prepared.setup_warning_messages if rhs_index == 0 and charge_setup else [])
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                x, info, convergence_reason = _solve_scaled_rhs(
                    A=prepared.scaled_operator.A,
                    b=b,
                    workflow=workflow,
                    M=prepared.preconditioner_operator,
                    direct_solver=prepared.direct_solver,
                    original_A=original_A,
                    original_b=original_b,
                    residual_history=residual_history,
                    recover_solution=prepared.scaled_operator.recover_solution,
                )
                warning_messages.extend(
                    f"{warning.category.__name__}: {warning.message}" for warning in caught
                )
        except Exception as exc:
            status = "exception"
            convergence_reason = "solver_exception"
            exception_type = type(exc).__name__
            exception_message = str(exc)
        solve_time = time.monotonic() - solve_started
        verify_started = time.monotonic()
        final_true_residual = None
        if x is not None:
            try:
                x = prepared.scaled_operator.recover_solution(x)
                final_true_residual = compute_true_relative_residual(original_A, x, original_b)
                if not residual_history:
                    residual_history.append(final_true_residual)
            except Exception:
                final_true_residual = None
        verify_time = time.monotonic() - verify_started
        preprocess_time = prepared.preprocess_time_sec if rhs_index == 0 and charge_setup else 0.0
        setup_time = prepared.setup_time_sec if rhs_index == 0 and charge_setup else 0.0
        apply_delta = int(prepared.preconditioner_apply_counter[0]) - apply_before
        residual_ratio = (
            None
            if final_true_residual is None
            else final_true_residual / max(float(workflow.tolerance), 1e-15)
        )
        trace = ExecutionTrace(
            case_id=f"{case.case_id}::rhs{rhs_index}",
            workflow_id=workflow.workflow_id,
            status=status,
            preprocess_time_sec=preprocess_time,
            setup_time_sec=setup_time,
            solve_time_sec=solve_time,
            verify_time_sec=verify_time,
            solver_time_sec=preprocess_time + setup_time + solve_time,
            total_time_sec=time.monotonic() - started_total,
            iterations=len(residual_history) if workflow.solver != "direct" else None,
            matvec_count=len(residual_history) if workflow.solver != "direct" else 0,
            preconditioner_apply_count=apply_delta,
            residual_history=residual_history,
            final_reported_residual=residual_history[-1] if residual_history else final_true_residual,
            true_relative_residual=final_true_residual,
            memory_peak_mb=_max_optional(prepared.memory_before_mb, _memory_peak_mb()),
            memory_estimate_bytes=prepared.matrix_bytes + prepared.preconditioner_bytes,
            factor_nnz=factor_nnz,
            fill_ratio=fill_ratio,
            preconditioner_metadata={
                **prepared.preconditioner_metadata,
                "rhs_index": rhs_index,
                "rhs_count": len(rhs_list),
                "setup_reuse_mode": (
                    "workload_retained_setup" if not charge_setup else "actual_shared_setup"
                ),
            },
            target_tolerance=float(workflow.tolerance),
            residual_ratio_to_target=residual_ratio,
            convergence_reason=convergence_reason,
            exception_type=exception_type,
            exception_message=_merge_exception_and_warnings(exception_message, warning_messages),
        )
        results.append(
            SolverRunResult(
                x=x,
                trace=trace,
                raw_info={
                    "info": info,
                    "warnings": warning_messages,
                    "preconditioner": trace.preconditioner_metadata,
                    "retained_setup": not charge_setup,
                },
            )
        )
    return results


def _execute_scipy_pyamg_workflow(
    case: MatrixCase,
    workflow: WorkflowSpec,
    initial_guess: Any | None = None,
) -> SolverRunResult:
    """Run a validated SciPy/PyAMG workflow with fail-closed telemetry capture."""
    try:
        require_scipy()
        validate_workflow_spec(workflow)
        metadata_violations = workflow_hard_constraint_violations(case.metadata, workflow)
        if metadata_violations:
            raise InvalidWorkflowError(";".join(metadata_violations))
    except MissingDependencyError as exc:
        return _exception_result(case, workflow, "dependency_missing", type(exc).__name__, str(exc), "dependency_missing")
    except InvalidWorkflowError as exc:
        return _exception_result(case, workflow, "invalid_workflow", type(exc).__name__, str(exc), "invalid_workflow")

    import scipy.sparse.linalg as spla

    started_total = time.monotonic()
    memory_before_mb = _memory_peak_mb()
    original_A = case.A.tocsr() if hasattr(case.A, "tocsr") else case.A
    original_b = case.rhs_vector()
    preprocess_started = time.monotonic()
    scaled_system = _apply_scaling(original_A, original_b, workflow)
    preprocess_time = time.monotonic() - preprocess_started
    A = scaled_system.A
    b = scaled_system.b
    scaled_initial_guess = scaled_system.scale_initial_guess(initial_guess)
    residual_history: list[float] = []
    setup_started = time.monotonic()
    preconditioner_metadata: dict[str, Any] = {"scaling": scaled_system.metadata}
    preconditioner_apply_counter: list[int] = [0]
    setup_warning_messages: list[str] = []
    caught_warnings: list[warnings.WarningMessage] = []

    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            built_preconditioner = _build_preconditioner(A, workflow)
            M = built_preconditioner.operator
            preconditioner_apply_counter = built_preconditioner.apply_counter
            preconditioner_metadata = {**preconditioner_metadata, **built_preconditioner.metadata}
            setup_warning_messages = [
                f"{warning.category.__name__}: {warning.message}" for warning in caught_warnings
            ]
    except Exception as exc:
        setup_warning_messages = [
            f"{warning.category.__name__}: {warning.message}" for warning in caught_warnings
        ]
        preconditioner_metadata = {
            **preconditioner_metadata,
            "setup_warnings": setup_warning_messages,
        }
        setup_time = time.monotonic() - setup_started
        trace = ExecutionTrace(
            case_id=case.case_id,
            workflow_id=workflow.workflow_id,
            status="exception",
            preprocess_time_sec=preprocess_time,
            setup_time_sec=setup_time,
            solve_time_sec=0.0,
            verify_time_sec=0.0,
            solver_time_sec=preprocess_time + setup_time,
            total_time_sec=time.monotonic() - started_total,
            matvec_count=0,
            preconditioner_apply_count=0,
            memory_peak_mb=_max_optional(memory_before_mb, _memory_peak_mb()),
            memory_estimate_bytes=_estimate_matrix_bytes(A),
            preconditioner_metadata=preconditioner_metadata,
            target_tolerance=workflow.tolerance,
            convergence_reason="preconditioner_setup_failure",
            exception_type=type(exc).__name__,
            exception_message=_merge_exception_and_warnings(str(exc), setup_warning_messages),
        )
        return SolverRunResult(
            x=None,
            trace=trace,
            raw_info={"stage": "preconditioner_setup", "warnings": setup_warning_messages},
        )

    setup_time = time.monotonic() - setup_started
    solve_started = time.monotonic()
    x: Any | None = None
    info: int | None = None
    status = "completed"
    convergence_reason = "unknown"
    exception_type = None
    exception_message = None
    warning_messages: list[str] = list(setup_warning_messages)

    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            if workflow.solver == "direct":
                x = spla.spsolve(A, b)
                info = 0
                convergence_reason = "direct_solve_completed"
            elif workflow.solver == "cg":
                x, info = spla.cg(
                    A,
                    b,
                    rtol=workflow.tolerance,
                    atol=0.0,
                    maxiter=workflow.max_iterations,
                    M=M,
                    x0=scaled_initial_guess,
                    callback=_residual_callback(original_A, original_b, residual_history, scaled_system.recover_solution),
                )
                convergence_reason = _iterative_convergence_reason(info)
            elif workflow.solver == "minres":
                x, info = spla.minres(
                    A,
                    b,
                    rtol=_minres_internal_rtol(workflow.tolerance),
                    maxiter=workflow.max_iterations,
                    M=M,
                    x0=scaled_initial_guess,
                    callback=_residual_callback(original_A, original_b, residual_history, scaled_system.recover_solution),
                )
                convergence_reason = _iterative_convergence_reason(info)
            elif workflow.solver == "gmres":
                x, info = spla.gmres(
                    A,
                    b,
                    rtol=workflow.tolerance,
                    atol=0.0,
                    restart=int(workflow.options.get("restart", 20)),
                    maxiter=workflow.max_iterations,
                    M=M,
                    x0=scaled_initial_guess,
                    callback=_residual_callback(original_A, original_b, residual_history, scaled_system.recover_solution),
                    callback_type="x",
                )
                convergence_reason = _iterative_convergence_reason(info)
            elif workflow.solver == "fgmres":
                x, info = _pyamg_fgmres(
                    A=A,
                    b=b,
                    workflow=workflow,
                    M=M,
                    x0=scaled_initial_guess,
                    callback=_residual_callback(
                        original_A,
                        original_b,
                        residual_history,
                        scaled_system.recover_solution,
                    ),
                )
                convergence_reason = _iterative_convergence_reason(info)
            elif workflow.solver == "lgmres":
                x, info = spla.lgmres(
                    A,
                    b,
                    rtol=workflow.tolerance,
                    atol=0.0,
                    maxiter=workflow.max_iterations,
                    M=M,
                    x0=scaled_initial_guess,
                    callback=_residual_callback(original_A, original_b, residual_history, scaled_system.recover_solution),
                )
                convergence_reason = _iterative_convergence_reason(info)
            elif workflow.solver == "bicgstab":
                x, info = spla.bicgstab(
                    A,
                    b,
                    rtol=workflow.tolerance,
                    atol=0.0,
                    maxiter=workflow.max_iterations,
                    M=M,
                    x0=scaled_initial_guess,
                    callback=_residual_callback(original_A, original_b, residual_history, scaled_system.recover_solution),
                )
                convergence_reason = _iterative_convergence_reason(info)
            else:
                raise InvalidWorkflowError(f"Unsupported solver after validation: {workflow.solver}")
            warning_messages.extend(
                f"{warning.category.__name__}: {warning.message}" for warning in caught_warnings
            )
    except Exception as exc:
        status = "exception"
        convergence_reason = "solver_exception"
        exception_type = type(exc).__name__
        exception_message = str(exc)

    solve_time = time.monotonic() - solve_started
    verify_started = time.monotonic()
    final_true_residual = None
    if x is not None:
        try:
            x = scaled_system.recover_solution(x)
            final_true_residual = compute_true_relative_residual(original_A, x, original_b)
            if not residual_history:
                residual_history.append(final_true_residual)
        except Exception:
            final_true_residual = None
    verify_time = time.monotonic() - verify_started
    target = float(workflow.tolerance)
    residual_ratio = None if final_true_residual is None else final_true_residual / max(target, 1e-15)
    factor_nnz = _metadata_int(preconditioner_metadata, "factor_nnz")
    fill_ratio = _metadata_float(preconditioner_metadata, "fill_ratio")
    matrix_bytes = _estimate_matrix_bytes(A)
    preconditioner_bytes = _estimate_preconditioner_bytes(preconditioner_metadata)
    preconditioner_metadata = {
        **preconditioner_metadata,
        "setup_warnings": setup_warning_messages,
        "matrix_bytes_estimate": matrix_bytes,
        "preconditioner_bytes_estimate": preconditioner_bytes,
        "memory_estimate_scope": "matrix_plus_preconditioner",
        "initial_guess_mode": "provided" if initial_guess is not None else "zero",
    }

    trace = ExecutionTrace(
        case_id=case.case_id,
        workflow_id=workflow.workflow_id,
        status=status,
        preprocess_time_sec=preprocess_time,
        setup_time_sec=setup_time,
        solve_time_sec=solve_time,
        verify_time_sec=verify_time,
        solver_time_sec=preprocess_time + setup_time + solve_time,
        total_time_sec=time.monotonic() - started_total,
        iterations=len(residual_history) if workflow.solver != "direct" else None,
        matvec_count=len(residual_history) if workflow.solver != "direct" else 0,
        preconditioner_apply_count=int(preconditioner_apply_counter[0]),
        residual_history=residual_history,
        final_reported_residual=residual_history[-1] if residual_history else final_true_residual,
        true_relative_residual=final_true_residual,
        memory_peak_mb=_max_optional(memory_before_mb, _memory_peak_mb()),
        memory_estimate_bytes=matrix_bytes + preconditioner_bytes,
        factor_nnz=factor_nnz,
        fill_ratio=fill_ratio,
        preconditioner_metadata=preconditioner_metadata,
        target_tolerance=target,
        residual_ratio_to_target=residual_ratio,
        convergence_reason=convergence_reason,
        exception_type=exception_type,
        exception_message=_merge_exception_and_warnings(exception_message, warning_messages),
    )
    return SolverRunResult(
        x=x,
        trace=trace,
        raw_info={
            "info": info,
            "warnings": warning_messages,
            "preconditioner": preconditioner_metadata,
            "cost": {
                "preprocess_time_sec": preprocess_time,
                "setup_time_sec": setup_time,
                "solve_time_sec": solve_time,
                "verify_time_sec": verify_time,
                "solver_time_sec": preprocess_time + setup_time + solve_time,
                "total_time_sec": trace.total_time_sec,
                "matvec_count": trace.matvec_count,
                "preconditioner_apply_count": trace.preconditioner_apply_count,
                "matrix_bytes_estimate": matrix_bytes,
                "preconditioner_bytes_estimate": preconditioner_bytes,
                "memory_estimate_bytes": trace.memory_estimate_bytes,
                "factor_nnz": factor_nnz,
                "fill_ratio": fill_ratio,
            },
        },
    )


def _exception_result(
    case: MatrixCase,
    workflow: WorkflowSpec,
    status: str,
    exception_type: str,
    exception_message: str,
    convergence_reason: str,
) -> SolverRunResult:
    """Create a structured run result for dependency or grammar failures."""
    trace = ExecutionTrace(
        case_id=case.case_id,
        workflow_id=workflow.workflow_id,
        status=status,
        total_time_sec=0.0,
        memory_peak_mb=_memory_peak_mb(),
        convergence_reason=convergence_reason,
        exception_type=exception_type,
        exception_message=exception_message,
    )
    return SolverRunResult(x=None, trace=trace, raw_info={})


def _multi_rhs_setup_exception_result(
    case: MatrixCase,
    workflow: WorkflowSpec,
    rhs_index: int,
    rhs_count: int,
    preprocess_time: float,
    setup_time: float,
    started_total: float,
    memory_before_mb: float | None,
    preconditioner_metadata: dict[str, Any],
    exc: Exception,
) -> SolverRunResult:
    """Create one fail-closed setup-failure result for a multi-RHS batch member."""
    trace = ExecutionTrace(
        case_id=f"{case.case_id}::rhs{rhs_index}",
        workflow_id=workflow.workflow_id,
        status="exception",
        preprocess_time_sec=preprocess_time,
        setup_time_sec=setup_time,
        solve_time_sec=0.0,
        verify_time_sec=0.0,
        solver_time_sec=preprocess_time + setup_time,
        total_time_sec=time.monotonic() - started_total,
        matvec_count=0,
        preconditioner_apply_count=0,
        memory_peak_mb=_max_optional(memory_before_mb, _memory_peak_mb()),
        memory_estimate_bytes=_estimate_matrix_bytes(case.A),
        preconditioner_metadata={
            **preconditioner_metadata,
            "matrix_bytes_estimate": _estimate_matrix_bytes(case.A),
            "preconditioner_bytes_estimate": None,
            "memory_estimate_scope": "matrix_only_after_setup_failure",
            "rhs_index": rhs_index,
            "rhs_count": rhs_count,
            "setup_reuse_mode": "actual_shared_setup",
        },
        target_tolerance=workflow.tolerance,
        convergence_reason="preconditioner_setup_failure",
        exception_type=type(exc).__name__,
        exception_message=str(exc),
    )
    return SolverRunResult(x=None, trace=trace, raw_info={"stage": "multi_rhs_setup"})


def _solve_scaled_rhs(
    A: Any,
    b: np.ndarray,
    workflow: WorkflowSpec,
    M: Any | None,
    direct_solver: Any | None,
    original_A: Any,
    original_b: np.ndarray,
    residual_history: list[float],
    recover_solution,
) -> tuple[Any, int | None, str]:
    """Run a scaled single-RHS solve using shared setup from a batch execution."""
    import scipy.sparse.linalg as spla

    if workflow.solver == "direct":
        if direct_solver is not None:
            return direct_solver(b), 0, "direct_factorized_solve_completed"
        return spla.spsolve(A, b), 0, "direct_solve_completed"
    if workflow.solver == "cg":
        x, info = spla.cg(
            A,
            b,
            rtol=workflow.tolerance,
            atol=0.0,
            maxiter=workflow.max_iterations,
            M=M,
            callback=_residual_callback(original_A, original_b, residual_history, recover_solution),
        )
        return x, int(info), _iterative_convergence_reason(int(info))
    if workflow.solver == "minres":
        x, info = spla.minres(
            A,
            b,
            rtol=_minres_internal_rtol(workflow.tolerance),
            maxiter=workflow.max_iterations,
            M=M,
            callback=_residual_callback(original_A, original_b, residual_history, recover_solution),
        )
        return x, int(info), _iterative_convergence_reason(int(info))
    if workflow.solver == "gmres":
        x, info = spla.gmres(
            A,
            b,
            rtol=workflow.tolerance,
            atol=0.0,
            restart=int(workflow.options.get("restart", 20)),
            maxiter=workflow.max_iterations,
            M=M,
            callback=_residual_callback(original_A, original_b, residual_history, recover_solution),
            callback_type="x",
        )
        return x, int(info), _iterative_convergence_reason(int(info))
    if workflow.solver == "fgmres":
        x, info = _pyamg_fgmres(
            A=A,
            b=b,
            workflow=workflow,
            M=M,
            x0=None,
            callback=_residual_callback(original_A, original_b, residual_history, recover_solution),
        )
        return x, int(info), _iterative_convergence_reason(int(info))
    if workflow.solver == "lgmres":
        x, info = spla.lgmres(
            A,
            b,
            rtol=workflow.tolerance,
            atol=0.0,
            maxiter=workflow.max_iterations,
            M=M,
            callback=_residual_callback(original_A, original_b, residual_history, recover_solution),
        )
        return x, int(info), _iterative_convergence_reason(int(info))
    if workflow.solver == "bicgstab":
        x, info = spla.bicgstab(
            A,
            b,
            rtol=workflow.tolerance,
            atol=0.0,
            maxiter=workflow.max_iterations,
            M=M,
            callback=_residual_callback(original_A, original_b, residual_history, recover_solution),
        )
        return x, int(info), _iterative_convergence_reason(int(info))
    raise InvalidWorkflowError(f"Unsupported solver after validation: {workflow.solver}")


def _pyamg_fgmres(
    *,
    A: Any,
    b: np.ndarray,
    workflow: WorkflowSpec,
    M: Any | None,
    x0: Any | None,
    callback: Any,
) -> tuple[Any, int]:
    """Run PyAMG flexible GMRES behind the SciPy/PyAMG backend contract."""
    require_pyamg()
    import pyamg

    x, info = pyamg.krylov.fgmres(
        A,
        b,
        x0=x0,
        tol=float(workflow.tolerance),
        restart=int(workflow.options.get("restart", 40)),
        maxiter=int(workflow.max_iterations),
        M=M,
        callback=callback,
    )
    return x, int(info)


def _build_preconditioner(A: Any, workflow: WorkflowSpec) -> BuiltPreconditioner:
    """Build Jacobi, ILU, or PyAMG preconditioners for the already scaled matrix."""
    if workflow.preconditioner == "none" or workflow.solver == "direct":
        return BuiltPreconditioner(operator=None, metadata={"type": "none"})

    import scipy.sparse.linalg as spla

    if workflow.preconditioner == "jacobi":
        diag = np.asarray(A.diagonal(), dtype=float)
        if np.any(np.abs(diag) < 1e-14):
            raise PreconditionerSetupError("Jacobi preconditioner requires nonzero diagonal entries")
        counter = [0]
        return BuiltPreconditioner(
            operator=spla.LinearOperator(A.shape, matvec=_counted_matvec(lambda r: r / diag, counter)),
            metadata={
                "type": "jacobi",
                "factor_nnz": int(A.shape[0]),
                "fill_ratio": float(A.shape[0]) / max(float(getattr(A, "nnz", A.shape[0])), 1.0),
            },
            apply_counter=counter,
        )

    if workflow.preconditioner == "ilu":
        spilu_kwargs: dict[str, Any] = {
            "drop_tol": float(workflow.options.get("drop_tol", 1e-4)),
            "fill_factor": float(workflow.options.get("fill_factor", 10.0)),
            "permc_spec": str(workflow.options.get("permc_spec", "COLAMD")),
        }
        if "drop_rule" in workflow.options:
            spilu_kwargs["drop_rule"] = str(workflow.options["drop_rule"])
        if "diag_pivot_thresh" in workflow.options:
            spilu_kwargs["diag_pivot_thresh"] = float(workflow.options["diag_pivot_thresh"])
        if "relax" in workflow.options:
            spilu_kwargs["relax"] = int(workflow.options["relax"])
        if "panel_size" in workflow.options:
            spilu_kwargs["panel_size"] = int(workflow.options["panel_size"])
        ilu = spla.spilu(
            A.tocsc(),
            **spilu_kwargs,
        )
        counter = [0]
        factor_nnz = int(ilu.L.nnz + ilu.U.nnz)
        nnz_a = max(float(getattr(A, "nnz", 0) or 0), 1.0)
        return BuiltPreconditioner(
            operator=spla.LinearOperator(A.shape, matvec=_counted_matvec(ilu.solve, counter)),
            metadata={
                "type": "ilu",
                **spilu_kwargs,
                "factor_nnz": factor_nnz,
                "fill_ratio": factor_nnz / nnz_a,
            },
            apply_counter=counter,
        )

    if workflow.preconditioner == "ilu_k":
        return _build_ilu_k_preconditioner(A, workflow, spla)

    if workflow.preconditioner == "pyamg_sa":
        require_pyamg()
        import pyamg

        pyamg_matrix = _pyamg_compatible_csr(A)
        strength = str(workflow.options.get("amg_strength", "symmetric"))
        aggregate = str(workflow.options.get("amg_aggregate", "standard"))
        smooth = str(workflow.options.get("amg_smooth", "jacobi"))
        smoother_name = str(workflow.options.get("amg_smoother", "block_gauss_seidel"))
        smoother = (
            (smoother_name, {"sweep": "symmetric"})
            if smoother_name in {"gauss_seidel", "block_gauss_seidel"}
            else smoother_name
        )
        solver = pyamg.smoothed_aggregation_solver(
            pyamg_matrix,
            strength=strength,
            aggregate=aggregate,
            smooth=smooth,
            presmoother=smoother,
            postsmoother=smoother,
            max_levels=int(workflow.options.get("amg_max_levels", 20)),
            max_coarse=int(workflow.options.get("amg_max_coarse", 10)),
        )
        cycle = str(workflow.options.get("amg_cycle", "V"))
        counter = [0]
        operator = solver.aspreconditioner(cycle=cycle)
        factor_nnz = int(sum(level.A.nnz for level in solver.levels if hasattr(level, "A")))
        nnz_a = max(float(getattr(A, "nnz", 0) or 0), 1.0)
        return BuiltPreconditioner(
            operator=spla.LinearOperator(A.shape, matvec=_counted_matvec(operator.matvec, counter)),
            metadata={
                "type": "pyamg_smoothed_aggregation",
                "cycle": cycle,
                "strength": strength,
                "aggregate": aggregate,
                "smooth": smooth,
                "smoother": smoother_name,
                "levels": len(solver.levels),
                "operator_complexity": float(solver.operator_complexity()),
                "grid_complexity": float(solver.grid_complexity()),
                "cycle_complexity": float(solver.cycle_complexity(cycle=cycle)),
                "factor_nnz": factor_nnz,
                "fill_ratio": factor_nnz / nnz_a,
            },
            apply_counter=counter,
        )

    raise InvalidWorkflowError(f"Unsupported preconditioner after validation: {workflow.preconditioner}")


def _build_ilu_k_preconditioner(A: Any, workflow: WorkflowSpec, spla: Any) -> BuiltPreconditioner:
    """Build a natural-order level-of-fill ILU(k) preconditioner.

    This is intentionally separate from SuperLU ``spilu``.  ``ilu`` in this
    backend means threshold ILU/ILUTP-style SuperLU controls
    (drop_tol/fill_factor/drop_rule/permc_spec), while ``ilu_k`` means a
    deterministic level-of-fill incomplete factorization with natural ordering.
    """
    level_of_fill = int(workflow.options.get("level_of_fill", 0))
    if level_of_fill < 0:
        raise PreconditionerSetupError("ilu_k level_of_fill must be nonnegative")
    if workflow.options.get("permc_spec", "NATURAL") != "NATURAL":
        raise PreconditionerSetupError("ilu_k currently supports natural ordering only")

    L, U, metadata = _factor_ilu_k(A.tocsr(), level_of_fill)
    counter = [0]

    def solve(rhs: Any) -> np.ndarray:
        rhs_vec = np.asarray(rhs, dtype=float).reshape(-1)
        y = spla.spsolve_triangular(L, rhs_vec, lower=True, unit_diagonal=True)
        return spla.spsolve_triangular(U, y, lower=False)

    return BuiltPreconditioner(
        operator=spla.LinearOperator(A.shape, matvec=_counted_matvec(solve, counter)),
        metadata={
            "type": "ilu_k",
            "level_of_fill": level_of_fill,
            "permc_spec": "NATURAL",
            **metadata,
        },
        apply_counter=counter,
    )


def _factor_ilu_k(A: Any, level_of_fill: int) -> tuple[Any, Any, dict[str, Any]]:
    """Compute a simple natural-order ILU(k) factorization for sparse test workloads."""
    import scipy.sparse as sp

    if A.shape[0] != A.shape[1]:
        raise PreconditionerSetupError("ilu_k requires a square matrix")
    n = int(A.shape[0])
    csr = A.tocsr()
    L_rows: list[int] = []
    L_cols: list[int] = []
    L_data: list[float] = []
    U_rows_out: list[int] = []
    U_cols_out: list[int] = []
    U_data: list[float] = []
    U_rows: list[dict[int, float]] = []
    U_levels: list[dict[int, int]] = []
    U_diag: list[float] = []
    pivot_tol = 1e-14

    for i in range(n):
        start = int(csr.indptr[i])
        end = int(csr.indptr[i + 1])
        values: dict[int, float] = {
            int(col): float(value)
            for col, value in zip(
                csr.indices[start:end], csr.data[start:end], strict=True
            )
            if float(value) != 0.0
        }
        levels: dict[int, int] = {col: 0 for col in values}
        processed: set[int] = set()

        while True:
            candidates = sorted(col for col in values if col < i and col not in processed and levels[col] <= level_of_fill)
            if not candidates:
                break
            j = candidates[0]
            processed.add(j)
            pivot = U_diag[j]
            if abs(pivot) <= pivot_tol:
                raise PreconditionerSetupError(f"ilu_k zero pivot at row {j}")
            multiplier = values[j] / pivot
            values[j] = multiplier
            level_ij = int(levels[j])
            for col, u_value in U_rows[j].items():
                if col <= j:
                    continue
                new_level = level_ij + int(U_levels[j][col]) + 1
                if new_level <= level_of_fill:
                    values[col] = values.get(col, 0.0) - multiplier * u_value
                    levels[col] = min(int(levels.get(col, new_level)), new_level)

        diagonal = float(values.get(i, 0.0))
        if abs(diagonal) <= pivot_tol:
            raise PreconditionerSetupError(f"ilu_k zero pivot at row {i}")

        L_rows.append(i)
        L_cols.append(i)
        L_data.append(1.0)
        u_row: dict[int, float] = {}
        u_level_row: dict[int, int] = {}
        for col in sorted(values):
            level = int(levels.get(col, level_of_fill + 1))
            value = float(values[col])
            if level > level_of_fill or abs(value) == 0.0:
                continue
            if col < i:
                L_rows.append(i)
                L_cols.append(col)
                L_data.append(value)
            else:
                U_rows_out.append(i)
                U_cols_out.append(col)
                U_data.append(value)
                u_row[col] = value
                u_level_row[col] = level
        U_rows.append(u_row)
        U_levels.append(u_level_row)
        U_diag.append(diagonal)

    L = sp.csr_matrix((L_data, (L_rows, L_cols)), shape=(n, n))
    U = sp.csr_matrix((U_data, (U_rows_out, U_cols_out)), shape=(n, n))
    factor_nnz = int(L.nnz + U.nnz)
    nnz_a = max(float(getattr(csr, "nnz", 0) or 0), 1.0)
    return L, U, {"factor_nnz": factor_nnz, "fill_ratio": factor_nnz / nnz_a}


def _apply_scaling(A: Any, b: np.ndarray, workflow: WorkflowSpec) -> ScaledSystem:
    """Apply row/column scaling requested by a grammar-validated workflow."""
    scaled_operator = _build_scaled_operator(A, workflow)
    return ScaledSystem(
        A=scaled_operator.A,
        b=scaled_operator.scale_rhs(b),
        column_scale=scaled_operator.column_scale,
        metadata=scaled_operator.metadata,
    )


def _build_scaled_operator(A: Any, workflow: WorkflowSpec) -> ScaledOperator:
    """Build a reusable scaled matrix operator independent of a specific RHS."""
    scaling = str(workflow.options.get("scaling", "none"))
    if scaling == "none":
        return ScaledOperator(A=A, metadata={"type": "none"})

    import scipy.sparse as sp

    scaled_A = A.tocsr() if hasattr(A, "tocsr") else sp.csr_matrix(A)
    row_scale = None
    column_scale = None
    metadata: dict[str, Any] = {"type": scaling}

    if scaling in {"row", "row_column"}:
        row_norms = np.sqrt(np.asarray(scaled_A.multiply(scaled_A).sum(axis=1)).reshape(-1))
        row_scale = _safe_inverse_scale(row_norms)
        scaled_A = sp.diags(row_scale) @ scaled_A
        metadata["row_scale_min"] = float(np.min(row_scale)) if row_scale.size else 0.0
        metadata["row_scale_max"] = float(np.max(row_scale)) if row_scale.size else 0.0

    if scaling in {"column", "row_column"}:
        col_norms = np.sqrt(np.asarray(scaled_A.multiply(scaled_A).sum(axis=0)).reshape(-1))
        column_scale = _safe_inverse_scale(col_norms)
        scaled_A = scaled_A @ sp.diags(column_scale)
        metadata["column_scale_min"] = float(np.min(column_scale)) if column_scale.size else 0.0
        metadata["column_scale_max"] = float(np.max(column_scale)) if column_scale.size else 0.0

    return ScaledOperator(A=scaled_A.tocsr(), row_scale=row_scale, column_scale=column_scale, metadata=metadata)


def _safe_inverse_scale(norms: np.ndarray) -> np.ndarray:
    """Build stable inverse scaling factors without dividing by near-zero norms."""
    norms = np.asarray(norms, dtype=float).reshape(-1)
    scale = np.ones_like(norms)
    mask = np.isfinite(norms) & (norms > 1e-14)
    scale[mask] = 1.0 / norms[mask]
    return scale


def _counted_matvec(fn, counter: list[int]):
    """Wrap a preconditioner application so work telemetry is observable."""
    def matvec(vector):
        counter[0] += 1
        return fn(vector)

    return matvec


def _pyamg_compatible_csr(A: Any) -> Any:
    # PyAMG compiled kernels expect CSR int32 index arrays in common wheels.
    matrix = A.tocsr().astype(float)
    matrix.indptr = matrix.indptr.astype(np.int32, copy=False)
    matrix.indices = matrix.indices.astype(np.int32, copy=False)
    return matrix


def _residual_callback(A: Any, b: np.ndarray, residual_history: list[float], recover_solution=lambda x: x):
    """Record true residuals on the original system during iterative solves."""
    def callback(xk: Any) -> None:
        try:
            residual_history.append(compute_true_relative_residual(A, recover_solution(xk), b))
        except Exception:
            return

    return callback


def _iterative_convergence_reason(info: int) -> str:
    """Normalize SciPy iterative solver info codes into trace reason labels."""
    if info == 0:
        return "converged"
    if info > 0:
        return "maxiter_or_not_converged"
    return "breakdown_or_illegal_input"


def _merge_exception_and_warnings(exception_message: str | None, warning_messages: list[str]) -> str | None:
    """Attach warning text to an exception field without losing the primary error."""
    if not warning_messages:
        return exception_message
    warning_text = "; ".join(warning_messages)
    if exception_message:
        return f"{exception_message}; warnings: {warning_text}"
    return f"warnings: {warning_text}"


def _memory_peak_mb() -> float | None:
    """Return process peak resident memory in MB when the platform exposes it."""
    try:
        import resource

        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return None
    if peak <= 0:
        return None
    if sys.platform == "darwin":
        return peak / (1024.0 * 1024.0)
    return peak / 1024.0


def _estimate_matrix_bytes(A: Any) -> int:
    """Estimate sparse matrix storage bytes for cost reports."""
    try:
        return int(A.data.nbytes + A.indices.nbytes + A.indptr.nbytes)
    except Exception:
        try:
            return int(np.asarray(A).nbytes)
        except Exception:
            return 0


def _estimate_preconditioner_bytes(metadata: dict[str, Any]) -> int:
    """Estimate preconditioner storage bytes from factor nonzeros when available."""
    factor_nnz = _metadata_int(metadata, "factor_nnz")
    if factor_nnz is None:
        return 0
    return int(factor_nnz * 16)


def _metadata_int(metadata: dict[str, Any], key: str) -> int | None:
    """Extract an optional integer metadata value."""
    value = metadata.get(key)
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None


def _metadata_float(metadata: dict[str, Any], key: str) -> float | None:
    """Extract an optional float metadata value."""
    value = metadata.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def _max_optional(left: float | None, right: float | None) -> float | None:
    """Return the maximum available optional numeric value."""
    values = [value for value in [left, right] if value is not None]
    return max(values) if values else None
