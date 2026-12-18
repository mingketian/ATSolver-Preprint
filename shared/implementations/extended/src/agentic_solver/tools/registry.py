from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from agentic_solver.schemas import (
    ExecutionTrace,
    FailureLabel,
    MatrixProfile,
    ToolCallRecord,
    ToolSpec,
    ValidationResult,
    WorkflowSpec,
    utc_now,
)
from agentic_solver.tools.permissions import PermissionContext, PermissionDeniedError, require_permission
from agentic_solver.tracing.hooks import HookSet
from agentic_solver.tracing.trace_store import TraceStore

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]


class ToolNotFoundError(KeyError):
    pass


class ToolRegistry:
    def __init__(self, trace_store: TraceStore | None = None, hooks: HookSet | None = None) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, ToolHandler] = {}
        self.trace_store = trace_store or TraceStore()
        self.hooks = hooks or HookSet()

    def register(self, spec: ToolSpec, handler: ToolHandler) -> None:
        if spec.name in self._specs:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def dispatch(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        permission_context: PermissionContext | None = None,
    ) -> dict[str, Any]:
        if tool_name not in self._specs:
            raise ToolNotFoundError(f"Unknown tool: {tool_name}")

        args = arguments or {}
        spec = self._specs[tool_name]
        context = permission_context or PermissionContext()
        started = time.monotonic()
        record = ToolCallRecord(tool_name=tool_name, arguments=args)
        self.hooks.before_tool(tool_name, args)

        try:
            require_permission(spec.permission, context)
            output = self._handlers[tool_name](args)
            record.output = output
            record.status = "success"
            return output
        except PermissionDeniedError as exc:
            record.status = "denied"
            record.error = str(exc)
            self.hooks.on_tool_error(record)
            raise
        except Exception as exc:
            record.status = "error"
            record.error = f"{type(exc).__name__}: {exc}"
            self.hooks.on_tool_error(record)
            raise
        finally:
            record.ended_at = utc_now()
            record.duration_sec = time.monotonic() - started
            self.trace_store.add(record)
            self.hooks.after_tool(record)


def build_stage0_registry(trace_store: TraceStore | None = None) -> ToolRegistry:
    registry = ToolRegistry(trace_store=trace_store)

    registry.register(
        ToolSpec(name="profile_matrix", description="Return a fake matrix profile.", permission="read"),
        _profile_matrix,
    )
    registry.register(
        ToolSpec(name="list_workflows", description="Return fake Stage 0 workflow specs.", permission="read"),
        _list_workflows,
    )
    registry.register(
        ToolSpec(name="execute_workflow", description="Return a fake execution trace.", permission="execute_fake"),
        _execute_workflow,
    )
    registry.register(
        ToolSpec(name="validate_trace", description="Return a fake validation result.", permission="read"),
        _validate_trace,
    )
    registry.register(
        ToolSpec(name="classify_failure", description="Return a fake failure label.", permission="read"),
        _classify_failure,
    )
    registry.register(
        ToolSpec(name="write_report", description="Return a fake report artifact.", permission="write_report"),
        _write_report,
    )
    return registry


def _profile_matrix(arguments: dict[str, Any]) -> dict[str, Any]:
    case_id = str(arguments.get("case_id", "fake_case"))
    profile = MatrixProfile(
        case_id=case_id,
        n_rows=100,
        n_cols=100,
        nnz=460,
        sparsity=0.046,
        symmetry_error=0.0,
        diagonal_dominance_score=0.9,
        spd_confidence="high",
    )
    return profile.model_dump(mode="json")


def _list_workflows(arguments: dict[str, Any]) -> dict[str, Any]:
    workflows = [
        WorkflowSpec(workflow_id="cg_jacobi", backend="fake", solver="cg", preconditioner="jacobi"),
        WorkflowSpec(workflow_id="gmres_ilu", backend="fake", solver="gmres", preconditioner="ilu"),
    ]
    return {"workflows": [workflow.model_dump(mode="json") for workflow in workflows]}


def _execute_workflow(arguments: dict[str, Any]) -> dict[str, Any]:
    trace = ExecutionTrace(
        case_id=str(arguments.get("case_id", "fake_case")),
        workflow_id=str(arguments.get("workflow_id", "cg_jacobi")),
        status="fake",
        setup_time_sec=0.01,
        solve_time_sec=0.05,
        total_time_sec=0.06,
        iterations=12,
        residual_history=[1.0, 0.1, 0.01, 1e-4, 1e-8],
        final_reported_residual=1e-8,
        true_relative_residual=1e-8,
        convergence_reason="fake_converged",
    )
    return trace.model_dump(mode="json")


def _validate_trace(arguments: dict[str, Any]) -> dict[str, Any]:
    result = ValidationResult(
        trace_id=str(arguments.get("trace_id", "fake_trace")),
        accepted=True,
        validator_status="accepted",
        true_residual_ok=True,
        finite_solution_ok=True,
        method_assumptions_ok=True,
        timeout_ok=True,
        memory_ok=True,
        reasons=["stage0_fake_validation"],
    )
    return result.model_dump(mode="json")


def _classify_failure(arguments: dict[str, Any]) -> dict[str, Any]:
    label = FailureLabel(
        trace_id=str(arguments.get("trace_id", "fake_trace")),
        primary_failure="accepted",
        evidence={"stage": "stage0", "note": "fake trace accepted"},
    )
    return label.model_dump(mode="json")


def _write_report(arguments: dict[str, Any]) -> dict[str, Any]:
    case_id = str(arguments.get("case_id", "fake_case"))
    return {
        "case_id": case_id,
        "report": f"Stage 0 fake report for {case_id}. Deterministic validator accepted the fake trace.",
    }
