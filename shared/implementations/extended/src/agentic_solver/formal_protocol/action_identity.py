"""Backend-neutral identity helpers for legacy and native formal actions."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from agentic_solver.formal_protocol.native_actions import (
    NativeSolverConfigurationAction,
    native_parameter_state,
    native_preconditioner_name,
    native_solver_name,
)


def action_solver_name(action: Any) -> str:
    if isinstance(action, NativeSolverConfigurationAction):
        return native_solver_name(action)
    return str(action.solver)


def action_preconditioner_name(action: Any) -> str:
    if isinstance(action, NativeSolverConfigurationAction):
        return native_preconditioner_name(action)
    return str(action.preconditioner)


def action_backend_name(action: Any) -> str:
    return str(action.backend)


def action_scaling_name(action: Any) -> str:
    if isinstance(action, NativeSolverConfigurationAction):
        if action.backend == "superlu_serial_session":
            return "equilibrated" if action.configuration.get("equilibration") else "none"
        return "none"
    return str(action.scaling)


def action_parameter_state(action: Any) -> dict[str, Any]:
    if isinstance(action, NativeSolverConfigurationAction):
        return native_parameter_state(action)
    options = action.preconditioner_options
    return {
        "backend": action.backend,
        "scaling": action.scaling,
        "restart": action.restart,
        "maxiter": action.maxiter,
        "preconditioner_options": (
            options.model_dump(mode="json") if hasattr(options, "model_dump") else dict(options)
        ),
    }


def action_execution_platform(action: Any) -> str:
    return str(getattr(action, "execution_platform", "scipy_legacy_v1"))


def action_branch_key(action: Any) -> tuple[str, str]:
    return action_solver_name(action), action_preconditioner_name(action)


def action_display_name(action: Any, *, setup_operation: str) -> str:
    return (
        f"{action_backend_name(action)}:{action_solver_name(action)}+"
        f"{action_preconditioner_name(action)}:{action_scaling_name(action)}:"
        f"{setup_operation}"
    )


def public_action_branch_key(action: Mapping[str, Any] | None) -> tuple[str, str] | None:
    """Read a global branch from a public-history action dictionary."""

    if not isinstance(action, Mapping):
        return None
    solver = action.get("solver")
    preconditioner = action.get("preconditioner")
    if isinstance(solver, str) and solver and isinstance(preconditioner, str) and preconditioner:
        return solver, preconditioner
    backend = action.get("backend")
    if backend == "superlu_serial_session":
        return "direct", "none"
    if backend != "hypre_native_session":
        return None
    configuration = action.get("configuration")
    if not isinstance(configuration, Mapping):
        return None
    solver_config = configuration.get("solver")
    preconditioner_config = configuration.get("preconditioner")
    if not isinstance(solver_config, Mapping) or not isinstance(
        preconditioner_config, Mapping
    ):
        return None
    method = solver_config.get("method")
    family = preconditioner_config.get("family")
    if not isinstance(method, str) or not method or not isinstance(family, str) or not family:
        return None
    return method, family


def public_action_local_parameters(action: Mapping[str, Any]) -> dict[str, Any]:
    """Remove branch identity while retaining local tuning dimensions."""

    payload = deepcopy(dict(action))
    if (
        payload.get("execution_platform") == "autopcg_native_v1"
        and isinstance(payload.get("solver"), str)
        and isinstance(payload.get("preconditioner"), str)
    ):
        local = payload.get("local_parameters")
        return deepcopy(dict(local)) if isinstance(local, Mapping) else {}
    if isinstance(payload.get("solver"), str) and isinstance(
        payload.get("preconditioner"), str
    ):
        payload.pop("solver", None)
        payload.pop("preconditioner", None)
        return payload
    payload.pop("execution_platform", None)
    payload.pop("backend", None)
    configuration = payload.get("configuration")
    if not isinstance(configuration, dict):
        return payload
    solver_config = configuration.get("solver")
    if isinstance(solver_config, dict):
        solver_config.pop("method", None)
    preconditioner_config = configuration.get("preconditioner")
    if isinstance(preconditioner_config, dict):
        preconditioner_config.pop("family", None)
    return payload


def public_action_prompt_projection(action: Mapping[str, Any]) -> dict[str, Any]:
    """Project a typed action without confusing action-family and data-family keys."""

    pair = public_action_branch_key(action)
    if action.get("execution_platform") != "autopcg_native_v1" or pair is None:
        return {
            key: value
            for key, value in action.items()
            if value not in (None, {}, [])
        }
    # Public history is also compacted immediately before prompting.  Treat an
    # already-projected native action as a fixed point so the second projection
    # does not nest execution identity inside ``local_parameters``.
    if isinstance(action.get("solver"), str) and isinstance(
        action.get("preconditioner"), str
    ):
        local = public_action_local_parameters(action)
    else:
        local = public_action_local_parameters(action)
    projected = {
        "execution_platform": "autopcg_native_v1",
        "backend": action.get("backend"),
        "solver": pair[0],
        "preconditioner": pair[1],
    }
    if local:
        projected["local_parameters"] = local
    return projected


__all__ = [
    "action_backend_name",
    "action_branch_key",
    "action_display_name",
    "action_execution_platform",
    "action_parameter_state",
    "action_preconditioner_name",
    "action_scaling_name",
    "action_solver_name",
    "public_action_branch_key",
    "public_action_local_parameters",
    "public_action_prompt_projection",
]
